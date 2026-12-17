"""Étape B, entièrement chez Modal : générer avec Stockfish 19 -> packer -> entraîner sur GPU.
Les données restent dans le volume Modal « flair-data » ; seul le réseau entraîné revient sur le Mac.

Depuis la racine du dépôt (MODAL = ../kev/.venv/bin/modal, MODAL_IMAGE_BUILDER_VERSION=2025.06, PYTHONPATH=.) :

  # 0. réannoter les 2 M positions de la phase 1 avec Stockfish 19, puis les packer
  $MODAL run flair/modal_pipeline.py::relabel --src data/positions_c.jsonl --name c19 --nodes 40000
  $MODAL run flair/modal_pipeline.py::pack --name c19

  # 1. 4 M nouvelles positions, Stockfish 19 à 40 000 nœuds (~3-4 $)
  $MODAL run flair/modal_pipeline.py::gen --name d --positions 4000000 --nodes 40000

  # 2. format compact, dans le volume
  $MODAL run flair/modal_pipeline.py::pack --name d

  # 3. entraînement sur GPU (L4), le réseau revient dans models/flair/
  $MODAL run flair/modal_pipeline.py::train --data c19,d --blocks 10 --channels 128 --epochs 4 --out models/flair/flair-medium-v3.pt
"""
import os
import time

import modal

app = modal.App("flair-pipeline")
volume = modal.Volume.from_name("flair-data", create_if_missing=True)
DATA = "/data"
CORE_HOUR, GIB_HOUR = 0.0473, 0.008

sf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "make", "g++", "curl")
    .run_commands(
        "git clone --depth 1 --branch sf_19 https://github.com/official-stockfish/Stockfish /sf",
        "cd /sf/src && make -j4 build ARCH=x86-64-avx2 && cp stockfish /usr/local/bin/stockfish",
    )
    .pip_install("chess>=1.11", "numpy")
    .add_local_python_source("flair")
)
gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "numpy", "chess>=1.11")
    .add_local_python_source("flair")
)


# ---------------------------------------------------------------- génération

@app.function(image=sf_image, cpu=1.0, memory=1024, timeout=3600, max_containers=64, retries=2, volumes={DATA: volume})
def generate(job):
    import json

    from flair.datagen import _worker
    name, seed, n, nodes, multipv, temperature = job
    out = f"{DATA}/raw/{name}/{seed}.jsonl"
    if os.path.exists(out):  # déjà fait (relance après interruption)
        return n, 0.0
    t = time.time()
    rows = _worker((seed, n, nodes, multipv, temperature, "/usr/local/bin/stockfish", False))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(out + ".tmp", out)
    volume.commit()
    return len(rows), time.time() - t


@app.local_entrypoint()
def gen(name: str = "d", positions: int = 4_000_000, nodes: int = 40_000, chunk: int = 2000, seed: int = 2000,
        multipv: int = 4, temperature: float = 60.0):
    import math
    n_jobs = math.ceil(positions / chunk)
    jobs = [(name, seed * 100003 + i, min(chunk, positions - i * chunk), nodes, multipv, temperature) for i in range(n_jobs)]
    per_core = 30 * 25_000 / nodes  # mesuré : ~30 positions/s/cœur à 25 000 nœuds
    hours = positions / per_core / 3600
    print(f"{positions:,} positions, Stockfish 19 à {nodes:,} nœuds, {n_jobs} lots -> volume flair-data:/raw/{name}")
    print(f"estimation : ~{hours:.0f} cœur-heures, ~{hours / 64 * 60:.0f} min, ~{hours * (CORE_HOUR + GIB_HOUR):.2f} $")
    t0, done, core_s = time.time(), 0, 0.0
    for n, seconds in generate.map(jobs, order_outputs=False):
        done += n
        core_s += seconds
        rate = done / (time.time() - t0)
        print(f"{done:,}/{positions:,} · {rate:.0f}/s · ~{core_s / 3600 * (CORE_HOUR + GIB_HOUR):.2f} $ · reste ~{(positions - done) / max(rate, 1e-9) / 60:.0f} min", flush=True)


# ---------------------------------------------------------------- réannotation

@app.function(image=sf_image, cpu=1.0, memory=1024, timeout=3600, max_containers=64, retries=2, volumes={DATA: volume})
def relabel_chunk(job):
    import json

    import chess
    import chess.engine

    from flair.datagen import annotate
    name, k, fens, nodes, multipv = job
    out = f"{DATA}/raw/{name}/{k:06d}.jsonl"
    if os.path.exists(out):
        return len(fens), 0.0
    t = time.time()
    engine = chess.engine.SimpleEngine.popen_uci("/usr/local/bin/stockfish")
    engine.configure({"Threads": 1, "Hash": 16})
    rows = []
    try:
        for fen in fens:
            row, _ = annotate(engine, chess.Board(fen), nodes, multipv)
            if row:
                rows.append(row)
    finally:
        engine.quit()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(out + ".tmp", out)
    volume.commit()
    return len(rows), time.time() - t


@app.local_entrypoint()
def relabel(src: str = "data/positions_c.jsonl", name: str = "c19", nodes: int = 40_000, multipv: int = 4, chunk: int = 2000):
    """Réannote des positions existantes (on garde la position, on refait l'analyse avec Stockfish 19).
    L'ordre est conservé : la fin du fichier reste la validation, sur d'autres parties."""
    import json
    fens = [json.loads(line)["fen"] for line in open(src) if line.strip()]
    jobs = [(name, k, fens[i:i + chunk], nodes, multipv) for k, i in enumerate(range(0, len(fens), chunk))]
    hours = len(fens) / (30 * 25_000 / nodes) / 3600
    print(f"{len(fens):,} positions à réannoter avec Stockfish 19 à {nodes:,} nœuds -> flair-data:/raw/{name}")
    print(f"estimation : ~{hours:.0f} cœur-heures, ~{hours / 64 * 60:.0f} min, ~{hours * (CORE_HOUR + GIB_HOUR):.2f} $")
    t0, done, core_s = time.time(), 0, 0.0
    for n, seconds in relabel_chunk.map(jobs, order_outputs=False):
        done += n
        core_s += seconds
        rate = done / (time.time() - t0)
        print(f"{done:,}/{len(fens):,} · {rate:.0f}/s · ~{core_s / 3600 * (CORE_HOUR + GIB_HOUR):.2f} $ · reste ~{(len(fens) - done) / max(rate, 1e-9) / 60:.0f} min", flush=True)


# ---------------------------------------------------------------- format compact

@app.function(image=sf_image, cpu=8.0, memory=32768, timeout=7200, volumes={DATA: volume})
def pack_remote(name: str):
    import glob

    from flair import pack
    files = sorted(glob.glob(f"{DATA}/raw/{name}/*.jsonl"))
    merged = f"/tmp/{name}.jsonl"
    with open(merged, "w") as out:
        for f in files:
            with open(f) as fh:
                out.write(fh.read())
    t = time.time()
    data = pack.pack_file(merged, workers=8)
    pack.save(data, f"{DATA}/packed/{name}")
    volume.commit()
    return len(files), len(data["policy"]), time.time() - t


@app.local_entrypoint()
def pack(name: str = "d"):
    files, n, seconds = pack_remote.remote(name)
    print(f"{n:,} positions ({files} fichiers) packées en {seconds:.0f}s -> flair-data:/packed/{name}")


# ---------------------------------------------------------------- entraînement

@app.function(image=gpu_image, gpu="L4", cpu=8.0, memory=32768, timeout=6 * 3600, volumes={DATA: volume})
def train_remote(argv: list, out_name: str, init_bytes: bytes | None = None):
    import sys

    from flair import train as flair_train
    if init_bytes:
        with open("/tmp/init.pt", "wb") as f:
            f.write(init_bytes)
        argv = argv + ["--init", "/tmp/init.pt"]
    out = f"{DATA}/models/{out_name}"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sys.argv = ["flair.train", *argv, "--out", out, "--device", "cuda", "--workers", "6", "--amp"]
    t = time.time()
    flair_train.main()
    with open(out + ".done", "w") as f:  # repère « entraînement terminé » (le .pt apparaît dès la 1re époque)
        f.write(f"{time.time() - t:.0f}\n")
    volume.commit()
    with open(out, "rb") as f:
        return f.read(), time.time() - t


@app.local_entrypoint()
def train_bg(data: str = "c19,d", blocks: int = 10, channels: int = 128, epochs: int = 4, batch: int = 1024,
             lr: float = 1e-3, out: str = "models/flair/flair-medium-v3.pt", init: str = "",
             threat: bool = False, buckets: int = 1):
    """Comme train, mais lance l'entraînement en arrière-plan et rend la main tout de suite (avec modal run --detach).
    L'entraînement ne dépend plus de la connexion du Mac. Fin : fichier /models/<nom>.pt.done dans le volume."""
    argv = ["--data", *[f"{DATA}/packed/{d}" for d in data.split(",")], "--blocks", str(blocks), "--channels", str(channels),
            "--epochs", str(epochs), "--batch", str(batch), "--lr", str(lr), "--buckets", str(buckets)]
    if threat:
        argv.append("--threat")
    init_bytes = open(init, "rb").read() if init else None
    call = train_remote.spawn(argv, os.path.basename(out), init_bytes)
    print(f"Entraînement lancé en arrière-plan ({call.object_id}) -> flair-data:/models/{os.path.basename(out)}")


@app.local_entrypoint()
def train(data: str = "c19,d", blocks: int = 10, channels: int = 128, epochs: int = 4, batch: int = 1024,
          lr: float = 1e-3, out: str = "models/flair/flair-medium-v3.pt", init: str = "",
          threat: bool = False, buckets: int = 1):
    argv = ["--data", *[f"{DATA}/packed/{d}" for d in data.split(",")], "--blocks", str(blocks), "--channels", str(channels),
            "--epochs", str(epochs), "--batch", str(batch), "--lr", str(lr), "--buckets", str(buckets)]
    if threat:
        argv.append("--threat")
    init_bytes = open(init, "rb").read() if init else None
    weights, seconds = train_remote.remote(argv, os.path.basename(out), init_bytes)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "wb") as f:
        f.write(weights)
    # L4 ~0,80 $/h + 8 cœurs ~0,38 $/h + 32 Gio ~0,26 $/h
    print(f"Réseau sauvé : {out} · entraînement {seconds / 60:.0f} min · ~{seconds / 3600 * 1.44:.2f} $")
