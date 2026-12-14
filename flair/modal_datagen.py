"""Génère des positions annotées par Stockfish sur des dizaines de CPU loués chez Modal.

Depuis la racine du dépôt (le client Modal du dépôt Kev suffit) :
  MODAL_IMAGE_BUILDER_VERSION=2025.06 uv run --project ../kev modal run flair/modal_datagen.py \\
      --out data/positions_c.jsonl --positions 2000000 --nodes 25000

Coût : ~0,05 $ par cœur-heure. Le script affiche une estimation avant de lancer.
Chaque conteneur fait tourner un Stockfish sur 1 cœur et renvoie ses positions ;
le fichier se remplit au fur et à mesure (on peut l'utiliser même si on arrête avant la fin).
"""
import json
import math
import time

import modal

app = modal.App("flair-datagen")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("stockfish")
    .pip_install("chess>=1.11")
    .add_local_python_source("flair")
)
CORE_HOUR = 0.0473      # $ par cœur physique et par heure (tarif Modal, déc. 2026)
GIB_HOUR = 0.008        # $ par Gio de mémoire et par heure


@app.function(image=image, cpu=1.0, memory=1024, timeout=3600, max_containers=64, retries=1)
def generate(job):
    from flair.datagen import _worker
    seed, n, nodes, multipv, temperature = job
    t = time.time()
    rows = _worker((seed, n, nodes, multipv, temperature, "/usr/games/stockfish", False))
    return rows, time.time() - t


@app.local_entrypoint()
def main(out: str = "data/positions_c.jsonl", positions: int = 2_000_000, nodes: int = 25_000,
         chunk: int = 1000, seed: int = 1000, multipv: int = 4, temperature: float = 60.0, containers: int = 64):
    n_jobs = math.ceil(positions / chunk)
    jobs = [(seed * 100003 + i, min(chunk, positions - i * chunk), nodes, multipv, temperature) for i in range(n_jobs)]
    per_core = 17 * 25_000 / nodes  # positions par seconde et par cœur, mesuré à 20-25 000 nœuds
    hours = positions / per_core / 3600
    cost = hours * (CORE_HOUR + GIB_HOUR)
    print(f"{positions:,} positions à {nodes:,} nœuds en {n_jobs} lots de {chunk}, sur {containers} conteneurs")
    print(f"estimation : ~{hours:.0f} cœur-heures, ~{hours / containers * 60:.0f} min, ~{cost:.2f} $")
    t0, done, cpu_s = time.time(), 0, 0.0
    with open(out, "w") as f:
        for rows, seconds in generate.map(jobs, order_outputs=False):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            done += len(rows)
            cpu_s += seconds
            rate = done / (time.time() - t0)
            spent = cpu_s / 3600 * (CORE_HOUR + GIB_HOUR)
            print(f"{done:,}/{positions:,} positions · {rate:.0f}/s · ~{spent:.2f} $ dépensés · reste ~{(positions - done) / max(rate, 1e-9) / 60:.0f} min", flush=True)
    print(f"Écrit : {out}")
