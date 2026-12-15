"""Mesure l'Elo de Flair sur des CPU loués chez Modal : chaque partie dans son conteneur, en parallèle.

Depuis la racine du dépôt :
  MODAL_IMAGE_BUILDER_VERSION=2025.06 PYTHONPATH=. uv run --project ../kev modal run flair/modal_arena.py \\
      --net models/flair/flair-small.pt --strong-net models/flair/flair-big.pt \\
      --ladder 1320,1600,1900 --games 60 --sims 200 --label flair-v1

Adversaire : Stockfish 19 (compilé dans l'image) limité par UCI_Elo, 0,1 s par coup.
Résultats : results/elo/<label>.json (matchs, Elo estimé et intervalle) et <label>.pgn.
Coût : une partie ≈ 1 cœur pendant ~30 s ; 180 parties ≈ 1,5 cœur-heure ≈ 0,10 $.
Les réseaux testés doivent se trouver dans models/flair/.
"""
import json
import os
import time
from pathlib import Path

import modal

app = modal.App("flair-arena")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "make", "g++", "curl", "wget")
    .run_commands(
        "git clone --depth 1 --branch sf_19 https://github.com/official-stockfish/Stockfish /sf",
        "cd /sf/src && make -j4 build ARCH=x86-64-avx2 && cp stockfish /usr/local/bin/stockfish",
    )
    .pip_install("chess>=1.11", "numpy")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .add_local_python_source("flair")
    .add_local_dir("models/flair", "/root/models/flair")  # les réseaux à tester doivent être dans models/flair/
    .add_local_dir("data/book", "/root/data/book")         # livres d'ouvertures (flair.modal_book)
)
CORE_HOUR, GIB_HOUR = 0.0473, 0.008
# Les tables Syzygy sont dans le volume « flair-data » (/syzygy), envoyées depuis le Mac :
#   python -m flair.fetch_syzygy data/syzygy && modal volume put flair-data data/syzygy /syzygy
volume = modal.Volume.from_name("flair-data", create_if_missing=True)
SYZYGY = "/data/syzygy"


@app.function(image=image, cpu=1.0, memory=2048, timeout=1800, max_containers=64, retries=1, volumes={"/data": volume})
def play(job):
    import torch
    torch.set_num_threads(1)
    from flair.arena import Opponent, play_game
    from flair.book import Book
    from flair.evaluator import CascadeEvaluator, NetEvaluator
    from flair.tablebase import Tablebase, TablebaseEvaluator

    evaluator = NetEvaluator("/root/" + job["net"], "cpu")
    if job.get("strong"):
        evaluator = CascadeEvaluator(evaluator, NetEvaluator("/root/" + job["strong"], "cpu"))
    tb = Tablebase(SYZYGY) if job.get("tablebase") else None
    if tb:
        evaluator = TablebaseEvaluator(evaluator, tb)
    book = Book.load("/root/" + job["book"], seed=job["seed"]) if job.get("book") else None
    opp = Opponent(job["opponent"], "/usr/local/bin/stockfish", job["movetime"])
    t, stats = time.time(), {}
    try:
        score, sims, ms, pgn = play_game(evaluator, opp, job["white"], job["sims"], True, book=book, tablebase=tb, stats=stats)
    finally:
        opp.close()
    return {"opponent": job["opponent"], "white": job["white"], "score": score, "sims": sims,
            "ms_per_move": ms * 1000, "pgn": pgn, "seconds": time.time() - t, **stats}


@app.function(image=image, cpu=0.25, memory=256, timeout=120, volumes={"/data": volume})
def count_tables():
    import os
    return len([f for f in os.listdir(SYZYGY) if f.endswith(".rtbw")]) if os.path.isdir(SYZYGY) else 0


@app.local_entrypoint()
def main(net: str, strong_net: str = "", ladder: str = "1320,1600,1900", games: int = 60, sims: int = 200,
         movetime: float = 0.1, label: str = "flair", out_dir: str = "results/elo",
         book: str = "", tablebase: bool = False):
    from flair.elo import estimate, score_diff

    if book and (not book.startswith("data/book/") or not Path(book).exists()):
        raise SystemExit(f"{book} : le livre doit être dans data/book/ (voir flair/modal_book.py)")
    for p in [net] + ([strong_net] if strong_net else []):
        if not p.startswith("models/flair/") or not Path(p).exists():
            raise SystemExit(f"{p} : les réseaux doivent être dans models/flair/ (ils sont envoyés avec l'image)")
    if tablebase:
        n_tables = count_tables.remote()
        print(f"Tables de finales disponibles : {n_tables}/145")
        if n_tables < 100:
            raise SystemExit("Trop peu de tables de finales téléchargées : test avec --tablebase annulé.")
    levels = [int(x) for x in ladder.split(",")]
    jobs = [{"net": net, "strong": strong_net or None, "opponent": f"elo:{lv}", "white": g % 2 == 0,
             "sims": sims, "movetime": movetime, "book": book or None, "tablebase": tablebase, "seed": lv * 1000 + g}
            for lv in levels for g in range(games)]
    print(f"{len(jobs)} parties ({games} par niveau : {levels}) sur jusqu'à 64 conteneurs")
    t0, results, core_s = time.time(), [], 0.0
    for r in play.map(jobs, order_outputs=False):
        results.append(r)
        core_s += r["seconds"]
        print(f"{len(results)}/{len(jobs)} · {r['opponent']} {'+' if r['score'] == 1 else '=' if r['score'] == 0.5 else '-'}"
              f" · ~{core_s / 3600 * (CORE_HOUR + 2 * GIB_HOUR):.2f} $", flush=True)

    matches, table = [], []
    for lv in levels:
        rs = [r for r in results if r["opponent"] == f"elo:{lv}"]
        w = sum(r["score"] == 1 for r in rs)
        d = sum(r["score"] == 0.5 for r in rs)
        l = sum(r["score"] == 0 for r in rs)
        s = (w + 0.5 * d) / max(1, len(rs))
        matches.append((lv, w, d, l))
        table.append({"opponent_elo": lv, "wins": w, "draws": d, "losses": l, "score": s, "elo_diff": round(score_diff(s)),
                      "avg_sims": sum(r["sims"] for r in rs) / max(1, len(rs)),
                      "avg_ms_per_move": sum(r["ms_per_move"] for r in rs) / max(1, len(rs)),
                      "book_moves_per_game": sum(r.get("book_moves", 0) for r in rs) / max(1, len(rs)),
                      "tablebase_moves_per_game": sum(r.get("tablebase_moves", 0) for r in rs) / max(1, len(rs))})
    elo, lo, hi = estimate(matches)
    summary = {"label": label, "net": net, "strong_net": strong_net or None, "sims": sims, "movetime": movetime,
               "book": book or None, "tablebase": tablebase,
               "opponent": "Stockfish 19 UCI_LimitStrength", "games": len(results), "matches": table,
               "elo": elo, "elo_ci95": [lo, hi], "minutes": (time.time() - t0) / 60,
               "estimated_cost_usd": round(core_s / 3600 * (CORE_HOUR + 2 * GIB_HOUR), 2)}
    os.makedirs(out_dir, exist_ok=True)
    Path(out_dir, f"{label}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    Path(out_dir, f"{label}.pgn").write_text("\n\n".join(r["pgn"] for r in results))
    for m in table:
        print(f"  contre {m['opponent_elo']} : {m['wins']} V / {m['draws']} N / {m['losses']} D · {m['score'] * 100:.0f} %")
    print(f"Elo estimé : {elo} (IC 95 % : {lo} – {hi}) · {len(results)} parties · ~{summary['estimated_cost_usd']} $")
