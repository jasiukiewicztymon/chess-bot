"""Construit un livre d'ouvertures à partir de la Lichess Elite Database (parties 2400+ contre 2200+,
sans bullet : https://database.nikonoel.fr), un mois par conteneur Modal.

Depuis la racine du dépôt :
  MODAL_IMAGE_BUILDER_VERSION=2025.06 PYTHONPATH=. ../kev/.venv/bin/modal run flair/modal_book.py \\
      --months 2023-01,2023-02,2023-03,2023-04,2023-05,2023-06 --out data/book/elite.json.gz

Pour chaque position des 20 premiers demi-coups : quels coups ont été joués, combien de fois,
et avec quel score pour le camp qui les a joués.
"""
import gzip
import json
import time

import modal

app = modal.App("flair-book")
image = modal.Image.debian_slim(python_version="3.12").pip_install("chess>=1.11").add_local_python_source("flair")


@app.function(image=image, cpu=1.0, memory=8192, timeout=3600, retries=1)
def count_month(month: str, max_ply: int = 20, keep_min: int = 3):
    import io
    import urllib.request
    import zipfile

    from flair.book import opening_moves

    t = time.time()
    path = f"/tmp/{month}.zip"
    urllib.request.urlretrieve(f"https://database.nikonoel.fr/lichess_elite_{month}.zip", path)
    counts: dict = {}
    games = 0

    def add_game(result, movetext):
        nonlocal games
        moves = opening_moves(result, movetext, max_ply)
        for key, uci, pts in moves:
            m = counts.setdefault(key, {}).setdefault(uci, [0, 0.0])
            m[0] += 1
            m[1] += pts
        games += bool(moves)

    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith(".pgn"))
        with z.open(name) as raw:
            result, movetext = None, []
            for line in io.TextIOWrapper(raw, encoding="utf-8", errors="replace"):
                line = line.strip()
                if line.startswith("[Result "):
                    result = line.split('"')[1]
                elif line.startswith("[Event ") and movetext:
                    add_game(result, " ".join(movetext))
                    movetext = []
                elif line and not line.startswith("["):
                    movetext.append(line)
            if movetext:
                add_game(result, " ".join(movetext))
    # on ne renvoie que les positions vues au moins keep_min fois ce mois-ci
    small = {k: v for k, v in counts.items() if sum(n for n, _ in v.values()) >= keep_min}
    return month, games, small, time.time() - t


@app.local_entrypoint()
def main(months: str = "2023-01,2023-02,2023-03,2023-04,2023-05,2023-06", out: str = "data/book/elite.json.gz",
         min_games: int = 20, min_move_games: int = 3):
    import os

    merged: dict = {}
    total_games = 0
    for month, games, counts, seconds in count_month.map(months.split(","), order_outputs=False):
        total_games += games
        for key, moves in counts.items():
            e = merged.setdefault(key, {})
            for uci, (n, pts) in moves.items():
                m = e.setdefault(uci, [0, 0.0])
                m[0] += n
                m[1] += pts
        print(f"{month} : {games:,} parties, {len(counts):,} positions ({seconds:.0f}s)", flush=True)
    book = {}
    for key, moves in merged.items():
        if sum(n for n, _ in moves.values()) < min_games:
            continue
        kept = [[u, n, round(p / n, 3)] for u, (n, p) in moves.items() if n >= min_move_games]
        if kept:
            book[key] = sorted(kept, key=lambda x: -x[1])
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with gzip.open(out, "wt") as f:
        json.dump(book, f, separators=(",", ":"))
    print(f"Livre : {len(book):,} positions tirées de {total_games:,} parties -> {out} ({os.path.getsize(out) / 1e6:.1f} Mo)")
