"""Duel entre deux réseaux, avec la vraie configuration du Mac (recherche Rust, grand réseau partout).

  python -m flair.duel --a models/flair/flair-large-v4sp.pt --b models/flair/flair-large-v3b.pt --games 100 --sims 800

Chaque ouverture (tirée du livre) est jouée deux fois, couleurs inversées : seule la différence entre les réseaux compte.
Donne l'écart d'Elo de A sur B avec sa marge à 95 %. C'est la mesure la plus sensible pour comparer deux versions.
"""
import argparse
import json
import math
import os

import chess
import chess.pgn
import numpy as np

from .book import Book
from .coreml import make_evaluator
from .elo import score_diff
from .fast import FastMCTS
from .tablebase import open_if_exists


def opening(book, rng, plies):
    board = chess.Board()
    for _ in range(plies):
        m = book.move(board) if book else None
        if m is None:
            break
        board.push(m)
    return board


def play(engines, start, a_white, sims, tb, max_plies=300):
    board = start.copy()
    for e in engines.values():
        e.clear()
    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        if tb is not None and tb.covers(board):
            w = tb.wdl(board)
            if w is not None:
                if w == 0:
                    return board, "1/2-1/2"
                return board, "1-0" if (w > 0) == (board.turn == chess.WHITE) else "0-1"
        who = "a" if (board.turn == chess.WHITE) == a_white else "b"
        move = engines[who].search(board, max_sims=sims, adaptive=True).move
        if move not in board.legal_moves:
            raise RuntimeError(f"coup illégal {move.uci()} dans {board.fen()}")
        board.push(move)
    return board, board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "1/2-1/2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--sims", type=int, default=800)
    ap.add_argument("--device", default="ane")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--book", default="data/book/elite.json.gz")
    ap.add_argument("--syzygy", default="data/syzygy")
    ap.add_argument("--label", default=None)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    name = lambda p: os.path.splitext(os.path.basename(p))[0]
    label = args.label or f"duel-{name(args.a)}-vs-{name(args.b)}"
    engines = {k: FastMCTS(make_evaluator(p, args.device), batch=args.batch) for k, p in (("a", args.a), ("b", args.b))}
    book = Book.load(args.book) if os.path.exists(args.book) else None
    tb = open_if_exists(args.syzygy)
    w = d = l = 0
    pgns = []
    print(f"Duel {name(args.a)} (A) contre {name(args.b)} (B) · {args.sims} simulations par coup · {args.games} parties", flush=True)
    start = None
    for g in range(args.games):
        if g % 2 == 0:
            start = opening(book, rng, int(rng.integers(4, 11)))
        a_white = g % 2 == 0
        board, res = play(engines, start, a_white, args.sims, tb)
        s = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[res]
        s = s if a_white else 1 - s
        w, d, l = w + (s == 1), d + (s == 0.5), l + (s == 0)
        n = w + d + l
        score = (w + d / 2) / n
        game = chess.pgn.Game.from_board(board)
        game.headers.update({"White": name(args.a) if a_white else name(args.b),
                             "Black": name(args.b) if a_white else name(args.a), "Result": res})
        pgns.append(str(game))
        print(f"partie {n}/{args.games} : {'+' if s == 1 else '=' if s == 0.5 else '-'} · A {w} V / {d} N / {l} D · score A {score:.1%}", flush=True)
    n = w + d + l
    score = (w + d / 2) / n
    var = (w * (1 - score) ** 2 + d * (0.5 - score) ** 2 + l * score ** 2) / n
    se = math.sqrt(var / n)
    diff, lo, hi = score_diff(score), score_diff(score - 1.96 * se), score_diff(score + 1.96 * se)
    print(f"Écart A − B : {diff:+.0f} Elo (IC 95 % : {lo:+.0f} à {hi:+.0f}) · {n} parties")
    os.makedirs("results/elo", exist_ok=True)
    with open(f"results/elo/{label}.json", "w") as f:
        json.dump({"a": args.a, "b": args.b, "sims": args.sims, "wins": w, "draws": d, "losses": l, "score": score,
                   "elo_diff": round(diff), "elo_ci95": [round(lo), round(hi)]}, f, indent=2)
    with open(f"results/elo/{label}.pgn", "w") as f:
        f.write("\n\n".join(pgns))


if __name__ == "__main__":
    main()
