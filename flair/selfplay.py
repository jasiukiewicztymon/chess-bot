"""Flair joue contre lui-même pour produire de nouvelles données d'entraînement (comme AlphaZero / Leela).

  python -m flair.selfplay --hours 8 --sims 800           # sur Mac : Neural Engine + recherche Rust

Chaque position jouée devient une ligne du même format que les données Stockfish (flair.pack la lit telle quelle) :
  best       : le coup le plus visité par la recherche (meilleur que le réseau seul : c'est ce qu'il doit apprendre)
  wdl        : 70 % résultat réel de la partie + 30 % estimation de la recherche, pour le camp qui joue
  only_move  : la recherche voit un seul bon coup (écart >= 150 cp avec le 2e coup)
  king_danger: même heuristique que les données Stockfish

Diversité : début de partie tiré du livre d'ouvertures (0 à 8 coups), bruit de Dirichlet à la racine,
coups tirés au sort selon les visites pendant les 20 premiers demi-coups.
Fin de partie : règles normales, tables de finales (5 pièces ou moins), abandon si la recherche voit la partie
perdue (value < -0.95) 4 coups de suite, nulle après 300 demi-coups.
Écrit une partie à la fois : on peut arrêter avec Ctrl+C sans rien perdre.
"""
import argparse
import json
import math
import os
import time

import chess
import numpy as np

from .book import Book
from .coreml import make_evaluator
from .datagen import king_danger
from .fast import FastMCTS
from .tablebase import open_if_exists


def cp(q: float) -> float:
    q = max(min(q, 0.999), -0.999)
    return 290.68 * math.tan(1.548 * q)


def play_game(mcts, book, tb, rng, sims, noise_alpha=0.3, temp_plies=20, max_plies=300):
    board = chess.Board()
    if book is not None:
        for _ in range(int(rng.integers(0, 9))):
            m = book.move(board)
            if m is None:
                break
            board.push(m)
    mcts.clear()
    rows, losing = [], {chess.WHITE: 0, chess.BLACK: 0}
    result = None
    while True:
        if board.is_game_over(claim_draw=True):
            result = board.result(claim_draw=True)
            break
        if board.ply() >= max_plies:
            result = "1/2-1/2"
            break
        if tb is not None and tb.covers(board):
            w = tb.wdl(board)  # pour le camp qui joue
            if w is not None:
                result = "1/2-1/2" if w == 0 else ("1-0" if (w > 0) == (board.turn == chess.WHITE) else "0-1")
                break
        n_legal = board.legal_moves.count()
        noise = rng.dirichlet([noise_alpha] * n_legal) if n_legal > 1 else None
        r = mcts.search(board, max_sims=sims, adaptive=False, root_noise=noise)
        visits = mcts.last_visits
        total = sum(n for _, n, _ in visits)
        best_uci, best_n, best_q = visits[0]
        second_q = visits[1][2] if len(visits) > 1 and visits[1][1] >= 10 else None
        # même définition que les données Stockfish : écart >= 150 cp avec le 2e coup (vu assez pour être jugé).
        # (Une première version comptait aussi « >= 90 % des visites » : 33 % de positions marquées contre 7,6 %
        # chez Stockfish. La recherche concentre ses visites même quand plusieurs coups tiennent.)
        only = int(n_legal > 1 and second_q is not None and cp(best_q) - cp(second_q) >= 150)
        rows.append({"fen": board.fen(), "best": best_uci, "q": float(r.root_value if total == 0 else best_q),
                     "only_move": only, "king_danger": king_danger(board), "turn": board.turn})
        # abandon
        losing[board.turn] = losing[board.turn] + 1 if best_q < -0.95 else 0
        if losing[board.turn] >= 4:
            result = "0-1" if board.turn == chess.WHITE else "1-0"
            break
        # coup joué : tiré au sort selon les visites au début, sinon le plus visité
        if board.ply() < temp_plies and total > 0:
            moves = [m for m, _, _ in visits]
            p = np.array([n for _, n, _ in visits], dtype=np.float64)
            move = chess.Move.from_uci(moves[int(rng.choice(len(moves), p=p / p.sum()))])
        else:
            move = chess.Move.from_uci(best_uci)
        board.push(move)
    z_white = {"1-0": 1.0, "0-1": -1.0}.get(result, 0.0)
    out = []
    for row in rows:
        z = z_white if row.pop("turn") == chess.WHITE else -z_white
        q = row.pop("q")
        res = [float(z > 0), float(z == 0), float(z < 0)]
        search = [max(q, 0.0), 1.0 - abs(q), max(-q, 0.0)]
        row["wdl"] = [round(0.7 * a + 0.3 * b, 4) for a, b in zip(res, search)]
        out.append(row)
    return out, result, board.ply()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="models/flair/flair-large-v4sp-full.pt")
    ap.add_argument("--device", default="ane", help="ane (Mac), mps, cuda, cpu")
    ap.add_argument("--sims", type=int, default=800)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--games", type=int, default=0, help="nombre de parties (0 = selon --hours)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--book", default="data/book/elite.json.gz")
    ap.add_argument("--syzygy", default="data/syzygy")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = args.out or time.strftime("data/selfplay/sp-%Y%m%d-%H%M.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    mcts = FastMCTS(make_evaluator(args.net, args.device), batch=args.batch)
    book = Book.load(args.book) if os.path.exists(args.book) else None
    tb = open_if_exists(args.syzygy)
    t0, games, positions, results = time.time(), 0, 0, {"1-0": 0, "0-1": 0, "1/2-1/2": 0}
    print(f"Parties contre soi-même · {args.sims} simulations/coup · sortie {out}", flush=True)
    while (args.games and games < args.games) or (not args.games and time.time() - t0 < args.hours * 3600):
        rows, result, plies = play_game(mcts, book, tb, rng, args.sims)
        with open(out, "a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        games, positions = games + 1, positions + len(rows)
        results[result] += 1
        el = time.time() - t0
        print(f"partie {games} : {result:<7} {plies:>3} demi-coups · total {positions:,} positions · "
              f"{positions / el * 3600:,.0f}/h · Blancs {results['1-0']} / nulles {results['1/2-1/2']} / Noirs {results['0-1']}", flush=True)


if __name__ == "__main__":
    main()
