"""Analyse des parties de Flair par Stockfish : où Flair perd-il ses points ?

  python -m flair.analyse_games results/elo/flair-uci-rust-1s.pgn results/elo/flair-uci-rust-1s-haut.pgn

Pour chaque coup de Flair : évaluation Stockfish avant / après (pour Flair), perte en centipions, phase de jeu.
Résume : perte moyenne par phase, erreurs (>= 100 cp) et gaffes (>= 300 cp), coup décisif des défaites,
et calibrage du réseau (son estimation de la position comparée à celle de Stockfish).
"""
import argparse
import collections
import json
import math
import multiprocessing as mp
import shutil

import chess
import chess.engine
import chess.pgn

MATE = 3000


def phase(board):
    pieces = sum(len(board.pieces(t, c)) for t in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN) for c in chess.COLORS)
    if board.ply() < 24:
        return "ouverture"
    return "finale" if pieces <= 6 else "milieu"


def cp_of(score):
    return max(-MATE, min(MATE, score.score(mate_score=MATE)))


def analyse_game(args):
    pgn_text, sf_path, seconds = args
    import io
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    flair_white = "flair" in game.headers.get("White", "").lower()
    flair_black = "flair" in game.headers.get("Black", "").lower()
    if flair_white == flair_black:
        return None
    flair_color = chess.WHITE if flair_white else chess.BLACK
    engine = chess.engine.SimpleEngine.popen_uci(sf_path)
    engine.configure({"Threads": 1, "Hash": 64})
    board = game.board()
    rows = []
    prev = None
    for move in game.mainline_moves():
        if board.turn == flair_color:
            if prev is None:
                prev = cp_of(engine.analyse(board, chess.engine.Limit(time=seconds))["score"].pov(flair_color))
            fen = board.fen()
            ph = phase(board)
            board.push(move)
            after = cp_of(engine.analyse(board, chess.engine.Limit(time=seconds))["score"].pov(flair_color))
            rows.append({"fen": fen, "move": move.uci(), "before": prev, "after": after, "loss": max(0, prev - after),
                         "phase": ph, "ply": board.ply() - 1})
            prev = None
        else:
            board.push(move)
            prev = None
    engine.quit()
    res = game.headers.get("Result")
    score = {"1-0": 1.0, "0-1": 0.0}.get(res, 0.5)
    score = score if flair_white else 1 - score
    return {"score": score, "rows": rows, "white": game.headers.get("White"), "black": game.headers.get("Black")}


def expected(cp):
    return 1 / (1 + math.exp(-cp / 250))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pgn", nargs="+")
    ap.add_argument("--stockfish", default=shutil.which("stockfish") or "/usr/games/stockfish")
    ap.add_argument("--time", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--net", default="models/flair/flair-large-v3b.pt", help="réseau dont on vérifie le calibrage")
    ap.add_argument("--out", default="results/analyse.json")
    args = ap.parse_args()
    texts = []
    for p in args.pgn:
        with open(p) as f:
            while (g := chess.pgn.read_game(f)) is not None:
                texts.append(str(g))
    with mp.Pool(args.workers) as pool:
        games = [g for g in pool.map(analyse_game, [(t, args.stockfish, args.time) for t in texts]) if g]
    rows = [r for g in games for r in g["rows"]]
    print(f"{len(games)} parties · {len(rows)} coups de Flair analysés (Stockfish, {args.time} s par position)\n")
    print(f"{'phase':<10} {'coups':>6} {'perte moy.':>11} {'erreurs >=100':>14} {'gaffes >=300':>13}")
    for ph in ("ouverture", "milieu", "finale"):
        r = [x for x in rows if x["phase"] == ph]
        if r:
            print(f"{ph:<10} {len(r):>6} {sum(x['loss'] for x in r) / len(r):>9.0f} cp {sum(x['loss'] >= 100 for x in r):>14} {sum(x['loss'] >= 300 for x in r):>13}")
    # coup décisif des défaites et des nulles « gâchées »
    print("\nDéfaites : où la partie a basculé (plus grosse perte de Flair)")
    kinds = collections.Counter()
    for g in games:
        if g["score"] == 0 and g["rows"]:
            worst = max(g["rows"], key=lambda x: x["loss"])
            kinds[worst["phase"]] += 1
            print(f"  {worst['phase']:<10} demi-coup {worst['ply']:>3} · {worst['move']} · {worst['before']:+5d} -> {worst['after']:+5d} cp")
    print("  par phase :", dict(kinds))
    # avantages non convertis
    wasted = [g for g in games if g["score"] < 1 and any(x["before"] >= 200 for x in g["rows"])]
    print(f"\nParties où Flair a eu >= +200 cp sans gagner : {len(wasted)} sur {sum(g['score'] < 1 for g in games)} non gagnées")
    # calibrage du réseau : son estimation contre celle de Stockfish
    try:
        import numpy as np

        from .encode import board_planes
        from .evaluator import NetEvaluator

        ev = NetEvaluator(args.net)
        sample = rows[:: max(1, len(rows) // 2000)]
        x = np.stack([board_planes(chess.Board(r["fen"])) for r in sample])
        _, wdl, _ = ev._forward(x)
        net = wdl[:, 0] + 0.5 * wdl[:, 1]
        sf = np.array([expected(r["before"]) for r in sample])
        print(f"\nCalibrage de {args.net} sur {len(sample)} positions (score attendu, 0 = perdu, 1 = gagné) :")
        for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)):
            m = (sf >= lo) & (sf < hi)
            if m.sum():
                print(f"  Stockfish {lo:.1f}–{min(hi, 1):.1f} : réseau {net[m].mean():.2f} (Stockfish {sf[m].mean():.2f}, {m.sum()} positions) · nulle prévue {wdl[m, 1].mean():.0%}")
    except Exception as e:  # le calibrage est un bonus
        print("calibrage non calculé :", e)
    with open(args.out, "w") as f:
        json.dump(games, f)


if __name__ == "__main__":
    main()
