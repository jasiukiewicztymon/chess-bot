"""Match local : le moteur UCI Flair contre Stockfish limité, à cadence réelle (temps par coup).

  python -m flair.uci_match --elo 2200 --games 20 --movetime 1.0

Mesure la vraie force du moteur tel qu'il tourne sur cette machine (GPU, lots, gestion du temps),
là où l'arène Modal fixe un nombre de simulations.
"""
import argparse
import json
import os
import shutil

import chess
import chess.engine
import chess.pgn

from .elo import estimate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elo", type=int, nargs="+", default=[2200])
    ap.add_argument("--games", type=int, default=20, help="parties par niveau")
    ap.add_argument("--movetime", type=float, default=1.0, help="secondes par coup pour Flair")
    ap.add_argument("--sf-movetime", type=float, default=0.1, help="secondes par coup pour Stockfish limité")
    ap.add_argument("--stockfish", default=shutil.which("stockfish") or "/opt/homebrew/bin/stockfish")
    ap.add_argument("--label", default="flair-uci")
    ap.add_argument("--net", default=None, help="grand réseau à utiliser (option StrongNet de flair-uci)")
    ap.add_argument("--engine", default=os.path.join(ROOT, "flair-uci"), help="moteur UCI à tester (par défaut flair-uci)")
    args = ap.parse_args()

    flair = chess.engine.SimpleEngine.popen_uci([args.engine])
    if args.net:
        flair.configure({"StrongNet": os.path.abspath(args.net)})
    sf = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    matches, pgns = [], []
    try:
        for elo in args.elo:
            sf.configure({"UCI_LimitStrength": True, "UCI_Elo": elo, "Threads": 1})
            w = d = l = 0
            for g in range(args.games):
                flair_white = g % 2 == 0
                board = chess.Board()
                while not board.is_game_over(claim_draw=True) and board.ply() < 300:
                    if (board.turn == chess.WHITE) == flair_white:
                        move = flair.play(board, chess.engine.Limit(time=args.movetime)).move
                    else:
                        move = sf.play(board, chess.engine.Limit(time=args.sf_movetime)).move
                    if move not in board.legal_moves:  # garde-fou : un coup illégal invaliderait le match
                        raise RuntimeError(f"coup illégal {move.uci()} dans {board.fen()}")
                    board.push(move)
                res = board.result(claim_draw=True)
                res = "1/2-1/2" if res == "*" else res
                s = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[res]
                s = s if flair_white else 1 - s
                w, d, l = w + (s == 1), d + (s == 0.5), l + (s == 0)
                game = chess.pgn.Game.from_board(board)
                game.headers.update({"White": "Flair" if flair_white else f"Stockfish {elo}",
                                     "Black": f"Stockfish {elo}" if flair_white else "Flair", "Result": res})
                pgns.append(str(game))
                print(f"contre {elo} · partie {g + 1}/{args.games} : {'+' if s == 1 else '=' if s == 0.5 else '-'} · {w} V / {d} N / {l} D", flush=True)
            matches.append((elo, w, d, l))
    finally:
        flair.quit()
        sf.quit()
    elo, lo, hi = estimate(matches)
    print(f"Elo estimé : {elo} (IC 95 % : {lo} – {hi}) à {args.movetime} s par coup")
    os.makedirs(os.path.join(ROOT, "results/elo"), exist_ok=True)
    with open(os.path.join(ROOT, f"results/elo/{args.label}.json"), "w") as f:
        json.dump({"label": args.label, "movetime": args.movetime, "sf_movetime": args.sf_movetime,
                   "matches": [dict(zip(("opponent_elo", "wins", "draws", "losses"), m)) for m in matches],
                   "elo": elo, "elo_ci95": [lo, hi]}, f, indent=2)
    with open(os.path.join(ROOT, f"results/elo/{args.label}.pgn"), "w") as f:
        f.write("\n\n".join(pgns))


if __name__ == "__main__":
    main()
