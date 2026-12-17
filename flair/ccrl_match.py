"""Estimation de l'Elo de Flair sur l'échelle CCRL Blitz : matchs à pendule égale contre d'anciennes versions de
Stockfish dont le classement CCRL Blitz est publié (un cœur, 64 bits).

  python -m flair.ccrl_match --games 16 --base 60 --inc 1

Repères (CCRL Blitz, « 2'+1" équivalent i7-4770K », un cœur ; valeurs relevées sur computerchess.org.uk) :
  Stockfish 1.6.3 64-bit  2986
  Stockfish 1.8 64-bit    3058
  Stockfish 2.0.1 64-bit  3089
  Stockfish 3 64-bit      3127
Les deux camps ont la même pendule (par défaut 1 min + 1 s par coup). Flair : flair-uci (recherche Rust + Neural
Engine) ; Stockfish : un cœur, 64 Mo de table. Les ouvertures viennent du livre, chacune jouée avec les deux couleurs.

Limites : le processeur du Mac est plus rapide qu'un i7-4770K, donc ces anciens Stockfish y jouent un peu au-dessus
de leur classement (l'estimation de Flair est plutôt prudente) ; Flair, lui, utilise le Neural Engine en plus du
processeur ; et la cadence est plus courte que celle du CCRL. C'est un ordre de grandeur, pas un classement officiel.
"""
import argparse
import json
import os
import random
import time

import chess
import chess.engine
import chess.pgn

from .elo import estimate
from .gauntlet import book_opening

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANCHORS = [("sf_1.6.3", "Stockfish 1.6.3", 2986), ("sf_1.8", "Stockfish 1.8", 3058),
           ("sf_2.0.1", "Stockfish 2.0.1", 3089), ("sf_3", "Stockfish 3", 3127)]


def play_clock(flair, opp, start, flair_white, base, inc):
    board = start.copy()
    clock = {chess.WHITE: base, chess.BLACK: base}
    while not board.is_game_over(claim_draw=True) and board.ply() < 400:
        side = board.turn
        eng = flair if (side == chess.WHITE) == flair_white else opp
        limit = chess.engine.Limit(white_clock=clock[chess.WHITE], black_clock=clock[chess.BLACK],
                                   white_inc=inc, black_inc=inc)
        t = time.monotonic()
        move = eng.play(board, limit).move
        clock[side] -= time.monotonic() - t
        if clock[side] < 0:  # perte au temps
            loser_is_flair = (side == chess.WHITE) == flair_white
            return board, ("0-1" if side == chess.WHITE else "1-0"), f"temps ({'Flair' if loser_is_flair else 'Stockfish'})"
        clock[side] += inc
        if move not in board.legal_moves:
            raise RuntimeError(f"coup illégal {move.uci()} dans {board.fen()}")
        board.push(move)
    res = board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "1/2-1/2"
    return board, res, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=16, help="parties par adversaire (paires de couleurs)")
    ap.add_argument("--base", type=float, default=60.0, help="temps de base en secondes")
    ap.add_argument("--inc", type=float, default=1.0, help="incrément par coup en secondes")
    ap.add_argument("--engines", default=os.path.join(ROOT, "data/engines"))
    ap.add_argument("--net", default=None, help="grand réseau de Flair (par défaut celui de flair-uci)")
    ap.add_argument("--label", default="ccrl")
    args = ap.parse_args()
    out_dir = os.path.join(ROOT, "results/elo")
    os.makedirs(out_dir, exist_ok=True)
    flair = chess.engine.SimpleEngine.popen_uci([os.path.join(ROOT, "flair-uci")], timeout=None)
    cfg = {"OwnBook": False}
    if args.net:
        cfg["StrongNet"] = os.path.abspath(args.net)
    flair.configure(cfg)
    flair.ping()  # charge le réseau maintenant, pas pendant la première partie
    rng = random.Random(11)
    matches, pgns, notes = [], [], []
    anchors = [(t, n, e) for t, n, e in ANCHORS if os.path.exists(os.path.join(args.engines, f"stockfish-{t}"))]
    print(f"Flair contre {len(anchors)} anciens Stockfish classés CCRL Blitz · pendule {args.base:g} s + {args.inc:g} s · "
          f"{args.games} parties chacun", flush=True)
    try:
        for tag, name, rating in anchors:
            opp = chess.engine.SimpleEngine.popen_uci(os.path.join(args.engines, f"stockfish-{tag}"), timeout=None)
            opp.configure({"Hash": 64, "Threads": 1})
            w = d = l = 0
            for g in range(args.games):
                if g % 2 == 0:
                    start = book_opening(rng, rng.randint(4, 10))
                flair_white = g % 2 == 0
                board, res, why = play_clock(flair, opp, start, flair_white, args.base, args.inc)
                s = {"1-0": 1.0, "0-1": 0.0}.get(res, 0.5)
                s = s if flair_white else 1 - s
                w, d, l = w + (s == 1), d + (s == 0.5), l + (s == 0)
                if why:
                    notes.append(f"{name}, partie {g + 1} : perte au {why}")
                game = chess.pgn.Game.from_board(board)
                game.headers.update({"White": "Flair" if flair_white else name, "Black": name if flair_white else "Flair",
                                     "Result": res, "TimeControl": f"{args.base:g}+{args.inc:g}"})
                pgns.append(str(game))
                print(f"contre {name} ({rating}) · partie {g + 1}/{args.games} : {'+' if s == 1 else '=' if s == 0.5 else '-'}"
                      f" · {w} V / {d} N / {l} D{' · ' + why if why else ''}", flush=True)
            opp.quit()
            matches.append((rating, w, d, l))
    finally:
        flair.quit()
    elo, lo, hi = estimate(matches)
    print(f"\nÉquivalent CCRL Blitz de Flair : {elo} (IC 95 % : {lo} – {hi}) · {sum(w + d + l for _, w, d, l in matches)} parties")
    for n in notes:
        print("  " + n)
    with open(os.path.join(out_dir, f"{args.label}.json"), "w") as f:
        json.dump({"tc": f"{args.base:g}+{args.inc:g}", "anchors": ANCHORS, "net": args.net,
                   "matches": [dict(zip(("opponent_elo", "wins", "draws", "losses"), m)) for m in matches],
                   "elo": elo, "elo_ci95": [lo, hi], "notes": notes}, f, indent=2)
    with open(os.path.join(out_dir, f"{args.label}.pgn"), "w") as f:
        f.write("\n\n".join(pgns))


if __name__ == "__main__":
    main()
