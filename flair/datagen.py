"""Génère des positions annotées par Stockfish.

Chaque position reçoit :
  - best   : le meilleur coup selon Stockfish (cible de la policy)
  - wdl    : probabilités gain/nulle/perte pour le camp qui joue (cible de la value)
  - gap    : écart en centipions entre le 1er et le 2e meilleur coup
  - only_move  : 1 si un seul coup tient la position (écart >= 150 cp) -> tête auxiliaire « tactique »
  - king_danger: 1 si le roi du camp qui joue est sous pression -> tête auxiliaire « sécurité du roi »

Les parties sont jouées en tirant au hasard parmi les meilleurs coups de
Stockfish (avec une température), après une ouverture aléatoire, pour avoir
des positions variées mais réalistes.

Usage :
  python -m flair.datagen --out data/positions.jsonl --positions 20000 --workers 4
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import time

import chess
import chess.engine


def find_stockfish(explicit: str | None = None) -> str:
    for candidate in (explicit, os.environ.get("STOCKFISH"), shutil.which("stockfish"),
                      "/opt/homebrew/bin/stockfish", "/usr/local/bin/stockfish", "/usr/games/stockfish"):
        if candidate and os.path.exists(candidate):
            return candidate
    raise SystemExit("Stockfish introuvable. Sur Mac : `brew install stockfish`, ou passe --stockfish /chemin/vers/stockfish")


def king_danger(board: chess.Board) -> int:
    """Heuristique simple : nombre d'attaques adverses sur la zone du roi."""
    king = board.king(board.turn)
    if king is None:
        return 0
    zone = chess.SquareSet(chess.BB_KING_ATTACKS[king]) | chess.SquareSet.from_square(king)
    attacks = sum(len(board.attackers(not board.turn, sq)) for sq in zone)
    return int(attacks >= 4 or board.is_check())


def annotate(engine, board: chess.Board, nodes: int, multipv: int):
    """Analyse une position avec Stockfish. Renvoie (annotation, lignes triées) ou (None, [])."""
    infos = engine.analyse(board, chess.engine.Limit(nodes=nodes), multipv=multipv)
    infos = [i for i in infos if "pv" in i and i["pv"]]
    if not infos:
        return None, []
    infos.sort(key=lambda i: i["score"].pov(board.turn).score(mate_score=10000), reverse=True)
    scores = [i["score"].pov(board.turn) for i in infos]
    cps = [sc.score(mate_score=10000) for sc in scores]
    wdl = scores[0].wdl(model="sf", ply=board.ply())
    gap = cps[0] - cps[1] if len(cps) > 1 else 0
    row = {
        "fen": board.fen(),
        "best": infos[0]["pv"][0].uci(),
        "cp": cps[0],
        "gap": gap,
        "wdl": [wdl.wins / 1000, wdl.draws / 1000, wdl.losses / 1000],
        "only_move": int(len(cps) > 1 and gap >= 150),
        "king_danger": king_danger(board),
    }
    return row, infos


def _worker(args):
    seed, n_positions, nodes, multipv, temperature, stockfish = args[:6]
    keep_history = args[6] if len(args) > 6 else True  # l'historique complet ne sert qu'à l'export Kev
    rng = random.Random(seed)
    engine = chess.engine.SimpleEngine.popen_uci(stockfish)
    engine.configure({"Threads": 1, "Hash": 16})
    rows = []
    try:
        while len(rows) < n_positions:
            board = chess.Board()
            for _ in range(rng.randint(2, 10)):  # ouverture aléatoire pour la diversité
                moves = list(board.legal_moves)
                if not moves:
                    break
                board.push(rng.choice(moves))
            history = [m.uci() for m in board.move_stack]
            while not board.is_game_over(claim_draw=True) and board.ply() < 220 and len(rows) < n_positions:
                infos = engine.analyse(board, chess.engine.Limit(nodes=nodes), multipv=multipv)
                infos = [i for i in infos if "pv" in i and i["pv"]]
                if not infos:
                    break
                infos.sort(key=lambda i: i["score"].pov(board.turn).score(mate_score=10000), reverse=True)
                scores = [i["score"].pov(board.turn) for i in infos]
                cps = [s.score(mate_score=10000) for s in scores]
                wdl = scores[0].wdl(model="sf", ply=board.ply())
                gap = cps[0] - cps[1] if len(cps) > 1 else 0
                row = {
                    "fen": board.fen(),
                    "best": infos[0]["pv"][0].uci(),
                    "cp": cps[0],
                    "gap": gap,
                    "wdl": [wdl.wins / 1000, wdl.draws / 1000, wdl.losses / 1000],
                    "only_move": int(len(cps) > 1 and gap >= 150),
                    "king_danger": king_danger(board),
                }
                if keep_history:
                    row["history"] = list(history)  # tous les coups depuis la position initiale
                rows.append(row)
                # coup joué : tirage parmi les candidats de Stockfish, pondéré par leur évaluation
                weights = [math.exp((c - cps[0]) / max(temperature, 1e-6)) for c in cps]
                move = rng.choices([i["pv"][0] for i in infos], weights=weights)[0]
                board.push(move)
                history.append(move.uci())
    finally:
        engine.quit()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/positions.jsonl")
    ap.add_argument("--positions", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--nodes", type=int, default=20000, help="nœuds Stockfish par position (plus = annotations plus justes, plus lent)")
    ap.add_argument("--multipv", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=60.0, help="en centipions ; plus haut = parties plus variées")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stockfish", default=None)
    ap.add_argument("--no_history", action="store_true", help="ne pas stocker l'historique (fichiers 3x plus petits ; inutile hors export Kev)")
    args = ap.parse_args()

    stockfish = find_stockfish(args.stockfish)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    chunk = 250
    jobs = [(args.seed * 100003 + i, min(chunk, args.positions - i * chunk), args.nodes, args.multipv, args.temperature, stockfish, not args.no_history)
            for i in range(math.ceil(args.positions / chunk))]
    t0, done = time.time(), 0
    with open(args.out, "w") as f, mp.Pool(args.workers) as pool:
        for rows in pool.imap_unordered(_worker, jobs):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            done += len(rows)
            rate = done / (time.time() - t0)
            print(f"\r{done}/{args.positions} positions  ({rate:.0f}/s, reste ~{(args.positions - done) / max(rate, 1e-9) / 60:.0f} min)", end="", flush=True)
    print(f"\nÉcrit : {args.out}")


if __name__ == "__main__":
    main()
