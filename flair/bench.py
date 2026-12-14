"""Banc d'essai sur des positions jamais vues : combien de fois on trouve le coup de Stockfish,
et à quel coût de calcul.

Compare :
  flair seul        : le coup préféré du réseau, sans recherche
  MCTS fixe         : N simulations à chaque coup
  MCTS adaptatif    : s'arrête quand le choix ne peut plus changer / quand c'est évident
  cascade           : petit réseau partout, gros modèle seulement sur les positions difficiles

Usage :
  python -m flair.bench --data data/positions.jsonl --net runs/small.pt --strong_net runs/big.pt --n 400 --sims 160
"""
import argparse
import json
import time

import chess
import numpy as np

from .evaluator import CascadeEvaluator, NetEvaluator
from .mcts import MCTS, policy_move


def heldout(path: str, n: int, val_frac: float = 0.1):
    rows = [json.loads(l) for l in open(path)]
    rows = rows[len(rows) - int(len(rows) * val_frac):]
    rng = np.random.default_rng(0)
    pick = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
    return [rows[i] for i in sorted(pick)]


def run(name, rows, choose):
    hits, hits_crit, n_crit, sims, t0 = 0, 0, 0, 0, time.perf_counter()
    for r in rows:
        board = chess.Board(r["fen"])
        move, s = choose(board)
        ok = move.uci() == r["best"]
        hits += ok
        sims += s
        if r["only_move"]:
            n_crit += 1
            hits_crit += ok
    dt = time.perf_counter() - t0
    res = {"mode": name, "accuracy": hits / len(rows), "accuracy_critical": hits_crit / max(1, n_crit),
           "avg_sims": sims / len(rows), "ms_per_position": 1000 * dt / len(rows)}
    print(f"{name:<34} coup de Stockfish {res['accuracy'] * 100:5.1f} %  ·  positions critiques {res['accuracy_critical'] * 100:5.1f} %"
          f"  ·  {res['avg_sims']:6.1f} sims  ·  {res['ms_per_position']:6.0f} ms", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/positions.jsonl")
    ap.add_argument("--net", required=True)
    ap.add_argument("--strong_net", default=None)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--sims", type=int, default=160)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", default=None)
    ap.add_argument("--confidence", type=float, nargs="+", default=[0.35], help="seuils de confiance de la cascade à comparer")
    ap.add_argument("--only_cascade", action="store_true")
    args = ap.parse_args()

    rows = heldout(args.data, args.n)
    print(f"{len(rows)} positions de test (dont {sum(r['only_move'] for r in rows)} critiques)\n")
    results = []

    def make_mcts(ev, adaptive):
        def choose(board):
            r = MCTS(ev).search(board, max_sims=args.sims, adaptive=adaptive)
            return r.move, r.sims
        return choose

    # un évaluateur neuf par mode : sinon le cache d'un mode fausse le chrono du suivant
    small = NetEvaluator(args.net, args.device)
    if not args.only_cascade:
      results.append(run("petit réseau · flair seul", rows, lambda b: (policy_move(small, b), 0)))
      results.append(run(f"petit réseau · MCTS fixe {args.sims}", rows, make_mcts(NetEvaluator(args.net, args.device), False)))
      results.append(run(f"petit réseau · MCTS adaptatif {args.sims}", rows, make_mcts(NetEvaluator(args.net, args.device), True)))
    if args.strong_net:
        big_m = NetEvaluator(args.strong_net, args.device)
        if not args.only_cascade:
            big = NetEvaluator(args.strong_net, args.device)
            results.append(run("gros réseau · flair seul", rows, lambda b: (policy_move(big, b), 0)))
            results.append(run(f"gros réseau · MCTS adaptatif {args.sims}", rows, make_mcts(big_m, True)))
        for conf in args.confidence:
            big2 = NetEvaluator(args.strong_net, args.device)
            cascade = CascadeEvaluator(NetEvaluator(args.net, args.device), big2, confidence_threshold=conf)
            r = run(f"cascade (seuil {conf}) · adaptatif {args.sims}", rows, make_mcts(cascade, True))
            r["strong_share"] = cascade.strong_share()
            r["strong_positions"] = big2.stats.positions
            r["confidence_threshold"] = conf
            print(f"   -> gros réseau appelé sur {r['strong_share'] * 100:.0f} % des positions évaluées ({big2.stats.positions} positions)")
            results.append(r)
        if not args.only_cascade:
            print(f"   (gros réseau seul : {big_m.stats.positions} positions évaluées)")
    if args.json:
        json.dump(results, open(args.json, "w"), indent=2)


if __name__ == "__main__":
    main()
