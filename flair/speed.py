"""Vitesse de la recherche : simulations par seconde selon l'appareil (CPU / GPU Apple « mps » / CUDA)
et la taille des lots envoyés aux réseaux.

  python -m flair.speed --net models/flair/flair-small-v3.pt --strong-net models/flair/flair-large-v3.pt

Plus les lots sont gros, plus le GPU est efficace ; mais une recherche en gros lots explore un peu moins
finement (plusieurs simulations partent avant de connaître le résultat des autres). On mesure ici la vitesse ;
l'effet sur la force se mesure ensuite en parties.
"""
import argparse
import time

import chess
import torch

from .evaluator import CascadeEvaluator, NetEvaluator
from .mcts import MCTS

FENS = [
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
    "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10",
    "2rq1rk1/pb1nbppp/1p2pn2/2pp4/3P4/1P1BPN2/PBPN1PPP/2RQ1RK1 w - - 0 12",
    "8/5pk1/6p1/3R4/5P2/6PK/r7/8 b - - 0 45",
]


def run(device: str, batch: int, sims: int, net: str, strong: str | None, small_device: str | None = None, half: bool = False):
    small = NetEvaluator(net, small_device or device, half=half)
    ev = CascadeEvaluator(small, NetEvaluator(strong, device, half=half), confidence_threshold=0.2) if strong else small
    MCTS(ev, batch=batch).search(chess.Board(FENS[0]), 32, adaptive=False)  # échauffement
    done, t = 0, time.perf_counter()
    for fen in FENS:
        m = MCTS(ev, batch=batch)
        done += m.search(chess.Board(fen), sims, adaptive=False).sims
    if "mps" in (device, small_device):
        torch.mps.synchronize()
    dt = time.perf_counter() - t
    return done / dt, dt / len(FENS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="models/flair/flair-small-v3.pt")
    ap.add_argument("--strong-net", default="models/flair/flair-large-v3.pt")
    ap.add_argument("--sims", type=int, default=800)
    args = ap.parse_args()
    print(f"{args.sims} simulations sur {len(FENS)} positions · réseaux : {args.net} + {args.strong_net}")
    print(f"{'configuration':<44} {'simulations/s':>14} {'s par coup':>11}")
    configs = [("CPU 1 cœur, lots de 8", dict(device="cpu", batch=8), 1)]
    for threads in (4, 8):
        configs.append((f"CPU {threads} cœurs, lots de 8", dict(device="cpu", batch=8), threads))
        configs.append((f"CPU {threads} cœurs, lots de 32", dict(device="cpu", batch=32), threads))
    if torch.backends.mps.is_available():
        for b in (32, 64, 128):
            configs.append((f"petit CPU + grand GPU, lots de {b}", dict(device="mps", small_device="cpu", batch=b), 1))
            configs.append((f"petit CPU + grand GPU float16, lots de {b}", dict(device="mps", small_device="cpu", batch=b, half=True), 1))
    for name, kw, threads in configs:
        torch.set_num_threads(threads)
        rate, per_move = run(sims=args.sims, net=args.net, strong=args.strong_net or None, **kw)
        print(f"{name:<44} {rate:>14,.0f} {per_move:>11.2f}", flush=True)


if __name__ == "__main__":
    main()
