"""Vitesse de la recherche : simulations par seconde selon où tournent les réseaux (processeur, GPU « mps »,
Neural Engine « ane » via Core ML), la taille des lots, et la fréquence d'appel du grand réseau.

  python -m flair.speed                 # configurations utiles sur Mac Apple Silicon
  python -m flair.speed --all           # + les configurations processeur seul

Colonnes : simulations/s, secondes pour 800 simulations, et part des positions envoyées au grand réseau.
Attention : appeler moins souvent le grand réseau va plus vite mais peut coûter de la force ; une recherche en
gros lots explore un peu moins finement. La force se mesure ensuite en parties (flair.uci_match).
"""
import argparse
import time

import chess
import torch

from .coreml import make_evaluator
from .evaluator import CascadeEvaluator
from .mcts import MCTS

FENS = [
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
    "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10",
    "2rq1rk1/pb1nbppp/1p2pn2/2pp4/3P4/1P1BPN2/PBPN1PPP/2RQ1RK1 w - - 0 12",
    "8/5pk1/6p1/3R4/5P2/6PK/r7/8 b - - 0 45",
]


def run_rust(device, batch, sims, net):
    from .fast import FastMCTS

    ev = make_evaluator(net, device)
    FastMCTS(ev, batch=batch).search(chess.Board(FENS[0]), 64, adaptive=False)  # échauffement
    done, t = 0, time.perf_counter()
    for fen in FENS:
        done += FastMCTS(ev, batch=batch).search(chess.Board(fen), sims, adaptive=False).sims
    dt = time.perf_counter() - t
    return done / dt, dt / len(FENS), 1.0


def run(small_device, strong_device, batch, sims, net, strong, critical=0.5, confidence=0.2, half=False, large_only=False):
    small = make_evaluator(strong if large_only else net, small_device, half=half)
    ev = small
    strong = None if large_only else strong
    if strong:
        ev = CascadeEvaluator(small, make_evaluator(strong, strong_device, half=half),
                              critical_threshold=critical, confidence_threshold=confidence)
    MCTS(ev, batch=batch).search(chess.Board(FENS[0]), 64, adaptive=False)  # échauffement
    if strong:
        ev.escalated, ev.stats.positions = 0, 0
    done, t = 0, time.perf_counter()
    for fen in FENS:
        done += MCTS(ev, batch=batch).search(chess.Board(fen), sims, adaptive=False).sims
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    dt = time.perf_counter() - t
    share = ev.strong_share() if strong else 0.0
    return done / dt, dt / len(FENS), share


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="models/flair/flair-small-v3.pt")
    ap.add_argument("--strong-net", default="models/flair/flair-large-v3b.pt")
    ap.add_argument("--sims", type=int, default=800)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--profile", action="store_true", help="profil détaillé de la meilleure configuration Neural Engine")
    args = ap.parse_args()
    mps = torch.backends.mps.is_available()
    try:
        import coremltools  # noqa: F401
        ane = mps  # Core ML ne s'exécute que sur macOS
    except ImportError:
        ane = False
        print("(coremltools absent : pas de test Neural Engine)")
    if args.profile:
        import cProfile
        import pstats

        kw = dict(small_device="ane", strong_device="ane", batch=128) if ane else dict(small_device="cpu", strong_device="mps" if mps else "cpu", batch=64)
        run(sims=args.sims, net=args.net, strong=args.strong_net, **kw)  # charge et chauffe
        prof = cProfile.Profile()
        prof.enable()
        rate, _, _ = run(sims=args.sims, net=args.net, strong=args.strong_net, **kw)
        prof.disable()
        print(f"profil ({kw}) : {rate:,.0f} simulations/s ; fonctions les plus coûteuses (temps propre) :")
        pstats.Stats(prof).sort_stats("tottime").print_stats(18)
        return
    print(f"{args.sims} simulations sur {len(FENS)} positions · réseaux : {args.net} + {args.strong_net}")
    print(f"{'configuration':<52} {'simulations/s':>13} {'s par coup':>11} {'grand réseau':>13}")
    configs = []
    if args.all or not mps:
        configs += [("CPU 4 cœurs, lots de 32", dict(small_device="cpu", strong_device="cpu", batch=32), 4)]
    if mps:
        for b in (64, 128):
            configs.append((f"référence : petit CPU + grand GPU, lots de {b}", dict(small_device="cpu", strong_device="mps", batch=b), 1))
    if ane:
        for b in (64, 128, 256):
            configs.append((f"petit CPU + grand Neural Engine, lots de {b}", dict(small_device="cpu", strong_device="ane", batch=b), 1))
        for b in (64, 128, 256):
            configs.append((f"petit + grand Neural Engine, lots de {b}", dict(small_device="ane", strong_device="ane", batch=b), 1))
        for b in (64, 128, 256):
            configs.append((f"grand réseau seul (partout), Neural Engine, lots de {b}", dict(small_device="ane", strong_device="ane", batch=b, large_only=True), 1))
    from .fast import available as rust_available

    if rust_available():
        dev = "ane" if ane else "mps" if mps else "cpu"
        for b in (64, 128, 256):
            configs.append((f"RUST : grand réseau partout ({dev}), lots de {b}", dict(rust=True, device=dev, batch=b), 1 if dev != "cpu" else 4))
    else:
        print("(recherche Rust non compilée : pas de test Rust)")
    if args.all:
        best = ("ane", "ane") if ane else ("cpu", "mps") if mps else ("cpu", "cpu")
        for crit, conf in ((0.5, 0.2), (0.5, 0.15), (0.5, 0.12), (0.5, 0.1)):
            configs.append((f"seuils grand réseau : critique {crit}, confiance {conf}",
                            dict(small_device=best[0], strong_device=best[1], batch=128, critical=crit, confidence=conf), 1))
    for name, kw, threads in configs:
        torch.set_num_threads(threads)
        try:
            if kw.pop("rust", False):
                rate, per_move, share = run_rust(sims=args.sims, net=args.strong_net, **kw)
            else:
                rate, per_move, share = run(sims=args.sims, net=args.net, strong=args.strong_net or None, **kw)
            print(f"{name:<52} {rate:>13,.0f} {per_move:>11.2f} {share:>12.0%}", flush=True)
        except Exception as e:  # une configuration qui échoue ne doit pas arrêter les autres
            print(f"{name:<52} échec : {type(e).__name__}: {str(e)[:80]}", flush=True)


if __name__ == "__main__":
    main()
