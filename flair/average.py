"""Moyenne des poids de deux réseaux Flair de même architecture (souvent meilleure que chacun des deux quand ils
partent du même point : « weight averaging » / « model soup »).

  python -m flair.average models/flair/flair-large-v3b.pt models/flair/flair-large-v4sp-full.pt models/flair/flair-large-moy.pt [poids_du_premier]
"""
import sys

import torch

from .model import load, save


def average(a_path, b_path, out, w=0.5):
    a, b = load(a_path, "cpu"), load(b_path, "cpu")
    if a.config != b.config:
        raise SystemExit("architectures différentes : moyenne impossible")
    sb = b.state_dict()
    mixed = {}
    for k, v in a.state_dict().items():
        mixed[k] = (w * v.float() + (1 - w) * sb[k].float()).to(v.dtype) if v.is_floating_point() else v
    a.load_state_dict(mixed)
    save(a, out, {"average_of": [a_path, b_path], "weight_first": w})
    print(f"écrit : {out} ({w:.2f} × {a_path} + {1 - w:.2f} × {b_path})")


if __name__ == "__main__":
    average(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 0.5)
