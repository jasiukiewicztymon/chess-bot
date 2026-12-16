"""Exporte un réseau Flair au format ONNX, pour l'exécutable autonome (rust/flair_core, binaire « flair »).

  python -m flair.export_onnx models/flair/flair-large-v3b.pt dist/flair.onnx

Entrée « x » (N, 18, 8, 8) ; sorties « policy » (logits, N x 4168), « wdl » (probabilités), « aux » (probabilités).
"""
import sys

import torch

from .coreml import _Probs
from .model import load


def export(src: str, dst: str):
    model = load(src, "cpu")
    if model.threat or model.buckets > 1:
        raise SystemExit("seuls les réseaux simples (sans expert « menace » ni « phases ») sont pris en charge")
    m = _Probs(model).eval()
    x = torch.zeros(8, 18, 8, 8)
    axes = {"x": {0: "n"}, "policy": {0: "n"}, "wdl": {0: "n"}, "aux": {0: "n"}}
    torch.onnx.export(m, (x,), dst, input_names=["x"], output_names=["policy", "wdl", "aux"],
                      dynamic_axes=axes, opset_version=17, dynamo=False)
    print("écrit :", dst)


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2])
