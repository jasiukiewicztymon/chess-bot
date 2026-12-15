"""Flair sur le Neural Engine des Mac Apple Silicon, via Core ML.

PyTorch n'utilise que le processeur et le GPU (MPS) ; la puce dédiée aux réseaux de neurones (Neural Engine)
n'est accessible que par Core ML. On convertit chaque réseau en un « .mlpackage » en float16, avec quelques
tailles de lot fixes (le Neural Engine n'accepte que des formes connues à l'avance).

  python -m flair.coreml export --net models/flair/flair-large-v3.pt      # -> models/flair/flair-large-v3.mlpackage
  python -m flair.coreml check  --net models/flair/flair-large-v3.pt      # compare Core ML et PyTorch (Mac seulement)

La conversion marche aussi sous Linux ; l'exécution demande macOS.
"""
from __future__ import annotations

import argparse
import os
import time
import types

import numpy as np
import torch
from torch import nn

from .encode import N_PLANES, N_THREAT
from .evaluator import NetEvaluator, Stats
from .model import load

BATCHES = (8, 16, 32, 64, 128, 256)


class _Probs(nn.Module):
    """Le réseau + softmax/sigmoïde, pour que Core ML renvoie directement des probabilités."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        p, v, a = self.net(x)
        return p, torch.softmax(v, 1), torch.sigmoid(a)


def default_out(net_path: str) -> str:
    return os.path.splitext(net_path)[0] + ".mlpackage"


def export(net_path: str, out: str | None = None, batches=BATCHES) -> str:
    import coremltools as ct

    model = load(net_path, "cpu")
    if model.buckets > 1:
        raise SystemExit("réseaux à « phases » (buckets) pas encore pris en charge par l'export Core ML")
    planes = N_PLANES + (N_THREAT if model.threat else 0)
    wrapped = _Probs(model).eval()
    example = torch.zeros(batches[0], planes, 8, 8)
    with torch.no_grad():
        traced = torch.jit.trace(wrapped, example)
    shape = ct.EnumeratedShapes(shapes=[(b, planes, 8, 8) for b in batches], default=(batches[0], planes, 8, 8))
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name="x", shape=shape, dtype=np.float32)],
        outputs=[ct.TensorType(name="policy"), ct.TensorType(name="wdl"), ct.TensorType(name="aux")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS14,
    )
    ml.user_defined_metadata["threat"] = str(int(model.threat))
    ml.user_defined_metadata["batches"] = ",".join(map(str, batches))
    ml.user_defined_metadata["source"] = os.path.basename(net_path)
    out = out or default_out(net_path)
    ml.save(out)
    return out


class CoreMLEvaluator(NetEvaluator):
    """Même interface que NetEvaluator, mais le réseau tourne via Core ML.

    units : "ALL" (Core ML choisit), "CPU_AND_NE" (Neural Engine), "CPU_AND_GPU", "CPU_ONLY".
    """

    def __init__(self, path: str, units: str = "ALL", cache_size: int = 200_000):
        import coremltools as ct

        self.ml = ct.models.MLModel(path, compute_units=getattr(ct.ComputeUnit, units))
        meta = self.ml.user_defined_metadata
        self.batches = sorted(int(b) for b in meta.get("batches", ",".join(map(str, BATCHES))).split(","))
        self.model = types.SimpleNamespace(threat=meta.get("threat", "0") == "1")
        self.device = torch.device("cpu")
        self.half = False
        self.cache: dict = {}
        self.cache_size = cache_size
        self.stats = Stats()

    def _forward(self, x: np.ndarray):
        n = len(x)
        outs = []
        for start in range(0, n, self.batches[-1]):
            chunk = x[start:start + self.batches[-1]]
            b = next(s for s in self.batches if s >= len(chunk))
            if b > len(chunk):
                chunk = np.concatenate([chunk, np.zeros((b - len(chunk),) + chunk.shape[1:], np.float32)])
            r = self.ml.predict({"x": chunk.astype(np.float32, copy=False)})
            m = min(len(chunk), n - start)
            outs.append((r["policy"][:m], r["wdl"][:m], r["aux"][:m]))
        return tuple(np.concatenate([o[k] for o in outs]).astype(np.float32) for k in range(3))


UNITS = {"coreml": "ALL", "ane": "CPU_AND_NE", "coreml-gpu": "CPU_AND_GPU", "coreml-cpu": "CPU_ONLY"}


def make_evaluator(net_path: str, device: str, half: bool = False):
    """device : "cpu" / "mps" / "cuda" (PyTorch) ou "ane" / "coreml" / "coreml-gpu" / "coreml-cpu" (Core ML).
    Pour Core ML, le .mlpackage à côté du .pt est créé au premier usage s'il manque."""
    if device in UNITS:
        ml = default_out(net_path)
        if not os.path.exists(ml):
            export(net_path, ml)
        return CoreMLEvaluator(ml, UNITS[device])
    return NetEvaluator(net_path, device, half=half)


def check(net_path: str, ml_path: str, units: str = "ALL", n: int = 256):
    """Écart entre Core ML (float16) et PyTorch sur des positions de test, et vitesse brute du réseau."""
    import chess

    from .encode import board_planes, threat_planes

    rng = np.random.default_rng(0)
    boards = []
    for _ in range(n):
        b = chess.Board()
        for _ in range(int(rng.integers(0, 60))):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(moves[int(rng.integers(len(moves)))])
        boards.append(b)
    torch_ev, ml_ev = NetEvaluator(net_path, "cpu"), CoreMLEvaluator(ml_path, units)
    if torch_ev.model.threat:
        x = np.stack([np.concatenate([board_planes(b), threat_planes(b)]) for b in boards])
    else:
        x = np.stack([board_planes(b) for b in boards])
    tp, tw, _ = torch_ev._forward(x)
    mp, mw, _ = ml_ev._forward(x)
    same_top = float(np.mean(tp[:, :4096].argmax(1) == mp[:, :4096].argmax(1)))
    v_err = float(np.abs((tw[:, 0] - tw[:, 2]) - (mw[:, 0] - mw[:, 2])).mean())
    print(f"coup préféré identique : {same_top:.1%} · écart moyen de value : {v_err:.4f}")
    for b in (8, 32, 64, 128, 256):
        xb = x[:b] if b <= n else np.concatenate([x] * (b // n + 1))[:b]
        for ev, name in ((torch_ev, "PyTorch CPU"), (ml_ev, f"Core ML {units}")):
            ev._forward(xb)
            t = time.perf_counter()
            for _ in range(10):
                ev._forward(xb)
            dt = (time.perf_counter() - t) / 10
            print(f"lot de {b:>3} · {name:<18} {b / dt:>10,.0f} positions/s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["export", "check"])
    ap.add_argument("--net", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--units", default="ALL")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    if args.action == "export":
        print("écrit :", export(args.net, args.out))
    else:
        check(args.net, args.out or default_out(args.net), args.units)


if __name__ == "__main__":
    main()
