"""Les « évaluateurs » : ce que la recherche appelle pour juger une position.

Tous renvoient, pour chaque position :
  moves    : coups légaux
  priors   : probabilité que chaque coup soit le bon (le flair)
  value    : de -1 (perdu) à +1 (gagné) pour le camp qui joue
  critical : de 0 à 1, « cette position est-elle critique ? »

NetEvaluator     : le petit réseau rapide (le brouillon)
KevEvaluator     : Kev via son serveur local (le vérificateur)
CascadeEvaluator : le brouillon partout, Kev seulement là où le brouillon hésite
"""
from __future__ import annotations

import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import chess
import numpy as np
import torch

from .encode import board_planes, legal_moves_and_indices, threat_planes
from .kev_format import EVAL_LEVELS, build_request
from .model import load


@dataclass
class Eval:
    moves: list
    priors: np.ndarray
    value: float
    critical: float
    source: str = "net"


class Stats:
    def __init__(self):
        self.positions = 0   # positions réellement évaluées (hors cache)
        self.calls = 0       # appels au modèle (un appel peut contenir un lot de positions)
        self.cache_hits = 0
        self.seconds = 0.0

    def as_dict(self):
        return dict(self.__dict__)


class NetEvaluator:
    def __init__(self, path: str, device: str = "cpu", cache_size: int = 200_000, half: bool = False):
        self.device = torch.device(device)
        self.model = load(path, self.device)
        self.half = half and self.device.type in ("mps", "cuda")
        if self.half:
            self.model = self.model.half()
        self.cache: dict = {}
        self.cache_size = cache_size
        self.stats = Stats()
        torch.set_grad_enabled(False)

    def evaluate(self, boards: list[chess.Board]) -> list[Eval]:
        out: list[Eval | None] = [None] * len(boards)
        todo = []
        for i, b in enumerate(boards):
            key = b._transposition_key()
            if key in self.cache:
                out[i] = self.cache[key]
                self.stats.cache_hits += 1
            else:
                todo.append(i)
        if todo:
            t = time.perf_counter()
            if self.model.threat:
                planes = [np.concatenate([board_planes(boards[i]), threat_planes(boards[i])]) for i in todo]
            else:
                planes = [board_planes(boards[i]) for i in todo]
            pl, wdl, aux = self._forward(np.stack(planes))
            for j, i in enumerate(todo):
                moves, idx = legal_moves_and_indices(boards[i])
                if not moves:  # mat ou pat : rien à choisir
                    out[i] = Eval([], np.zeros(0), -1.0 if boards[i].is_checkmate() else 0.0, 0.0, "net")
                    continue
                logits = pl[j, idx]
                p = np.exp(logits - logits.max())
                p /= p.sum()
                e = Eval(moves, p, float(wdl[j, 0] - wdl[j, 2]), float(aux[j, 0]), "net")
                out[i] = e
                if len(self.cache) < self.cache_size:
                    self.cache[boards[i]._transposition_key()] = e
            self.stats.positions += len(todo)
            self.stats.calls += 1
            self.stats.seconds += time.perf_counter() - t
        return out  # type: ignore[return-value]


    def _forward(self, x: np.ndarray):
        """(N, plans, 8, 8) -> logits de policy, probabilités WDL, probabilités aux (numpy)."""
        x = torch.from_numpy(x).to(self.device)
        if self.half:
            x = x.half()
        pl, vl, al = self.model(x)
        return pl.float().cpu().numpy(), torch.softmax(vl.float(), 1).cpu().numpy(), torch.sigmoid(al.float()).cpu().numpy()


class KevEvaluator:
    """Kev servi en local :  uv run --extra serve python -m kev.serve --run <ton-run> --port 8009"""

    def __init__(self, url: str = "http://127.0.0.1:8009", parallel: int = 4, timeout: float = 60):
        self.url = url.rstrip("/") + "/v1/systemone"
        self.pool = ThreadPoolExecutor(parallel)
        self.timeout = timeout
        self.cache: dict = {}
        self.stats = Stats()

    def _one(self, board: chess.Board) -> Eval:
        req, san_to_move = build_request(board)
        data = json.dumps(req).encode()
        r = urllib.request.Request(self.url, data=data, headers={"content-type": "application/json"})
        with urllib.request.urlopen(r, timeout=self.timeout) as resp:
            ans = json.loads(resp.read())["answers"]
        moves = list(san_to_move.values())
        probs = ans["move"]["probabilities"]
        p = np.array([probs.get(san, 0.0) for san in san_to_move], dtype=np.float64) + 1e-6
        p /= p.sum()
        level = ans["evaluation"]["score"]  # 0..4, du point de vue des Blancs
        white = (level / (len(EVAL_LEVELS) - 1)) * 2 - 1
        value = white if board.turn == chess.WHITE else -white
        critical = float(ans.get("critical", {}).get("noul", 0.0))
        return Eval(moves, p, value, critical, "kev")

    def evaluate(self, boards: list[chess.Board]) -> list[Eval]:
        t = time.perf_counter()
        keys = [b._transposition_key() for b in boards]
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        self.stats.cache_hits += len(boards) - len(todo)
        for i, e in zip(todo, self.pool.map(self._one, [boards[i].copy() for i in todo])):
            self.cache[keys[i]] = e
        if todo:
            self.stats.positions += len(todo)
            self.stats.calls += len(todo)
            self.stats.seconds += time.perf_counter() - t
        return [self.cache[k] for k in keys]


class CascadeEvaluator:
    """Le brouillon et le vérificateur.

    Le petit réseau évalue tout. Le gros modèle n'est appelé que si le petit
    réseau trouve la position critique (tête only_move) ou s'il hésite (son
    coup préféré a une probabilité faible).
    """

    def __init__(self, fast, strong, critical_threshold: float = 0.5, confidence_threshold: float = 0.2, mix: float = 0.75):
        self.fast, self.strong = fast, strong
        self.critical_threshold = critical_threshold
        self.confidence_threshold = confidence_threshold
        self.mix = mix  # part du gros modèle dans les priors fusionnés
        self.stats = Stats()
        self.escalated = 0

    def needs_strong(self, e: Eval) -> bool:
        return e.critical >= self.critical_threshold or float(e.priors.max()) < self.confidence_threshold

    def evaluate(self, boards: list[chess.Board]) -> list[Eval]:
        fast = self.fast.evaluate(boards)
        hard = [i for i, e in enumerate(fast) if e.moves and self.needs_strong(e)]
        out = list(fast)
        if hard:
            strong = self.strong.evaluate([boards[i] for i in hard])
            for i, s in zip(hard, strong):
                f = fast[i]
                order = {m: k for k, m in enumerate(s.moves)}
                sp = np.array([s.priors[order[m]] for m in f.moves])
                priors = self.mix * sp + (1 - self.mix) * f.priors
                out[i] = Eval(f.moves, priors / priors.sum(), s.value, max(s.critical, f.critical), "cascade")
            self.escalated += len(hard)
        self.stats.positions += len(boards)
        return out

    def strong_share(self) -> float:
        return self.escalated / max(1, self.stats.positions)


def entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / math.log(max(2, len(p))))
