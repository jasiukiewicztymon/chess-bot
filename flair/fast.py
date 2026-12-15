"""La recherche de Flair en Rust (module `flair_core`, dossier rust/flair_core), avec la même interface que MCTS.

Seul le réseau reste en Python : la génération des coups, l'encodage et l'arbre tournent en Rust.
Le réseau est n'importe quel évaluateur qui a une méthode `_forward(planes)` (NetEvaluator, CoreMLEvaluator).

  from flair.fast import FastMCTS, available
  m = FastMCTS(make_evaluator("models/flair/flair-large-v3b.pt", "ane"), batch=128)
  r = m.search(board, max_sims=1600)

Différences avec flair.mcts : un seul réseau (pas de cascade : sur le Neural Engine le grand réseau partout est
plus rapide et meilleur), et les tables de finales ne sont consultées qu'à la racine (par le moteur UCI).
"""
from __future__ import annotations

import time

import chess
import numpy as np

from .mcts import SearchResult

try:
    import flair_core
except ImportError:  # module Rust pas encore compilé
    flair_core = None


def available() -> bool:
    return flair_core is not None


class _Child:
    """Imite un nœud Python (N, q()) pour l'affichage UCI."""

    def __init__(self, n, q):
        self.N, self._q = n, q

    def q(self):
        return self._q


class _Root:
    def __init__(self, visits):
        self.children = {chess.Move.from_uci(m): _Child(n, q) for m, n, q in visits}


class FastMCTS:
    def __init__(self, evaluator, c_puct: float = 1.8, fpu_reduction: float = 0.25, batch: int = 128):
        if flair_core is None:
            raise ImportError("module Rust flair_core absent : compile-le (scripts/mac/Compiler la recherche Rust.command)")
        self.ev = evaluator

        def forward(x):
            p, w, a = evaluator._forward(np.ascontiguousarray(x, dtype=np.float32))
            return (np.ascontiguousarray(p, dtype=np.float32), np.ascontiguousarray(w, dtype=np.float32),
                    np.ascontiguousarray(a, dtype=np.float32))

        self.core = flair_core.Search(forward, c_puct, fpu_reduction, batch)
        self.root = None  # dernier résumé de la racine (pour l'interface UCI)

    def clear(self):
        self.core.clear()
        self.root = None

    def advance(self, move, board_after):  # l'arbre est réutilisé automatiquement d'après l'historique
        pass

    def search(self, board: chess.Board, max_sims: int = 800, adaptive: bool = True, min_sims: int = 16,
               easy_share: float = 0.92, critical_bonus: float = 2.0, deadline: float | None = None,
               stop=None, on_batch=None, root_noise=None, noise_eps: float = 0.25) -> SearchResult:
        start = board.root()
        moves = [m.uci() for m in board.move_stack]
        time_limit = None if deadline is None else max(0.0, deadline - time.perf_counter())
        cb = None
        if on_batch is not None:
            def cb(sims, move, n, q):
                on_batch(_Root([(move, n, q)]), sims)
        best, sims, value, critical, visits, early = self.core.search(
            start.fen(), moves, max_sims, adaptive, min_sims, easy_share, critical_bonus, time_limit, stop, cb,
            None if root_noise is None else [float(v) for v in root_noise], noise_eps)
        self.root = _Root(visits)
        self.last_visits = visits  # [(coup UCI, visites, q)], du plus visité au moins visité
        return SearchResult(chess.Move.from_uci(best), sims, value, critical, {m: n for m, n, _ in visits}, early)
