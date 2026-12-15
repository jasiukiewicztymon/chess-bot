"""Tables de finales Syzygy : résultat exact dès qu'il reste peu de pièces.

Deux usages :
  - à la racine : si la position est dans la table, on joue le coup parfait (sans recherche) ;
  - dans la recherche : une feuille dans la table reçoit sa valeur exacte (+1 / 0 / -1) au lieu
    de l'estimation du réseau, ce qui guide la recherche vers les finales gagnantes avant même
    d'y arriver.

Tables : https://tablebase.lichess.ovh/tables/standard/3-4-5/ (~940 Mo pour 3 à 5 pièces).
"""
from __future__ import annotations

import os

import chess
import chess.syzygy

from .evaluator import Eval


class Tablebase:
    def __init__(self, path: str, max_pieces: int = 5):
        self.tb = chess.syzygy.open_tablebase(path)
        self.max_pieces = max_pieces
        self.hits = 0

    def covers(self, board: chess.Board) -> bool:
        return chess.popcount(board.occupied) <= self.max_pieces and not board.castling_rights

    def wdl(self, board: chess.Board):
        """+2 gain, +1 gain annulé par la règle des 50 coups, 0 nulle, -1, -2 ; None si absent."""
        if not self.covers(board):
            return None
        return self.tb.get_wdl(board)

    def value(self, board: chess.Board):
        """Valeur pour le camp qui joue : +1, 0 ou -1 (les gains « maudits » comptent comme nulles)."""
        w = self.wdl(board)
        if w is None:
            return None
        return 1.0 if w == 2 else -1.0 if w == -2 else 0.0

    def best_move(self, board: chess.Board):
        """Le coup parfait : meilleur résultat, puis le chemin le plus court vers le gain
        (ou le plus long vers la défaite). None si la position n'est pas couverte."""
        if not self.covers(board):
            return None
        best, best_key = None, None
        for move in board.legal_moves:
            board.push(move)
            try:
                if board.is_checkmate():
                    key = (3, 0)
                else:
                    w = self.tb.get_wdl(board)
                    d = self.tb.get_dtz(board)
                    if w is None or d is None:
                        key = None
                    else:
                        w = -w
                        zeroing = board.halfmove_clock == 0
                        # gain : le plus vite possible (dtz petit, coups qui remettent le compteur à zéro d'abord)
                        # défaite : le plus tard possible
                        key = (w, (1 if zeroing else 0) - abs(d) / 1000) if w > 0 else (w, abs(d) / 1000)
            finally:
                board.pop()
            if key is not None and (best_key is None or key > best_key):
                best, best_key = move, key
        if best is not None:
            self.hits += 1
        return best


class TablebaseEvaluator:
    """Enveloppe un évaluateur : valeur exacte pour les positions couvertes par la table."""

    def __init__(self, inner, tablebase: Tablebase):
        self.inner, self.tablebase = inner, tablebase
        self.stats = getattr(inner, "stats", None)
        self.exact = 0

    def evaluate(self, boards):
        out = self.inner.evaluate(boards)
        for i, b in enumerate(boards):
            v = self.tablebase.value(b) if out[i].moves else None
            if v is not None:
                e = out[i]
                out[i] = Eval(e.moves, e.priors, v, 0.0, e.source + "+tb")
                self.exact += 1
        return out


def open_if_exists(path: str | None):
    if path and os.path.isdir(path) and any(f.endswith(".rtbw") for f in os.listdir(path)):
        return Tablebase(path)
    return None
