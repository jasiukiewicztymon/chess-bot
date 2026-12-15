"""Livre d'ouvertures construit à partir de parties de joueurs à 2400+ (Lichess Elite Database).

Format (JSON, éventuellement gzippé) : { "<clé polyglot en hexa>": [[coup uci, parties, score], ...] }
où score est la moyenne des points marqués par le camp qui joue ce coup.

Choix d'un coup : parmi les coups assez joués et qui ne réussissent pas nettement moins bien que le
meilleur, tirage pondéré par le nombre de parties (de la variété, sans coups douteux).
"""
from __future__ import annotations

import gzip
import json
import random

import chess
import chess.polyglot


class Book:
    def __init__(self, entries: dict, max_ply: int = 20, min_games: int = 20, min_share: float = 0.05,
                 max_score_drop: float = 0.06, seed: int | None = None):
        self.entries = entries
        self.max_ply, self.min_games = max_ply, min_games
        self.min_share, self.max_score_drop = min_share, max_score_drop
        self.rng = random.Random(seed)
        self.hits = 0

    @classmethod
    def load(cls, path: str, **kw) -> "Book":
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as f:
            return cls(json.load(f), **kw)

    @staticmethod
    def key(board: chess.Board) -> str:
        return format(chess.polyglot.zobrist_hash(board), "016x")

    def candidates(self, board: chess.Board):
        if board.ply() >= self.max_ply:
            return []
        moves = self.entries.get(self.key(board))
        if not moves:
            return []
        total = sum(n for _, n, _ in moves)
        if total < self.min_games:
            return []
        legal = set(board.legal_moves)
        ok = [(chess.Move.from_uci(u), n, s) for u, n, s in moves if n >= self.min_share * total]
        ok = [(m, n, s) for m, n, s in ok if m in legal]
        if not ok:
            return []
        best = max(s for _, n, s in ok if n >= 0.2 * max(n for _, n, _ in ok))
        return [(m, n, s) for m, n, s in ok if s >= best - self.max_score_drop]

    def move(self, board: chess.Board):
        c = self.candidates(board)
        if not c:
            return None
        self.hits += 1
        return self.rng.choices([m for m, _, _ in c], weights=[n for _, n, _ in c])[0]


_COMMENT = __import__("re").compile(r"\{[^}]*\}|\([^()]*\)|\$\d+")
_RESULTS = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def opening_moves(result: str, movetext: str, max_ply: int = 20):
    """Parcourt les premiers demi-coups d'une partie PGN.
    Renvoie [(clé polyglot, coup uci, points du camp qui joue)] ; [] si le résultat est inconnu."""
    if result not in _RESULTS:
        return []
    white_pts = _RESULTS[result]
    text = movetext
    for _ in range(3):  # commentaires et variations, éventuellement imbriqués
        text = _COMMENT.sub(" ", text)
    board, out = chess.Board(), []
    for tok in text.split():
        if board.ply() >= max_ply or tok in _RESULTS or tok == "*":
            break
        tok = tok.rsplit(".", 1)[-1]  # "12.e4" -> "e4", "12..." -> ""
        if not tok:
            continue
        try:
            move = board.parse_san(tok)
        except ValueError:
            break
        pts = white_pts if board.turn == chess.WHITE else 1 - white_pts
        out.append((Book.key(board), move.uci(), pts))
        board.push(move)
    return out
