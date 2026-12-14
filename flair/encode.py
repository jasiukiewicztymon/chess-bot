"""Encodage d'une position pour le réseau.

Le réseau voit toujours la position du point de vue du camp qui joue :
si ce sont les Noirs, l'échiquier est retourné verticalement. Ainsi
« mes pièces » sont toujours en bas, et le réseau n'a pas à apprendre
deux fois les mêmes motifs.
"""
import chess
import numpy as np

N_PLANES = 18
# 64*64 cases départ->arrivée (promotion dame incluse) + 72 sous-promotions
N_POLICY = 4096 + 72
_UNDERPROMO = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}


def _sq(square: int, flip: bool) -> int:
    return chess.square_mirror(square) if flip else square


def board_planes(board: chess.Board) -> np.ndarray:
    """18 plans 8x8 : 6 types de pièces x 2 camps, 4 droits de roque, en passant, règle des 50 coups."""
    flip = board.turn == chess.BLACK
    x = np.zeros((N_PLANES, 8, 8), dtype=np.float32)
    for square, piece in board.piece_map().items():
        s = _sq(square, flip)
        plane = (piece.piece_type - 1) + (0 if piece.color == board.turn else 6)
        x[plane, s // 8, s % 8] = 1.0
    us, them = board.turn, not board.turn
    x[12] = board.has_kingside_castling_rights(us)
    x[13] = board.has_queenside_castling_rights(us)
    x[14] = board.has_kingside_castling_rights(them)
    x[15] = board.has_queenside_castling_rights(them)
    if board.ep_square is not None and board.has_legal_en_passant():  # même règle que la FEN des données
        s = _sq(board.ep_square, flip)
        x[16, s // 8, s % 8] = 1.0
    x[17] = min(board.halfmove_clock, 100) / 100.0
    return x


def move_index(move: chess.Move, flip: bool) -> int:
    f, t = _sq(move.from_square, flip), _sq(move.to_square, flip)
    if move.promotion and move.promotion != chess.QUEEN:
        direction = chess.square_file(t) - chess.square_file(f) + 1  # 0, 1 ou 2
        return 4096 + (chess.square_file(f) * 3 + direction) * 3 + _UNDERPROMO[move.promotion]
    return f * 64 + t


def legal_moves_and_indices(board: chess.Board):
    flip = board.turn == chess.BLACK
    moves = list(board.legal_moves)
    return moves, np.array([move_index(m, flip) for m in moves], dtype=np.int64)


def mirror_files_index(idx: np.ndarray) -> np.ndarray:
    """Indice de coup après symétrie gauche-droite (a<->h). Valable seulement sans droits de roque."""
    idx = np.asarray(idx)
    out = idx.copy()
    reg = idx < 4096
    f, t = idx[reg] // 64, idx[reg] % 64
    out[reg] = (f ^ 7) * 64 + (t ^ 7)
    up = idx[~reg] - 4096
    file, rest = up // 9, up % 9
    direction, piece = rest // 3, rest % 3
    out[~reg] = 4096 + ((7 - file) * 3 + (2 - direction)) * 3 + piece
    return out
