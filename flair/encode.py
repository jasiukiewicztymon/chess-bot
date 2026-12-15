"""Encodage d'une position pour le réseau.

Le réseau voit toujours la position du point de vue du camp qui joue :
si ce sont les Noirs, l'échiquier est retourné verticalement. Ainsi
« mes pièces » sont toujours en bas, et le réseau n'a pas à apprendre
deux fois les mêmes motifs.
"""
import chess
import numpy as np

N_PLANES = 18
N_THREAT = 7  # plans de l'expert « menace et captures » (voir threat_planes)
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


_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}


def threat_squares(board: chess.Board):
    """L'expert « menace et captures » : 7 ensembles de cases, calculés exactement.

      0 cases attaquées par l'adversaire        1 cases attaquées par nous
      2 nos pièces en prise                      3 ses pièces en prise
      4 départ de sa menace s'il avait le trait : un mat, sinon sa meilleure capture
      5 arrivée de ce coup                        6 cases d'où il pourrait nous donner échec

    « En prise » : attaquée, et non défendue ou attaquée par une pièce de moindre valeur.
    Renvoie 7 masques de 64 bits (cases réelles, pas encore retournées)."""
    us, them = board.turn, not board.turn
    att = [0, 0]
    hang = [0, 0]
    for i, (side, other) in enumerate(((them, us), (us, them))):
        for sq in chess.SQUARES:
            if board.is_attacked_by(side, sq):
                att[i] |= 1 << sq
    for i, (owner, attacker) in enumerate(((us, them), (them, us))):
        for sq in chess.scan_forward(board.occupied_co[owner] & ~board.kings):
            attackers = board.attackers(attacker, sq)
            if not attackers:
                continue
            value = _VALUE[board.piece_type_at(sq)]
            cheapest = min(_VALUE[board.piece_type_at(a)] for a in attackers)
            if not board.is_attacked_by(owner, sq) or cheapest < value:
                hang[i] |= 1 << sq
    threat_from = threat_to = checks = 0
    if not board.is_check():
        b = board.copy(stack=False)
        b.push(chess.Move.null())  # on passe le trait : que ferait l'adversaire ?
        best_gain = 0
        for m in b.legal_moves:
            if b.is_capture(m):
                victim = chess.PAWN if b.is_en_passant(m) else b.piece_type_at(m.to_square)
                gain = _VALUE[victim] - (_VALUE[b.piece_type_at(m.from_square)] if b.is_attacked_by(us, m.to_square) else 0)
                if gain > best_gain:
                    best_gain, threat_from, threat_to = gain, 1 << m.from_square, 1 << m.to_square
            if b.gives_check(m):
                checks |= 1 << m.to_square
                b.push(m)
                mate = b.is_checkmate()
                b.pop()
                if mate and best_gain < 1000:  # une menace de mat passe avant toute capture
                    best_gain, threat_from, threat_to = 1000, 1 << m.from_square, 1 << m.to_square
    return [att[0], att[1], hang[0], hang[1], threat_from, threat_to, checks]


def threat_planes(board: chess.Board) -> np.ndarray:
    """Les 7 plans de l'expert, du point de vue du camp qui joue (même retournement que board_planes)."""
    flip = board.turn == chess.BLACK
    x = np.zeros((N_THREAT, 64), dtype=np.float32)
    for k, mask in enumerate(threat_squares(board)):
        for sq in chess.scan_forward(mask):
            x[k, _sq(sq, flip)] = 1.0
    return x.reshape(N_THREAT, 8, 8)


def mirror_mask(mask: int) -> int:
    return chess.flip_vertical(mask)
