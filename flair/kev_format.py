"""Le format Kev : comment une position d'échecs devient une requête « System One ».

Même forme que la démo d'échecs du dépôt Kev : l'état, c'est la position
(échiquier, FEN, coups joués), et on pose trois questions en UN seul passage :
  move       (choice) : quel est le meilleur coup ? les options sont les coups légaux
  evaluation (score)  : qui est mieux ? 5 niveaux, du point de vue des Blancs
  critical   (noul)   : position critique (un seul coup tient) ?

Les MÊMES textes servent pour le fine-tuning (export JSONL) et pour jouer
(kev_client), sinon le modèle verrait au jeu des questions qu'il n'a jamais apprises.

Usage (export pour le fine-tuning) :
  python -m flair.kev_format --data data/positions.jsonl --out data/kev_train.jsonl --heldout data/kev_heldout.jsonl
"""
import argparse
import json
import random

import chess

PIECE = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}
EVAL_LEVELS = ["Black is clearly winning", "Black is better", "Roughly equal", "White is better", "White is clearly winning"]
CRITICAL_INSTRUCTIONS = "Is this a critical position where only one move keeps the balance for the side to move?"


def describe(board: chess.Board, move: chess.Move) -> str:
    if board.is_castling(move):
        text = "castles kingside" if board.is_kingside_castling(move) else "castles queenside"
    else:
        text = f"{PIECE[board.piece_type_at(move.from_square)]} {chess.square_name(move.from_square)} to {chess.square_name(move.to_square)}"
        captured = board.piece_type_at(move.to_square) or (chess.PAWN if board.is_en_passant(move) else None)
        if captured:
            text += f", captures {PIECE[captured]}"
        if move.promotion:
            text += f", promotes to {PIECE[move.promotion]}"
    if board.gives_check(move):
        board.push(move)
        text += ", checkmate" if board.is_checkmate() else ", gives check"
        board.pop()
    return text


def history_text(start: chess.Board, moves: list[chess.Move]) -> str:
    return start.variation_san(moves) if moves else "(start of the excerpt)"


def build_request(board: chess.Board, recent: list[chess.Move] | None = None) -> tuple[dict, dict[str, chess.Move]]:
    """Renvoie la requête Kev et la table SAN -> coup."""
    recent = recent if recent is not None else list(board.move_stack[-16:])
    start = board.copy()
    for _ in recent:
        start.pop()
    side = "White" if board.turn == chess.WHITE else "Black"
    san_to_move, criteria = {}, {}
    for m in board.legal_moves:
        san = board.san(m)
        san_to_move[san] = m
        criteria[san] = describe(board, m)
    req = {
        "state": {
            "game": "chess",
            "side_to_move": side,
            "board": str(board),
            "fen": board.fen(),
            "recent_moves": history_text(start, recent),
            "in_check": board.is_check(),
        },
        "model": "kev-latest",
        "questions": {
            "move": {"type": "choice", "instructions": f"You are playing {side}. Choose the best legal move for {side} in this position.", "criteria": criteria},
            "evaluation": {"type": "score", "instructions": "Who is better in this position, before the move is played?", "criteria": EVAL_LEVELS},
            "critical": {"type": "noul", "instructions": CRITICAL_INSTRUCTIONS},
        },
    }
    return req, san_to_move


def white_level(row: dict, board: chess.Board) -> int:
    w, d, l = row["wdl"]
    e = w + 0.5 * d  # espérance de score pour le camp qui joue
    if board.turn == chess.BLACK:
        e = 1 - e
    return 0 if e < 0.15 else 1 if e < 0.40 else 2 if e <= 0.60 else 3 if e <= 0.85 else 4


def row_to_record(row: dict, excerpt: int = 16) -> dict:
    """Une position annotée -> un exemple d'entraînement Kev (requête + labels)."""
    board = chess.Board()
    for uci in row["history"]:  # les parties partent toujours de la position initiale
        board.push(chess.Move.from_uci(uci))
    assert board.fen() == row["fen"], "historique incohérent avec la FEN"
    req, san_to_move = build_request(board, list(board.move_stack[-excerpt:]))
    best = chess.Move.from_uci(row["best"])
    best_san = next(s for s, m in san_to_move.items() if m == best)
    q = req["questions"]
    q["move"]["label"] = best_san
    q["evaluation"]["label"] = white_level(row, board)
    q["critical"]["label"] = bool(row["only_move"])
    del req["model"]
    return req


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/positions.jsonl"])
    ap.add_argument("--out", default="data/kev_train.jsonl")
    ap.add_argument("--heldout", default="data/kev_heldout.jsonl")
    ap.add_argument("--heldout_frac", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=0, help="nombre max de positions (0 = toutes)")
    args = ap.parse_args()
    rows = [json.loads(l) for path in args.data for l in open(path)]
    if args.limit:
        rows = rows[: args.limit]
    n_held = int(len(rows) * args.heldout_frac)
    with open(args.out, "w") as tr, open(args.heldout, "w") as ho:
        for i, row in enumerate(rows):
            (ho if i >= len(rows) - n_held else tr).write(json.dumps(row_to_record(row)) + "\n")
    print(f"{len(rows) - n_held} exemples d'entraînement -> {args.out}\n{n_held} exemples de test -> {args.heldout}")


if __name__ == "__main__":
    main()
