"""Format compact : une position = 12 bitboards + quelques octets, au lieu de 18 plans de flottants.

  boards  (N, 12) uint64  pièces, du point de vue du camp qui joue (le mien d'abord), case i = bit i
  meta    (N, 4)  uint8   [droits de roque (4 bits), case en passant + 1 (0 = aucune), règle des 50 coups, symétrie a<->h permise]
  policy  (N,)    int16   indice du meilleur coup (voir encode.move_index)
  wdl     (N, 3)  float16 gain / nulle / perte pour le camp qui joue
  aux     (N, 2)  uint8   [un seul coup tient, roi en danger]
  legal_off (N+1,) int64 et legal (M,) int16 : indices des coups légaux de chaque position
  feat    (N, 7)  uint64  expert « menace et captures » (encode.threat_squares), même retournement

~150 octets par position, coups légaux compris : 10 millions de positions tiennent dans 1,5 Go.

Usage :
  python -m flair.pack data/positions_c.jsonl data/packed/c        # un .jsonl ou .jsonl.gz -> un dossier
"""
import argparse
import gzip
import json
import multiprocessing as mp
import os
import time

import chess
import numpy as np

from .encode import N_PLANES, N_THREAT, legal_moves_and_indices, move_index, threat_squares

FIELDS = ("boards", "meta", "policy", "wdl", "aux", "legal_off", "legal")
OPTIONAL = ("feat",)


def pack_row(row: dict):
    board = chess.Board(row["fen"])
    flip = board.turn == chess.BLACK
    view = board.mirror() if flip else board  # après mirror(), le camp qui joue est toujours « Blanc »
    boards = np.zeros(12, dtype=np.uint64)
    for pt in range(1, 7):
        boards[pt - 1] = view.pieces_mask(pt, chess.WHITE)
        boards[pt + 5] = view.pieces_mask(pt, chess.BLACK)
    castling = (view.has_kingside_castling_rights(chess.WHITE) | view.has_queenside_castling_rights(chess.WHITE) << 1
                | view.has_kingside_castling_rights(chess.BLACK) << 2 | view.has_queenside_castling_rights(chess.BLACK) << 3)
    ep = view.ep_square + 1 if view.ep_square is not None and view.has_legal_en_passant() else 0
    meta = np.array([castling, ep, min(board.halfmove_clock, 100), int(not board.castling_rights)], dtype=np.uint8)
    _, legal = legal_moves_and_indices(board)
    policy = move_index(chess.Move.from_uci(row["best"]), flip)
    feat = np.array([chess.flip_vertical(m) if flip else m for m in threat_squares(board)], dtype=np.uint64)
    return boards, meta, policy, row["wdl"], (row["only_move"], row["king_danger"]), legal.astype(np.int16), feat


def _pack_lines(lines):
    return [pack_row(json.loads(l)) for l in lines]


def open_text(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def pack_file(path: str, workers: int | None = None, chunk: int = 5000) -> dict:
    with open_text(path) as f:
        lines = [l for l in f if l.strip()]
    parts = [lines[i:i + chunk] for i in range(0, len(lines), chunk)]
    with mp.Pool(workers or max(1, (os.cpu_count() or 2) - 1)) as pool:
        packed = [r for part in pool.imap(_pack_lines, parts) for r in part]
    n = len(packed)
    counts = np.array([len(p[5]) for p in packed], dtype=np.int64)
    return {
        "boards": np.stack([p[0] for p in packed]),
        "meta": np.stack([p[1] for p in packed]),
        "policy": np.array([p[2] for p in packed], dtype=np.int16),
        "wdl": np.array([p[3] for p in packed], dtype=np.float16),
        "aux": np.array([p[4] for p in packed], dtype=np.uint8),
        "legal_off": np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
        "legal": np.concatenate([p[5] for p in packed]) if n else np.zeros(0, np.int16),
        "feat": np.stack([p[6] for p in packed]) if n else np.zeros((0, N_THREAT), np.uint64),
    }


def save(data: dict, folder: str):
    os.makedirs(folder, exist_ok=True)
    for k in FIELDS + OPTIONAL:
        if k in data:
            np.save(os.path.join(folder, f"{k}.npy"), data[k])


def load(path: str) -> dict:
    """Un dossier packé, ou un .jsonl / .jsonl.gz packé à la volée."""
    if os.path.isdir(path):
        d = {k: np.load(os.path.join(path, f"{k}.npy")) for k in FIELDS}
        for k in OPTIONAL:
            if os.path.exists(os.path.join(path, f"{k}.npy")):
                d[k] = np.load(os.path.join(path, f"{k}.npy"))
        return d
    return pack_file(path)


def concat(datasets: list[dict]) -> dict:
    if len(datasets) == 1:
        return datasets[0]
    out = {k: np.concatenate([d[k] for d in datasets]) for k in FIELDS if k not in ("legal_off", "legal")}
    if all("feat" in d for d in datasets):
        out["feat"] = np.concatenate([d["feat"] for d in datasets])
    offs, legal, base = [np.zeros(1, np.int64)], [], 0
    for d in datasets:
        offs.append(d["legal_off"][1:] + base)
        legal.append(d["legal"])
        base += len(d["legal"])
    out["legal_off"], out["legal"] = np.concatenate(offs), np.concatenate(legal)
    return out


def decode_planes(boards: np.ndarray, meta: np.ndarray, feat: np.ndarray | None = None) -> np.ndarray:
    """(B, 12) uint64 + (B, 4) uint8 -> (B, 18, 8, 8) float32, identique à encode.board_planes.
    Avec feat (B, 7) : 7 plans de plus (expert « menace »), identiques à encode.threat_planes."""
    b = len(boards)
    bits = np.unpackbits(np.ascontiguousarray(boards).view(np.uint8).reshape(b, 12, 8), axis=2, bitorder="little")
    x = np.zeros((b, N_PLANES, 64), dtype=np.float32)
    x[:, :12] = bits.reshape(b, 12, 64)
    castling = meta[:, 0]
    for k in range(4):
        x[:, 12 + k] = ((castling >> k) & 1)[:, None]
    ep = meta[:, 1].astype(np.int64) - 1
    has_ep = ep >= 0
    x[np.nonzero(has_ep)[0], 16, ep[has_ep]] = 1.0
    x[:, 17] = (meta[:, 2] / 100.0)[:, None]
    x = x.reshape(b, N_PLANES, 8, 8)
    if feat is not None:
        f = np.unpackbits(np.ascontiguousarray(feat).view(np.uint8).reshape(b, N_THREAT, 8), axis=2, bitorder="little")
        x = np.concatenate([x, f.reshape(b, N_THREAT, 8, 8).astype(np.float32)], axis=1)
    return x


def legal_lists(data: dict, idx: np.ndarray):
    off, legal = data["legal_off"], data["legal"]
    return [legal[off[i]:off[i + 1]].astype(np.int64) for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="fichier .jsonl ou .jsonl.gz de positions")
    ap.add_argument("dst", help="dossier de sortie")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    t = time.time()
    data = pack_file(args.src, args.workers)
    save(data, args.dst)
    size = sum(os.path.getsize(os.path.join(args.dst, f"{k}.npy")) for k in FIELDS)
    n = len(data["policy"])
    print(f"{n:,} positions packées en {time.time() - t:.0f}s -> {args.dst} ({size / 1e6:.0f} Mo, {size / max(n, 1):.0f} octets/position)")


if __name__ == "__main__":
    main()
