"""Entraîne le petit réseau sur les positions annotées par Stockfish.

Usage :
  python -m flair.train --data data/positions.jsonl --out runs/flair-6x64.pt --blocks 6 --channels 64 --epochs 8
Sur Mac, --device auto choisit le GPU Apple (mps).
"""
import argparse
import json
import math
import os
import time

import chess
import numpy as np
import torch
import torch.nn.functional as F

from .encode import N_POLICY, board_planes, legal_moves_and_indices, mirror_files_index, move_index
from .model import FlairNet, pick_device, save


def load_dataset(paths: list[str]):
    X, P, V, A, LEGAL, SYM = [], [], [], [], [], []
    lines = [line for path in paths for line in open(path)]
    for line in lines:
        r = json.loads(line)
        board = chess.Board(r["fen"])
        flip = board.turn == chess.BLACK
        _, legal = legal_moves_and_indices(board)
        X.append(board_planes(board).astype(np.float16))
        P.append(move_index(chess.Move.from_uci(r["best"]), flip))
        V.append(r["wdl"])
        A.append([r["only_move"], r["king_danger"]])
        LEGAL.append(legal)
        SYM.append(not board.castling_rights)  # sans roque, la symétrie a<->h donne une position tout aussi valable
    return (np.stack(X), np.array(P, dtype=np.int64), np.array(V, dtype=np.float32), np.array(A, dtype=np.float32), LEGAL, np.array(SYM))


def legal_mask(legal_lists, device):
    mask = torch.full((len(legal_lists), N_POLICY), float("-inf"))
    for i, idx in enumerate(legal_lists):
        mask[i, torch.from_numpy(idx)] = 0.0
    return mask.to(device)


def run_epoch(model, data, idx, device, opt=None, batch=256, aux_w=0.5):
    X, P, V, A, LEGAL, SYM = data
    train = opt is not None
    rng = np.random.default_rng()
    model.train(train)
    tot = {"loss": 0.0, "top1": 0.0, "value": 0.0, "aux": 0.0, "n": 0}
    for s in range(0, len(idx), batch):
        b = idx[s:s + batch]
        xb, pb, legal_b = X[b].astype(np.float32), P[b].copy(), [LEGAL[i] for i in b]
        if train:  # augmentation : miroir gauche-droite d'une position sur deux quand c'est permis
            flip = SYM[b] & (rng.random(len(b)) < 0.5)
            if flip.any():
                xb[flip] = xb[flip][:, :, :, ::-1]
                pb[flip] = mirror_files_index(pb[flip])
                legal_b = [mirror_files_index(l) if f else l for l, f in zip(legal_b, flip)]
        x = torch.from_numpy(np.ascontiguousarray(xb)).to(device)
        p = torch.from_numpy(pb).to(device)
        v = torch.from_numpy(V[b]).to(device)
        a = torch.from_numpy(A[b]).to(device)
        with torch.set_grad_enabled(train):
            pl, vl, al = model(x)
            pl = pl + legal_mask(legal_b, device)  # on n'apprend qu'entre coups légaux
            lp = F.cross_entropy(pl, p)
            lv = -(v * F.log_softmax(vl, dim=1)).sum(1).mean()  # cible douce gain/nulle/perte
            la = F.binary_cross_entropy_with_logits(al, a)
            loss = lp + lv + aux_w * la
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        n = len(b)
        tot["loss"] += loss.item() * n
        tot["top1"] += (pl.argmax(1) == p).float().sum().item()
        tot["value"] += lv.item() * n
        tot["aux"] += ((al > 0).float() == a).float().mean(1).sum().item()
        tot["n"] += n
    return {k: tot[k] / tot["n"] for k in ("loss", "top1", "value", "aux")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/positions.jsonl"], help="un ou plusieurs fichiers ; la fin de CHAQUE fichier sert de validation")
    ap.add_argument("--out", default="runs/flair.pt")
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--aux_w", type=float, default=0.5, help="poids des têtes auxiliaires (0 = les désactiver, pour comparer)")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=3, help="arrêt si la validation ne progresse plus pendant N époques")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    t0 = time.time()
    tr_parts, va_parts, offset = [], [], 0
    for path in args.data:  # la fin de chaque fichier = d'autres parties : pas de fuite entre train et validation
        n_file = sum(1 for _ in open(path))
        n_val_file = int(n_file * args.val_frac)
        tr_parts.append(np.arange(offset, offset + n_file - n_val_file))
        va_parts.append(np.arange(offset + n_file - n_val_file, offset + n_file))
        offset += n_file
    data = load_dataset(args.data)
    n = len(data[1])
    tr_idx, va_idx = np.concatenate(tr_parts), np.concatenate(va_parts)
    print(f"{n} positions chargées en {time.time() - t0:.0f}s · entraînement {len(tr_idx)} · validation {len(va_idx)} · device {device}")

    model = FlairNet(args.blocks, args.channels).to(device)
    print(f"Réseau {args.blocks}x{args.channels} : {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M paramètres")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * math.ceil(len(tr_idx) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)

    class _Opt:  # le scheduler avance à chaque pas
        def zero_grad(self, **k): opt.zero_grad(**k)
        def step(self): opt.step(); sched.step()

    rng = np.random.default_rng(args.seed)
    history, best_score, best_state, patience = [], -1e9, None, 0
    for epoch in range(1, args.epochs + 1):
        t = time.time()
        tr = run_epoch(model, data, rng.permutation(tr_idx), device, _Opt(), args.batch, args.aux_w)
        va = run_epoch(model, data, va_idx, device, None, args.batch, args.aux_w)
        history.append({"epoch": epoch, "train": tr, "val": va})
        print(f"époque {epoch:2d} · train perte {tr['loss']:.3f} · val : coup de Stockfish trouvé {va['top1'] * 100:.1f} % · "
              f"value {va['value']:.3f} · têtes aux {va['aux'] * 100:.1f} % · {time.time() - t:.0f}s")
        score = va["top1"] - 0.25 * va["value"]  # on garde le meilleur compromis coup / évaluation
        if score > best_score:
            best_score, patience = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        else:
            patience += 1
            if patience >= args.patience:
                print(f"Arrêt précoce : plus de progrès depuis {args.patience} époques")
                break
    model.load_state_dict(best_state)
    print(f"Meilleure époque : {best_epoch}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save(model, args.out, {"history": history, "args": vars(args), "best_epoch": best_epoch})
    print(f"Sauvé : {args.out}")


if __name__ == "__main__":
    main()
