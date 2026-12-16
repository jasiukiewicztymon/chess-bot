"""Entraîne un réseau Flair sur des positions annotées par Stockfish.

  python -m flair.train --data data/packed/c data/positions_a.jsonl.gz --out runs/flair-m.pt --blocks 10 --channels 128

--data accepte des dossiers packés (flair.pack) et des fichiers .jsonl / .jsonl.gz (packés à la volée).
La fin de chaque source (10 %) sert de validation : ce sont d'autres parties, donc pas de fuite.
Sur Mac, --device auto choisit le GPU Apple (mps).
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import pack
from .encode import N_POLICY, mirror_files_index
from .model import FlairNet, pick_device, save


def load_sources(paths, val_frac):
    """paths : dossiers packés ; « dossier:k » répète k fois les positions d'entraînement de ce dossier
    (pour donner plus de poids à une petite source, comme les parties contre soi-même)."""
    datasets, tr, va, offset = [], [], [], 0
    for p in paths:
        t = time.time()
        repeat = 1
        if ":" in os.path.basename(p):
            p, k = p.rsplit(":", 1)
            repeat = int(k)
        d = pack.load(p)
        n = len(d["policy"])
        n_val = int(n * val_frac)
        tr.extend([np.arange(offset, offset + n - n_val)] * repeat)
        va.append(np.arange(offset + n - n_val, offset + n))
        offset += n
        datasets.append(d)
        print(f"  {p} : {n:,} positions{f' (x{repeat} en entraînement)' if repeat > 1 else ''} ({time.time() - t:.0f}s)", flush=True)
    return pack.concat(datasets), np.concatenate(tr), np.concatenate(va)


def prepare_batch(data, b, augment, rng):
    """Partie CPU d'un lot (numpy) : décodage, augmentation, coups légaux à plat."""
    x = pack.decode_planes(data["boards"][b], data["meta"][b], data["feat"][b] if data.get("use_feat") else None)
    p = data["policy"][b].astype(np.int64)
    legal = pack.legal_lists(data, b)
    if augment:  # miroir gauche-droite d'une position sur deux, quand il n'y a plus de roque
        flip = (data["meta"][b, 3] == 1) & (rng.random(len(b)) < 0.5)
        if flip.any():
            x[flip] = x[flip][:, :, :, ::-1]
            p[flip] = mirror_files_index(p[flip])
            legal = [mirror_files_index(l) if f else l for l, f in zip(legal, flip)]
    rows = np.repeat(np.arange(len(b)), [len(l) for l in legal])
    cols = np.concatenate(legal)
    return (np.ascontiguousarray(x), p, rows, cols, data["wdl"][b].astype(np.float32), data["aux"][b].astype(np.float32))


def to_device(batch, device):
    x, p, rows, cols, v, a = batch
    mask = torch.full((len(p), N_POLICY), float("-inf"), device=device)
    mask[torch.as_tensor(rows, device=device), torch.as_tensor(cols, device=device)] = 0.0
    t = lambda arr: torch.as_tensor(arr).to(device, non_blocking=True)
    return t(x), t(p), mask, t(v), t(a)


def make_batch(data, b, device, augment, rng):
    return to_device(prepare_batch(data, b, augment, rng), device)


class _Batches(torch.utils.data.Dataset):
    """Lots préparés par des processus séparés (DataLoader) : utile sur une machine Linux à GPU."""

    def __init__(self, data, idx, batch, augment, seed):
        self.data, self.idx, self.batch, self.augment, self.seed = data, idx, batch, augment, seed

    def __len__(self):
        return (len(self.idx) + self.batch - 1) // self.batch

    def __getitem__(self, k):
        rng = np.random.default_rng(self.seed * 1_000_003 + k)
        return prepare_batch(self.data, self.idx[k * self.batch:(k + 1) * self.batch], self.augment, rng)


def batches(data, idx, batch, augment, rng, workers):
    if workers <= 0:
        for s in range(0, len(idx), batch):
            yield prepare_batch(data, idx[s:s + batch], augment, rng)
        return
    ds = _Batches(data, idx, batch, augment, int(rng.integers(1 << 30)))
    loader = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=workers,
                                         prefetch_factor=4, persistent_workers=False)
    yield from loader


def run_epoch(model, data, idx, device, opt=None, sched=None, batch=1024, aux_w=0.5, rng=None, log_every=0, workers=0, amp=False):
    train = opt is not None
    model.train(train)
    tot = {"loss": 0.0, "top1": 0.0, "value": 0.0, "aux": 0.0, "n": 0}
    t0 = time.time()
    rng = rng if rng is not None else np.random.default_rng(0)
    for k, raw in enumerate(batches(data, idx, batch, train, rng, workers)):
        x, p, mask, v, a = to_device(raw, device)
        with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            pl, vl, al = model(x)
            pl, vl, al = pl.float(), vl.float(), al.float()
            pl = pl + mask
            lp = F.cross_entropy(pl, p)
            lv = -(v * F.log_softmax(vl, dim=1)).sum(1).mean()
            la = F.binary_cross_entropy_with_logits(al, a)
            loss = lp + lv + aux_w * la
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
        n = len(p)
        tot["loss"] += loss.item() * n
        tot["top1"] += (pl.argmax(1) == p).float().sum().item()
        tot["value"] += lv.item() * n
        tot["aux"] += ((al > 0).float() == a).float().mean(1).sum().item()
        tot["n"] += n
        if log_every and k % log_every == 0 and k:
            done = tot["n"]
            print(f"    {done:,}/{len(idx):,} · perte {tot['loss'] / tot['n']:.3f} · {done / (time.time() - t0):,.0f} pos/s", flush=True)
    return {k: tot[k] / tot["n"] for k in ("loss", "top1", "value", "aux")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", default="runs/flair.pt")
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--aux_w", type=float, default=0.5, help="poids des têtes auxiliaires (0 = les désactiver)")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--val_max", type=int, default=50_000, help="positions de validation au plus (pour aller vite)")
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0, help="processus de préparation des lots (Linux ; 0 sur Mac)")
    ap.add_argument("--init", default=None, help="repartir des poids d'un réseau existant de même taille")
    ap.add_argument("--threat", action="store_true", help="expert « menace et captures » (7 plans d'entrée de plus)")
    ap.add_argument("--buckets", type=int, default=1, help="expert « phase de jeu » : nombre de sorties selon le matériel")
    ap.add_argument("--amp", action="store_true", help="calcul en bfloat16 sur GPU Nvidia (plus rapide)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)
    amp = args.amp and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"Chargement des données (device {device})", flush=True)
    data, tr_idx, va_idx = load_sources(args.data, args.val_frac)
    if args.threat:
        if "feat" not in data:
            raise SystemExit("--threat demande des données packées avec l'expert (champ feat) : relancer flair.pack")
        data["use_feat"] = True
    if len(va_idx) > args.val_max:
        va_idx = np.sort(rng.choice(va_idx, args.val_max, replace=False))
    print(f"Entraînement {len(tr_idx):,} · validation {len(va_idx):,}", flush=True)

    model = FlairNet(args.blocks, args.channels, args.threat, args.buckets).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["state"])
        print(f"Départ depuis {args.init}", flush=True)
    print(f"Réseau {args.blocks}x{args.channels}{' + menace' if args.threat else ''}{f' + {args.buckets} phases' if args.buckets > 1 else ''} : {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M paramètres", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * math.ceil(len(tr_idx) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    log_every = max(1, (len(tr_idx) // args.batch) // 10)

    history, best_score, best_state, best_epoch, patience = [], -1e9, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        t = time.time()
        tr = run_epoch(model, data, rng.permutation(tr_idx), device, opt, sched, args.batch, args.aux_w, rng, log_every, args.workers, amp)
        va = run_epoch(model, data, va_idx, device, batch=args.batch, aux_w=args.aux_w, workers=args.workers, amp=amp)
        history.append({"epoch": epoch, "train": tr, "val": va, "seconds": time.time() - t})
        print(f"époque {epoch:2d} · train perte {tr['loss']:.3f} · val : coup de Stockfish {va['top1'] * 100:.1f} % · "
              f"value {va['value']:.3f} · têtes aux {va['aux'] * 100:.1f} % · {time.time() - t:.0f}s", flush=True)
        score = va["top1"] - 0.25 * va["value"]
        if score > best_score:
            best_score, best_epoch, patience = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            model_cpu = FlairNet(args.blocks, args.channels, args.threat, args.buckets)
            model_cpu.load_state_dict(best_state)
            save(model_cpu, args.out, {"history": history, "args": vars(args), "best_epoch": best_epoch})  # sauvé à chaque progrès
        else:
            patience += 1
            if patience >= args.patience:
                print(f"Arrêt précoce : plus de progrès depuis {args.patience} époques", flush=True)
                break
    print(f"Meilleure époque : {best_epoch} · sauvé : {args.out}", flush=True)


if __name__ == "__main__":
    main()
