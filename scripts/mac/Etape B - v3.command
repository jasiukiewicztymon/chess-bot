#!/usr/bin/env bash
# Étape B, tout chez Modal : 4 M nouvelles positions (Stockfish 19, 40 000 nœuds) + les 2 M de la phase 1 réannotées,
# entraînement de deux réseaux sur GPU (L4), puis Elo de la v3 (avec le livre) contre Stockfish 1900/2200/2500.
# Coût estimé ~5 $ (la réannotation est déjà faite), durée ~2 h. Journal : runs/etape_b.log
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
MODAL="$(dirname "$(pwd)")/kev/.venv/bin/modal"
P=flair/modal_pipeline.py
mkdir -p runs
exec > >(tee -a runs/etape_b.log) 2>&1
set -e
echo "==> $(date '+%H:%M:%S') Les 2 M positions de la phase 1, réannotées avec Stockfish 19 (déjà fait ? alors rien à refaire)"
"$MODAL" run $P::relabel --src data/positions_c.jsonl --name c19 --nodes 40000
"$MODAL" run $P::pack --name c19
echo "==> $(date '+%H:%M:%S') 4 M positions avec Stockfish 19"
"$MODAL" run $P::gen --name d --positions 4000000 --nodes 40000
echo "==> $(date '+%H:%M:%S') Format compact"
"$MODAL" run $P::pack --name d
echo "==> $(date '+%H:%M:%S') Petit réseau v3 (4x48) sur 6 M positions"
"$MODAL" run $P::train --data c19,d --blocks 4 --channels 48 --epochs 4 --lr 2e-3 --out models/flair/flair-small-v3.pt
echo "==> $(date '+%H:%M:%S') Grand réseau v3 (12x160) sur 6 M positions"
"$MODAL" run $P::train --data c19,d --blocks 12 --channels 160 --epochs 4 --lr 1e-3 --out models/flair/flair-large-v3.pt
echo "==> $(date '+%H:%M:%S') Elo de la v3 (avec le livre d'ouvertures, comme la v2 la plus forte)"
"$MODAL" run flair/modal_arena.py --net models/flair/flair-small-v3.pt --strong-net models/flair/flair-large-v3.pt \
  --ladder 1900,2200,2500 --games 60 --sims 200 --label flair-v3 --book data/book/elite.json.gz
echo "==> $(date '+%H:%M:%S') Terminé. Tu peux fermer cette fenêtre."
