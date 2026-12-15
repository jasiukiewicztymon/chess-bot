#!/usr/bin/env bash
# Étape B, tout chez Modal : 4 M nouvelles positions (Stockfish 19, 40 000 nœuds) + les 2 M existantes,
# entraînement de deux réseaux sur GPU (L4), puis Elo de la v3 (avec livre + tables) contre Stockfish 1900/2200/2500.
# Coût estimé ~6-7 $, durée ~2-3 h. Journal : runs/etape_b.log
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
MODAL="$(dirname "$(pwd)")/kev/.venv/bin/modal"
P=flair/modal_pipeline.py
mkdir -p runs
exec > >(tee -a runs/etape_b.log) 2>&1
set -e
echo "==> $(date '+%H:%M:%S') Envoi des 2 M positions existantes dans le volume Modal"
"$MODAL" volume create flair-data 2>/dev/null || true
"$MODAL" volume ls flair-data /packed/c >/dev/null 2>&1 || "$MODAL" volume put flair-data data/packed/c /packed/c
echo "==> $(date '+%H:%M:%S') 4 M positions avec Stockfish 19"
"$MODAL" run $P::gen --name d --positions 4000000 --nodes 40000
echo "==> $(date '+%H:%M:%S') Format compact"
"$MODAL" run $P::pack --name d
echo "==> $(date '+%H:%M:%S') Petit réseau v3 (4x48) sur 6 M positions"
"$MODAL" run $P::train --data c,d --blocks 4 --channels 48 --epochs 4 --lr 2e-3 --out models/flair/flair-small-v3.pt
echo "==> $(date '+%H:%M:%S') Grand réseau v3 (12x160) sur 6 M positions"
"$MODAL" run $P::train --data c,d --blocks 12 --channels 160 --epochs 4 --lr 1e-3 --out models/flair/flair-large-v3.pt
echo "==> $(date '+%H:%M:%S') Elo de la v3 (livre + tables)"
"$MODAL" run flair/modal_arena.py --net models/flair/flair-small-v3.pt --strong-net models/flair/flair-large-v3.pt \
  --ladder 1900,2200,2500 --games 60 --sims 200 --label flair-v3 --book data/book/elite.json.gz --tablebase
echo "==> $(date '+%H:%M:%S') Terminé. Tu peux fermer cette fenêtre."
