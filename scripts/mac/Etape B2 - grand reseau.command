#!/usr/bin/env bash
# Suite de l'étape B, version économe : grand réseau 12x160 (5,8 M paramètres) en 2 époques au lieu de 4,
# lots de 2048, calcul bfloat16 sur le GPU, puis Elo de la v3 (petit v3 + grand v3, livre + tables)
# contre Stockfish 19 à 1900 / 2200 / 2500. Coût estimé ~2-3 $. Journal : runs/etape_b.log
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
MODAL="$(dirname "$(pwd)")/kev/.venv/bin/modal"
mkdir -p runs
exec > >(tee -a runs/etape_b.log) 2>&1
set -e
[ -f models/flair/flair-small-v3.pt ] || { echo "Le petit réseau v3 n'est pas encore là : attends la fin de son entraînement."; exit 1; }
echo "==> $(date '+%H:%M:%S') Grand réseau v3 (12x160), 2 époques"
caffeinate -i "$MODAL" run flair/modal_pipeline.py::train --data c19,d --blocks 12 --channels 160 --epochs 2 --batch 2048 --lr 1.5e-3 \
  --out models/flair/flair-large-v3.pt
echo "==> $(date '+%H:%M:%S') Elo de la v3"
"$MODAL" run flair/modal_arena.py --net models/flair/flair-small-v3.pt --strong-net models/flair/flair-large-v3.pt \
  --ladder 1900,2200,2500 --games 60 --sims 200 --label flair-v3 --book data/book/elite.json.gz --tablebase
echo "==> $(date '+%H:%M:%S') Terminé. Tu peux fermer cette fenêtre."
