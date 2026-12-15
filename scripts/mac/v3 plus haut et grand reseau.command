#!/usr/bin/env bash
# 1. Où se situe vraiment la v3 à 1 600 simulations ? Échelle haute : Stockfish 19 limité à 2500 / 2800 / 3100.
# 2. Le grand réseau v3 progressait encore : on reprend son époque 3 pour 3 époques de plus (bfloat16, lots de 2048),
#    puis on le mesure à 200 simulations, comme la v3 (2223), pour voir le gain.
# Coût estimé ~1,5-2 $. Journal : runs/v3_suite.log
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
MODAL="$(dirname "$(pwd)")/kev/.venv/bin/modal"
mkdir -p runs
exec > >(tee -a runs/v3_suite.log) 2>&1
set -e
echo "==> $(date '+%H:%M:%S') v3 à 1 600 simulations contre 2500 / 2800 / 3100"
"$MODAL" run flair/modal_arena.py --net models/flair/flair-small-v3.pt --strong-net models/flair/flair-large-v3.pt \
  --ladder 2500,2800,3100 --games 60 --sims 1600 --label flair-v3-s1600-haut --book data/book/elite.json.gz --tablebase
echo "==> $(date '+%H:%M:%S') Grand réseau : 3 époques de plus à partir de l'époque 3"
caffeinate -i "$MODAL" run flair/modal_pipeline.py::train --data c19,d --blocks 12 --channels 160 --epochs 3 --batch 2048 --lr 5e-4 \
  --init models/flair/flair-large-v3.pt --out models/flair/flair-large-v3b.pt
echo "==> $(date '+%H:%M:%S') Elo de la v3b à 200 simulations (même réglage que la v3 : 2223)"
"$MODAL" run flair/modal_arena.py --net models/flair/flair-small-v3.pt --strong-net models/flair/flair-large-v3b.pt \
  --ladder 1900,2200,2500 --games 60 --sims 200 --label flair-v3b --book data/book/elite.json.gz --tablebase
echo "==> $(date '+%H:%M:%S') Terminé. Tu peux fermer cette fenêtre."
