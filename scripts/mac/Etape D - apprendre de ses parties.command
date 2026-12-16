#!/usr/bin/env bash
# Étape D : le grand réseau apprend de ses propres parties (un tour de boucle à la AlphaZero).
# 1. envoie data/selfplay/*.jsonl dans le volume Modal, 2. format compact,
# 3. réentraîne le grand réseau v3b sur 6 M positions Stockfish + parties contre soi-même (x4), 2 époques,
# 4. Elo à 200 simulations, même réglage que la v3b (2249) : la comparaison est directe.
# Coût estimé ~1 $, durée ~45 min. Journal : runs/etape_d.log
cd ~/Dev/chess-bot
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
MODAL=~/Dev/kev/.venv/bin/modal
P=flair/modal_pipeline.py
mkdir -p runs
exec > >(tee -a runs/etape_d.log) 2>&1
set -e
echo "==> $(date '+%H:%M:%S') Envoi des parties contre soi-même ($(cat data/selfplay/*.jsonl | wc -l | tr -d ' ') positions)"
"$MODAL" volume put --force flair-data data/selfplay/ /raw/sp/
echo "==> $(date '+%H:%M:%S') Format compact"
"$MODAL" run $P::pack --name sp
echo "==> $(date '+%H:%M:%S') Grand réseau v4sp : v3b + ses propres parties"
"$MODAL" run $P::train --data c19,d,sp:4 --blocks 12 --channels 160 --epochs 2 --batch 2048 --lr 3e-4 \
  --init models/flair/flair-large-v3b.pt --out models/flair/flair-large-v4sp.pt
echo "==> $(date '+%H:%M:%S') Elo de la v4sp à 200 simulations (v3b : 2249)"
"$MODAL" run flair/modal_arena.py --net models/flair/flair-small-v3.pt --strong-net models/flair/flair-large-v4sp.pt \
  --ladder 1900,2200,2500 --games 60 --sims 200 --label flair-v4sp --book data/book/elite.json.gz --tablebase
echo "==> $(date '+%H:%M:%S') Terminé. Tu peux fermer cette fenêtre."
