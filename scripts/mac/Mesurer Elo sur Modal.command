#!/usr/bin/env bash
# Mesure l'Elo de Flair sur Modal : 60 parties contre Stockfish 19 limité à 1320, 1600 et 1900 Elo,
# toutes en parallèle. Coût estimé ~0,10-0,30 $, durée ~10-15 min (la 1re fois, +5 min pour compiler Stockfish).
#   NET=models/flair/flair-small.pt STRONG=models/flair/flair-big.pt LABEL=flair-v1 : réseaux et nom du test
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
KEV="$(dirname "$(pwd)")/kev"
NET="${NET:-models/flair/flair-small.pt}"
STRONG="${STRONG:-models/flair/flair-big.pt}"
LABEL="${LABEL:-flair-v1}"
mkdir -p runs
exec > >(tee -a "runs/elo_$LABEL.log") 2>&1
set -e
echo "==> $(date '+%H:%M:%S') Elo de $LABEL ($NET + $STRONG)"
uv run --project "$KEV" --with chess --with numpy modal run flair/modal_arena.py \
  --net "$NET" --strong-net "$STRONG" --ladder 1320,1600,1900 --games 60 --sims 200 --label "$LABEL"
echo "==> $(date '+%H:%M:%S') Terminé. Tu peux fermer cette fenêtre."
