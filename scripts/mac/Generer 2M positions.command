#!/usr/bin/env bash
# Phase 1 : 2 millions de positions annotées par Stockfish (25 000 nœuds) sur 64 CPU loués chez Modal,
# puis conversion au format compact. Coût estimé ~2 $, durée ~30-40 min. Journal : runs/datagen_c.log
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
KEV="$(dirname "$(pwd)")/kev"
mkdir -p runs data/packed
exec > >(tee -a runs/datagen_c.log) 2>&1
set -e
echo "==> $(date '+%H:%M:%S') Génération sur Modal"
uv run --project "$KEV" modal run flair/modal_datagen.py --out data/positions_c.jsonl --positions 2000000 --nodes 25000
echo "==> $(date '+%H:%M:%S') Conversion au format compact"
uv run --project "$KEV" --with chess python -m flair.pack data/positions_c.jsonl data/packed/c
echo "==> $(date '+%H:%M:%S') Terminé. Tu peux fermer cette fenêtre."
