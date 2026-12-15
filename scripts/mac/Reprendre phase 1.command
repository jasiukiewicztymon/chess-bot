#!/usr/bin/env bash
# Reprise de la phase 1 : réseau moyen (le petit v2 est déjà fait), puis Elo v1 et v2 sur Modal.
# N'a plus besoin de télécharger quoi que ce soit pendant l'entraînement. Journal : runs/phase1.log
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
KEV="$(dirname "$(pwd)")/kev"
PY="$KEV/.venv/bin/python"
mkdir -p runs
exec > >(tee -a runs/phase1.log) 2>&1
set -e

echo "==> $(date '+%H:%M:%S') Installation de python-chess dans l'environnement (une seule fois)"
"$PY" -c "import chess" 2>/dev/null || uv pip install --python "$PY" chess

echo "==> $(date '+%H:%M:%S') Réseau moyen (10x128, ~3 M paramètres) sur 2 M positions"
caffeinate -i "$PY" -m flair.train --data data/packed/c --out models/flair/flair-medium-v2.pt \
  --blocks 10 --channels 128 --epochs 4 --batch 1024 --lr 1e-3 --device mps

echo "==> $(date '+%H:%M:%S') Elo de l'ancienne version (v1) sur Modal"
"$KEV/.venv/bin/modal" run flair/modal_arena.py \
  --net models/flair/flair-small.pt --strong-net models/flair/flair-big.pt --ladder 1320,1600,1900 --games 60 --sims 200 --label flair-v1

echo "==> $(date '+%H:%M:%S') Elo de la nouvelle version (v2) sur Modal"
"$KEV/.venv/bin/modal" run flair/modal_arena.py \
  --net models/flair/flair-small-v2.pt --strong-net models/flair/flair-medium-v2.pt --ladder 1320,1600,1900 --games 60 --sims 200 --label flair-v2

echo "==> $(date '+%H:%M:%S') Terminé. Tu peux fermer cette fenêtre."
