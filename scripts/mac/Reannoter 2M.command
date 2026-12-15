#!/usr/bin/env bash
# Réannote les 2 M positions de la phase 1 avec Stockfish 19 à 40 000 nœuds (au lieu de l'ancienne version
# à 25 000), chez Modal, puis les met au format compact dans le volume. Coût estimé ~1,5-2 $, ~30-40 min.
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
MODAL="$(dirname "$(pwd)")/kev/.venv/bin/modal"
mkdir -p runs
exec > >(tee -a runs/reannotation.log) 2>&1
set -e
echo "==> $(date '+%H:%M:%S') Réannotation avec Stockfish 19"
"$MODAL" run flair/modal_pipeline.py::relabel --src data/positions_c.jsonl --name c19 --nodes 40000
echo "==> $(date '+%H:%M:%S') Format compact"
"$MODAL" run flair/modal_pipeline.py::pack --name c19
echo "==> $(date '+%H:%M:%S') Terminé. Tu peux fermer cette fenêtre."
