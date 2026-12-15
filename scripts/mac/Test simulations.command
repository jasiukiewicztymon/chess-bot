#!/usr/bin/env bash
# Test décisif avant une réécriture en Rust : la v3 gagne-t-elle beaucoup d'Elo avec plus de calcul par coup ?
# Mêmes réglages que la mesure v3 (2223 Elo à 200 simulations), seul le nombre de simulations change.
#   flair-v3-s800   : 800 simulations par coup (4x)
#   flair-v3-s1600  : 1 600 simulations par coup (8x)
# Coût estimé ~1-1,5 $, ~30-40 min. Journal : runs/test_sims.log
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
MODAL="$(dirname "$(pwd)")/kev/.venv/bin/modal"
mkdir -p runs
exec > >(tee -a runs/test_sims.log) 2>&1
set -e
for s in 800 1600; do
  echo "==> $(date '+%H:%M:%S') v3 à $s simulations par coup"
  "$MODAL" run flair/modal_arena.py --net models/flair/flair-small-v3.pt --strong-net models/flair/flair-large-v3.pt \
    --ladder 1900,2200,2500 --games 60 --sims $s --label flair-v3-s$s --book data/book/elite.json.gz --tablebase
done
echo "==> $(date '+%H:%M:%S') Terminé. Tu peux fermer cette fenêtre."
