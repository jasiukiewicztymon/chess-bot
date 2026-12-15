#!/usr/bin/env bash
# Étape A : livre d'ouvertures (Lichess Elite, 6 mois) + tables de finales Syzygy 3-4-5, testés sur Flair v2.
# Deux mesures sur Modal, mêmes adversaires (Stockfish 19 limité à 1600, 1900, 2200) :
#   flair-v2-ref      : v2 seule (référence)
#   flair-v2-livre-tb : v2 + livre + tables
# Coût estimé ~0,30 $, durée ~30-40 min (la 1re fois, +10 min pour télécharger les tables chez Modal).
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
MODAL="$(dirname "$(pwd)")/kev/.venv/bin/modal"
mkdir -p runs data/book
exec > >(tee -a runs/etape_a.log) 2>&1
set -e
echo "==> $(date '+%H:%M:%S') Construction du livre d'ouvertures"
[ -f data/book/elite.json.gz ] || "$MODAL" run flair/modal_book.py --out data/book/elite.json.gz
echo "==> $(date '+%H:%M:%S') Référence : v2 seule"
"$MODAL" run flair/modal_arena.py --net models/flair/flair-small-v2.pt --strong-net models/flair/flair-medium-v2.pt \
  --ladder 1600,1900,2200 --games 60 --sims 200 --label flair-v2-ref
echo "==> $(date '+%H:%M:%S') v2 + livre d'ouvertures + tables de finales"
"$MODAL" run flair/modal_arena.py --net models/flair/flair-small-v2.pt --strong-net models/flair/flair-medium-v2.pt \
  --ladder 1600,1900,2200 --games 60 --sims 200 --label flair-v2-livre-tb --book data/book/elite.json.gz --tablebase
echo "==> $(date '+%H:%M:%S') Terminé. Tu peux fermer cette fenêtre."
