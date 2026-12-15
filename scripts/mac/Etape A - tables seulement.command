#!/usr/bin/env bash
# Reprise de l'étape A : télécharge les tables de finales sur le Mac, les envoie dans le volume Modal,
# puis mesure v2 + livre + tables (180 parties, ~0,10 $). Journal : runs/etape_a.log
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
KEV="$(dirname "$(pwd)")/kev"
MODAL="$KEV/.venv/bin/modal"
PY="$KEV/.venv/bin/python"
mkdir -p runs data/syzygy
exec > >(tee -a runs/etape_a.log) 2>&1
set -e
echo "==> $(date '+%H:%M:%S') Tables de finales : téléchargement sur le Mac"
"$PY" -m flair.fetch_syzygy data/syzygy
echo "==> $(date '+%H:%M:%S') Tables de finales : envoi dans le volume Modal"
"$MODAL" volume put --force flair-data data/syzygy /syzygy
echo "==> $(date '+%H:%M:%S') Mesure 3/3 : v2 + livre + tables"
"$MODAL" run flair/modal_arena.py --net models/flair/flair-small-v2.pt --strong-net models/flair/flair-medium-v2.pt \
  --ladder 1600,1900,2200 --games 60 --sims 200 --label flair-v2-livre-tb --book data/book/elite.json.gz --tablebase
echo "==> $(date '+%H:%M:%S') Terminé. Tu peux fermer cette fenêtre."
