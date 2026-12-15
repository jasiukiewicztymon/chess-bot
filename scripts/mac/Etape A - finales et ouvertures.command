#!/usr/bin/env bash
# Étape A : livre d'ouvertures (Lichess Elite) + tables de finales Syzygy 3-4-5, testés sur Flair v2.
# Les tables sont téléchargées par le Mac (~940 Mo) puis envoyées une fois dans le volume Modal.
# Trois mesures, mêmes adversaires (Stockfish 19 limité à 1600, 1900, 2200), 180 parties chacune :
#   flair-v2-ref        v2 seule
#   flair-v2-livre      v2 + livre d'ouvertures
#   flair-v2-livre-tb   v2 + livre + tables de finales
# Coût estimé ~0,30-0,40 $. Journal : runs/etape_a.log
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
KEV="$(dirname "$(pwd)")/kev"
MODAL="$KEV/.venv/bin/modal"
PY="$KEV/.venv/bin/python"
A=(--net models/flair/flair-small-v2.pt --strong-net models/flair/flair-medium-v2.pt --ladder 1600,1900,2200 --games 60 --sims 200)
mkdir -p runs data/book data/syzygy
exec > >(tee -a runs/etape_a.log) 2>&1
set -e
echo "==> $(date '+%H:%M:%S') Livre d'ouvertures"
[ -f data/book/elite.json.gz ] || "$MODAL" run flair/modal_book.py --out data/book/elite.json.gz
echo "==> $(date '+%H:%M:%S') Tables de finales : téléchargement sur le Mac"
"$PY" -m flair.fetch_syzygy data/syzygy
echo "==> $(date '+%H:%M:%S') Tables de finales : envoi dans le volume Modal"
"$MODAL" volume create flair-data 2>/dev/null || true
"$MODAL" volume put --force flair-data data/syzygy /syzygy
echo "==> $(date '+%H:%M:%S') Mesure 1/3 : v2 seule"
"$MODAL" run flair/modal_arena.py "${A[@]}" --label flair-v2-ref
echo "==> $(date '+%H:%M:%S') Mesure 2/3 : v2 + livre"
"$MODAL" run flair/modal_arena.py "${A[@]}" --label flair-v2-livre --book data/book/elite.json.gz
echo "==> $(date '+%H:%M:%S') Mesure 3/3 : v2 + livre + tables"
"$MODAL" run flair/modal_arena.py "${A[@]}" --label flair-v2-livre-tb --book data/book/elite.json.gz --tablebase
echo "==> $(date '+%H:%M:%S') Terminé. Tu peux fermer cette fenêtre."
