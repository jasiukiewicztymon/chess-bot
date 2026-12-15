#!/usr/bin/env bash
# Étape C : les experts, testés à armes égales (même petit réseau 4x48, mêmes 6 M positions, mêmes réglages).
#   flair-small-v3-ref      : sans expert
#   flair-small-v3-menace   : + expert « menace et captures » (7 plans d'entrée de plus)
#   flair-small-v3-phases   : + expert « phase de jeu » (4 sorties selon le matériel)
# Puis l'Elo de chacun, joué seul (sans vérificateur ni livre), contre Stockfish 19 à 1600 / 1900 / 2200.
# À lancer APRÈS l'étape B. Les trois réseaux suivent exactement la même recette (2 époques, lots de 2048) :
# seule différence, l'expert. Coût estimé ~2 $. Journal : runs/etape_c.log
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
MODAL="$(dirname "$(pwd)")/kev/.venv/bin/modal"
P=flair/modal_pipeline.py
mkdir -p runs
exec > >(tee -a runs/etape_c.log) 2>&1
set -e
[ -f models/flair/flair-small-v3.pt ] || { echo "Il faut d'abord finir l'étape B (flair-small-v3.pt manquant)."; exit 1; }
echo "==> $(date '+%H:%M:%S') Ajout de l'expert « menace » aux 2 M positions réannotées (c19)"
"$MODAL" run $P::pack --name c19
echo "==> $(date '+%H:%M:%S') Petit réseau de référence, même recette que les experts (2 époques)"
"$MODAL" run $P::train --data c19,d --blocks 4 --channels 48 --epochs 2 --batch 2048 --lr 3e-3 --out models/flair/flair-small-v3-ref.pt
echo "==> $(date '+%H:%M:%S') Petit réseau + menace"
"$MODAL" run $P::train --data c19,d --blocks 4 --channels 48 --epochs 2 --batch 2048 --lr 3e-3 --threat --out models/flair/flair-small-v3-menace.pt
echo "==> $(date '+%H:%M:%S') Petit réseau + phases de jeu"
"$MODAL" run $P::train --data c19,d --blocks 4 --channels 48 --epochs 2 --batch 2048 --lr 3e-3 --buckets 4 --out models/flair/flair-small-v3-phases.pt
A=(--ladder 1600,1900,2200 --games 60 --sims 200)
for v in -ref -menace -phases; do
  echo "==> $(date '+%H:%M:%S') Elo de flair-small-v3$v (seul)"
  "$MODAL" run flair/modal_arena.py --net models/flair/flair-small-v3$v.pt "${A[@]}" --label "flair-small-v3$v"
done
echo "==> $(date '+%H:%M:%S') Terminé. Tu peux fermer cette fenêtre."
