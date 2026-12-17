#!/usr/bin/env bash
# Étape E : 2e tour de boucle. Le réseau « moy » a joué contre lui-même cette nuit (sp2).
# 1. envoie les nouvelles parties sur Modal, 2. format compact,
# 3. entraîne v5sp en partant de moy : Stockfish + 1er tour (x2) + 2e tour (x4), 2 époques (~40 min, ~0,90 $),
# 4. récupère v5sp et fait la moyenne avec moy -> moy2.
# Tout le calcul est sur Modal : on peut mesurer Flair sur le Mac en même temps. Journal : runs/etape_e.log
cd ~/Dev/chess-bot
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
MODAL=~/Dev/kev/.venv/bin/modal
PY=~/Dev/kev/.venv/bin/python
P=flair/modal_pipeline.py
mkdir -p runs
exec > >(tee -a runs/etape_e.log) 2>&1
set -e
echo "==> $(date '+%H:%M:%S') Préparation des parties du 2e tour"
rm -rf runs/sp2_envoi && mkdir -p runs/sp2_envoi
"$PY" -m flair.selfplay_clean data/selfplay runs/sp2_envoi/sp2.jsonl "sp-20261216-2317*"
echo "==> $(date '+%H:%M:%S') Envoi sur Modal"
"$MODAL" volume rm -r flair-data /raw/sp2/ 2>/dev/null || true
"$MODAL" volume put --force flair-data runs/sp2_envoi/ /raw/sp2/
echo "==> $(date '+%H:%M:%S') Format compact"
"$MODAL" run --detach $P::pack --name sp2
echo "==> $(date '+%H:%M:%S') Grand réseau v5sp : moy + parties des deux tours"
caffeinate -i -s "$MODAL" run --detach $P::train --data c19,d,sp:2,sp2:4 --blocks 12 --channels 160 --epochs 2 --batch 2048 --lr 3e-4 \
  --init models/flair/flair-large-moy.pt --out models/flair/flair-large-v5sp.pt
if [ ! -f models/flair/flair-large-v5sp.pt ]; then
  "$MODAL" volume get --force flair-data /models/flair-large-v5sp.pt models/flair/flair-large-v5sp.pt
fi
echo "==> $(date '+%H:%M:%S') Moyenne moy + v5sp -> moy2"
"$PY" -m flair.average models/flair/flair-large-moy.pt models/flair/flair-large-v5sp.pt models/flair/flair-large-moy2.pt
echo "==> $(date '+%H:%M:%S') Terminé. Tu peux fermer cette fenêtre."
