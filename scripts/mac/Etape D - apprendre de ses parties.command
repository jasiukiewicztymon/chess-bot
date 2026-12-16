#!/usr/bin/env bash
# Étape D : le grand réseau apprend de ses propres parties (un tour de boucle à la AlphaZero).
# 1. envoie data/selfplay/*.jsonl dans le volume Modal, 2. format compact,
# 3. réentraîne le grand réseau v3b sur 6 M positions Stockfish + parties contre soi-même (x4), 2 époques,
# 4. duel sur ce Mac, v4sp contre v3b : recherche Rust, Neural Engine, grand réseau partout, 800 simulations,
#    100 parties (chaque ouverture jouée avec les deux couleurs).
# Coût Modal estimé ~0,80 $ (entraînement seulement), durée ~1 h 15. Journal : runs/etape_d.log
cd ~/Dev/chess-bot
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
MODAL=~/Dev/kev/.venv/bin/modal
P=flair/modal_pipeline.py
mkdir -p runs
exec > >(tee -a runs/etape_d.log) 2>&1
set -e
echo "==> $(date '+%H:%M:%S') Préparation des parties contre soi-même"
rm -rf runs/sp_envoi && mkdir -p runs/sp_envoi
~/Dev/kev/.venv/bin/python -m flair.selfplay_clean data/selfplay runs/sp_envoi/sp.jsonl
echo "==> $(date '+%H:%M:%S') Envoi sur Modal"
"$MODAL" volume rm -r flair-data /raw/sp/ 2>/dev/null || true
"$MODAL" volume put --force flair-data runs/sp_envoi/ /raw/sp/
echo "==> $(date '+%H:%M:%S') Format compact"
"$MODAL" run $P::pack --name sp
echo "==> $(date '+%H:%M:%S') Grand réseau v4sp : v3b + ses propres parties"
"$MODAL" run $P::train --data c19,d,sp:4 --blocks 12 --channels 160 --epochs 2 --batch 2048 --lr 3e-4 \
  --init models/flair/flair-large-v3b.pt --out models/flair/flair-large-v4sp.pt
echo "==> $(date '+%H:%M:%S') Duel sur ce Mac : v4sp contre v3b (100 parties, ~40 min)"
caffeinate -i -s ~/Dev/kev/.venv/bin/python -m flair.duel --a models/flair/flair-large-v4sp.pt --b models/flair/flair-large-v3b.pt \
  --games 100 --sims 800 --label duel-v4sp-v3b 2>&1 | grep --line-buffered -v -E "Failed to load|ops/s|passes/s|has not been tested|Tuple detected"
echo "==> $(date '+%H:%M:%S') Terminé. Tu peux fermer cette fenêtre."
