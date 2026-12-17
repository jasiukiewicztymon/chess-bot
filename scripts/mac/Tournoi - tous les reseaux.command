#!/usr/bin/env bash
# Tournoi « gauntlet » : v3b, v4sp-full, moy et moy3 contre Stockfish 2500 / 2800 / 3100, contre Leela Chess Zero
# (petit réseau 256x10, 800 nœuds par coup), et entre eux. 12 parties par appariement, 264 parties, ~4 h 30.
# Mac seul et branché. Reprend où il en était si on le relance. Journal : runs/tournoi.log
cd ~/Dev/chess-bot
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
PY=~/Dev/kev/.venv/bin/python
mkdir -p runs data/lc0
exec > >(tee -a runs/tournoi.log) 2>&1
command -v stockfish >/dev/null || brew install stockfish
command -v lc0 >/dev/null || brew install lc0
W=data/lc0/t1-256x10-distilled-swa-2432500.pb.gz
if [ ! -s "$W" ]; then
  echo "==> Téléchargement du petit réseau de Leela (37 Mo, copie du réseau officiel T1-256x10)"
  curl -fL -o "$W" "https://huggingface.co/Mai0313/Lc0-Chess-Model/resolve/main/t1-256x10-distilled-swa-2432500.pb.gz" || rm -f "$W"
fi
caffeinate -i -s "$PY" -m flair.gauntlet --nets v3b v4sp-full moy moy3 --sf 2500 2800 3100 --lc0 --games 12 --movetime 1.0 2>&1 \
  | grep --line-buffered -v -E "Failed to load|ops/s|passes/s|has not been tested|Tuple detected"
echo "Terminé. Tu peux fermer cette fenêtre."
