#!/bin/bash
cd "$(dirname "$0")/../.."
PY=~/Dev/kev/.venv/bin/python
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
mkdir -p runs
command -v stockfish >/dev/null || brew install stockfish
{
echo "== Vitesse : Neural Engine, et grand réseau partout =="
"$PY" -m flair.speed
echo "== Profil : où part le temps maintenant =="
"$PY" -m flair.speed --profile
echo "== Match : Flair (Neural Engine, 1 s par coup) contre Stockfish 2200 et 2500, environ 40 minutes =="
"$PY" -m flair.uci_match --elo 2200 2500 --games 10 --movetime 1.0 --label flair-uci-ane-1s
} 2>&1 | grep --line-buffered -v -E "Failed to load|ops/s|passes/s|SyntaxWarning|n_bits|scikit|has not been tested|Tuple detected" | tee runs/neural_engine.log
echo "Terminé. Tu peux fermer cette fenêtre."
