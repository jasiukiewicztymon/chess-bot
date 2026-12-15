#!/bin/bash
# Fait jouer le moteur UCI Flair sur ce Mac contre Stockfish bridé (1 s par coup pour Flair).
cd "$(dirname "$0")/../.."
command -v stockfish >/dev/null || /opt/homebrew/bin/brew install stockfish
~/Dev/kev/.venv/bin/python -m flair.uci_match --elo 2200 2500 --games 10 --movetime 1.0 --label flair-uci-mac 2>&1 | tee runs/uci_match.log
echo "Terminé. Tu peux fermer cette fenêtre."
