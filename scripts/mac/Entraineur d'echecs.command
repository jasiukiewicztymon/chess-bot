#!/usr/bin/env bash
# Entraîneur d'échecs Flair : ouvre http://localhost:8765 dans ton navigateur.
# 1er lancement : installe deux petits modules ; la 1re analyse télécharge aussi la base de puzzles Lichess (~300 Mo).
# Laisse cette fenêtre ouverte pendant que tu utilises l'entraîneur ; Ctrl+C pour l'arrêter.
cd ~/Dev/chess-bot
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
PY=~/Dev/kev/.venv/bin/python
"$PY" -c "import zstandard, certifi" 2>/dev/null || uv pip install --python "$PY" zstandard certifi
command -v stockfish >/dev/null || brew install stockfish
"$PY" -m coach.server --user titithechessplayer --games 60
