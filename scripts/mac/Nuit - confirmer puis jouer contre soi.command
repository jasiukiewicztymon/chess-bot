#!/bin/bash
cd "$(dirname "$0")/../.."
PY=~/Dev/kev/.venv/bin/python
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
mkdir -p runs data/selfplay
echo "== Recompilation de la recherche Rust (nouvelle option : bruit à la racine) =="
cd rust/flair_core && uvx maturin build --release && cd ../..
uv pip install --python "$PY" --force-reinstall rust/flair_core/target/wheels/flair_core-*.whl || exit 1
caffeinate -i -s bash -c "
echo '== 1. Confirmation : 1 s par coup contre Stockfish 2800 et 3100, 20 parties chacun (environ 1 h 15) =='
'$PY' -m flair.uci_match --elo 2800 3100 --games 20 --movetime 1.0 --label flair-uci-rust-1s-haut
'$PY' -m flair.check_games results/elo/flair-uci-rust-1s-haut.pgn
echo '== 2. Parties contre soi-même pendant 7 h (Ctrl+C pour arrêter, rien n est perdu) =='
'$PY' -m flair.selfplay --hours 7 --sims 800
" 2>&1 | grep --line-buffered -v -E "Failed to load|ops/s|passes/s|SyntaxWarning|n_bits|scikit|has not been tested|Tuple detected" | tee runs/nuit.log
echo "Terminé. Tu peux fermer cette fenêtre."
