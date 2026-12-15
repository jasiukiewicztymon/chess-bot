#!/bin/bash
cd "$(dirname "$0")/../.."
PY=~/Dev/kev/.venv/bin/python
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
mkdir -p runs
echo "== Rust (compilateur) =="
command -v cargo >/dev/null || brew install rust
command -v stockfish >/dev/null || brew install stockfish
echo "== Compilation de la recherche Rust (1 à 3 minutes la première fois) =="
cd rust/flair_core && uvx maturin build --release && cd ../..
uv pip install --python "$PY" --force-reinstall rust/flair_core/target/wheels/flair_core-*.whl || exit 1
{
echo "== Vitesse : Python contre Rust =="
"$PY" -m flair.speed
echo "== Match : Flair Rust + Neural Engine, 1 s par coup, contre Stockfish 2200 / 2500 / 2800 (environ 1 h) =="
"$PY" -m flair.uci_match --elo 2200 2500 2800 --games 10 --movetime 1.0 --label flair-uci-rust-1s
} 2>&1 | grep --line-buffered -v -E "Failed to load|ops/s|passes/s|SyntaxWarning|n_bits|scikit|has not been tested|Tuple detected" | tee runs/rust.log
echo "Terminé. Tu peux fermer cette fenêtre."
