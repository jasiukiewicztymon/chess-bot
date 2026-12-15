#!/bin/bash
cd "$(dirname "$0")/../.."
PY=~/Dev/kev/.venv/bin/python
mkdir -p runs
{
echo "== Installation de coremltools =="
uv pip install --python "$PY" coremltools || { "$PY" -m ensurepip && "$PY" -m pip install coremltools; }
echo "== Conversion des réseaux pour le Neural Engine =="
"$PY" -m flair.coreml export --net models/flair/flair-small-v3.pt
"$PY" -m flair.coreml export --net models/flair/flair-large-v3.pt
echo "== Core ML contre PyTorch : précision et vitesse brute du grand réseau =="
"$PY" -m flair.coreml check --net models/flair/flair-large-v3.pt --units CPU_AND_NE
echo "== Vitesse de la recherche =="
"$PY" -m flair.speed
} 2>&1 | grep --line-buffered -v -E "Failed to load|ops/s|passes/s|SyntaxWarning|n_bits|scikit|has not been tested" | tee runs/vitesse_ane.log
echo "Terminé. Tu peux fermer cette fenêtre."
