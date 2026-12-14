#!/usr/bin/env bash
# Fine-tune Kev-0.8B aux échecs sur un H100 loué chez Modal, compare avant / après,
# puis rapatrie le modèle. Suppose le dépôt Kev cloné à côté de celui-ci (../kev).
#   NAME=chess-08b-v3 bash scripts/train_kev_modal.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KEV="${KEV:-$(dirname "$ROOT")/kev}"
NAME="${NAME:-chess-08b-v2}"
export PATH="$HOME/.local/bin:$PATH"
# le client Modal figé par Kev (1.5.5) ne connaît pas le format d'image 2026.10 des comptes récents
export MODAL_IMAGE_BUILDER_VERSION=2025.06

[ -d "$KEV/.git" ] || git clone https://github.com/jaredpalmer/kev.git "$KEV"
(cd "$KEV" && uv sync)

DATA="$ROOT/data/kev-modal"
for part in train calibration development; do
  [ -f "$DATA/$part.jsonl" ] || gunzip -c "$DATA/$part.jsonl.gz" > "$DATA/$part.jsonl"
done

cd "$KEV"
[ -f "$HOME/.modal.toml" ] || uv run modal setup
uv run modal run skills/kev-finetune/scripts/kev_modal.py::train --data "$DATA" --name "$NAME" --init-from jaredpalmer/kev-0.8b
uv run modal run skills/kev-finetune/scripts/kev_modal.py::pull --name "$NAME" --checkpoint
