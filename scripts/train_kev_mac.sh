#!/usr/bin/env bash
# Fine-tune Kev-0.8B sur les positions d'échecs de Flair, sur le GPU d'un Mac Apple Silicon (MPS).
#
#   bash scripts/train_kev_mac.sh            # N=4000 exemples par défaut
#   N=20000 bash scripts/train_kev_mac.sh    # plus d'exemples (plus long)
#
# Le journal complet est dans runs/kev_train.log. Le Mac ne se met pas en veille pendant l'entraînement (caffeinate).
set -euo pipefail

FLAIR="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(dirname "$FLAIR")"
KEV="$WORK/kev"
N=${N:-4000}
HELDOUT=${HELDOUT:-300}
OUT="$KEV/runs/kev-chess-0.8b"
mkdir -p "$FLAIR/runs"
LOG="$FLAIR/runs/kev_train.log"
exec > >(tee -a "$LOG") 2>&1

step() { echo; echo "==> $(date '+%H:%M:%S')  $*"; }

step "Mac : $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m) · RAM $(( $(sysctl -n hw.memsize) / 1073741824 )) Go"

# 1. uv (gestionnaire Python utilisé par Kev)
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  step "Installation de uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
echo "uv $(uv --version)"

# 2. Le dépôt Kev
if [ ! -d "$KEV/.git" ]; then
  step "Téléchargement du dépôt Kev"
  git clone https://github.com/jaredpalmer/kev.git "$KEV"
fi
step "Installation des dépendances de Kev (torch, transformers... quelques minutes la première fois)"
cd "$KEV" && uv sync

# 3. Données au format Kev
cd "$FLAIR"
for f in data/positions_*.jsonl.gz; do [ -f "${f%.gz}" ] || gunzip -c "$f" > "${f%.gz}"; done
if [ ! -f data/kev_train.jsonl ]; then
  step "Export des positions au format Kev"
  uv run --no-project --with chess python -m flair.kev_format --data data/positions*.jsonl --out data/kev_train.jsonl --heldout data/kev_heldout.jsonl
fi
head -n "$N" data/kev_train.jsonl > data/kev_train_small.jsonl
head -n "$HELDOUT" data/kev_heldout.jsonl > data/kev_heldout_small.jsonl
echo "$(wc -l < data/kev_train_small.jsonl) exemples d'entraînement · $(wc -l < data/kev_heldout_small.jsonl) de test"

cd "$KEV"
TRAIN_ARGS=(--data "$FLAIR/data/kev_train_small.jsonl"
  --base Qwen/Qwen3.5-0.8B-Base --base_revision dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68
  --init_from jaredpalmer/kev-0.8b
  --lr 1e-4 --batch 1 --accum 8 --checkpointing 1 --device mps)

# 4. Essai de 3 pas : vérifie que tout tourne et mesure la vitesse
step "Essai rapide (3 pas d'optimisation) — télécharge aussi le modèle de base la première fois"
T0=$(date +%s)
caffeinate -i uv run python -m kev.train "${TRAIN_ARGS[@]}" --max_steps 3 --out runs/kev-chess-smoke
T1=$(date +%s)
echo "Essai terminé en $((T1 - T0)) s"

# 5. Entraînement complet (1 époque)
STEPS=$(( N / 8 ))
step "Entraînement complet : $N exemples, $STEPS pas d'optimisation"
caffeinate -i uv run python -m kev.train "${TRAIN_ARGS[@]}" --epochs 1 --out "$OUT"

# 6. Avant / après sur des positions jamais vues
step "Évaluation de Kev-0.8B d'origine (avant)"
caffeinate -i uv run python -m kev.benchmark --run jaredpalmer/kev-0.8b --data "$FLAIR/data/kev_heldout_small.jsonl" --out runs/kev-chess-eval-before || true
step "Évaluation de Kev-0.8B entraîné aux échecs (après)"
caffeinate -i uv run python -m kev.benchmark --run "$OUT" --data "$FLAIR/data/kev_heldout_small.jsonl" --out runs/kev-chess-eval-after || true

step "Terminé. Modèle : $OUT"
echo "Pour jouer :  cd $KEV && uv run --extra serve python -m kev.serve --run $OUT --port 8009"
echo "puis       :  cd $FLAIR && python -m flair.arena --net runs/small.pt --kev http://127.0.0.1:8009 --opponent skill:0 --games 4 --sims 100"
