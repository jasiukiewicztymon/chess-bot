#!/usr/bin/env bash
# Étape F : on garde les positions que Flair rencontre dans ses propres parties (les deux tours),
# mais c'est Stockfish 19 (40 000 nœuds) qui donne le bon coup et l'évaluation, au lieu de Flair lui-même.
# 1. positions uniques, 2. réannotation sur Modal (~15 min, ~0,50 $), 3. format compact,
# 4. entraînement de v6 en partant de moy, en arrière-plan (~45 min, ~0,90 $),
# 5. téléchargement vérifié, 6. moyenne moy + v6 -> moy3.
# Tout le calcul est sur Modal. Si une coupure arrive, relancer ce script : il reprend où il en était.
cd ~/Dev/chess-bot
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
MODAL=~/Dev/kev/.venv/bin/modal
PY=~/Dev/kev/.venv/bin/python
P=flair/modal_pipeline.py
mkdir -p runs
exec > >(tee -a runs/etape_f.log) 2>&1
if ! "$MODAL" volume ls flair-data /packed 2>/dev/null | grep -q spsf; then
  echo "==> $(date '+%H:%M:%S') Positions uniques des parties contre soi-même"
  "$PY" -m flair.dedupe_fens runs/spsf_fens.jsonl runs/sp_envoi/sp.jsonl runs/sp2_envoi/sp2.jsonl
  echo "==> $(date '+%H:%M:%S') Réannotation par Stockfish 19 sur Modal"
  "$MODAL" run $P::relabel --src runs/spsf_fens.jsonl --name spsf --nodes 40000 || {
    echo "Coupure pendant la réannotation : relance ce script, il reprend où il en était."; exit 1; }
  echo "==> $(date '+%H:%M:%S') Format compact"
  "$MODAL" run $P::pack --name spsf
fi
if ! "$MODAL" volume ls flair-data /models 2>/dev/null | grep -q "flair-large-v6.pt.done"; then
  echo "==> $(date '+%H:%M:%S') Lancement de l'entraînement de v6 (moy + positions de Flair annotées par Stockfish)"
  "$MODAL" run --detach $P::train_bg --data c19,d,spsf:3 --blocks 12 --channels 160 --epochs 2 --batch 2048 --lr 3e-4 \
    --init models/flair/flair-large-moy.pt --out models/flair/flair-large-v6.pt
  echo "==> $(date '+%H:%M:%S') En attente de la fin (environ 45 min ; suivi sur modal.com, onglet Apps)"
  for i in $(seq 1 60); do
    sleep 120
    if "$MODAL" volume ls flair-data /models 2>/dev/null | grep -q "flair-large-v6.pt.done"; then break; fi
    echo "    $(date '+%H:%M:%S') toujours en cours…"
  done
fi
echo "==> $(date '+%H:%M:%S') Téléchargement vérifié de v6"
sleep 30
for k in 1 2 3 4 5; do
  "$MODAL" volume get --force flair-data /models/flair-large-v6.pt models/flair/flair-large-v6.pt && \
    "$PY" -c "from flair.model import load; load('models/flair/flair-large-v6.pt')" 2>/dev/null && { echo "    fichier intact"; break; }
  echo "    copie abîmée, nouvel essai dans 30 s…"; sleep 30
done
echo "==> $(date '+%H:%M:%S') Moyenne moy + v6 -> moy3"
"$PY" -m flair.average models/flair/flair-large-moy.pt models/flair/flair-large-v6.pt models/flair/flair-large-moy3.pt
echo "==> $(date '+%H:%M:%S') Terminé. Duel : moy3 contre moy (voir message de Claude)."
