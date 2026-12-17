#!/usr/bin/env bash
# Étape E : 2e tour de boucle. Le réseau « moy » a joué contre lui-même cette nuit (sp2, déjà envoyé et packé).
# 1. lance l'entraînement de v5sp sur Modal EN ARRIÈRE-PLAN (il ne dépend plus de la connexion du Mac),
# 2. attend la fin en vérifiant le volume toutes les 2 minutes (une coupure réseau ne casse plus rien),
# 3. récupère v5sp et fait la moyenne avec moy -> moy2.
# ~45 min, ~0,90 $. Journal : runs/etape_e.log
cd ~/Dev/chess-bot
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
export PYTHONPATH="$(pwd)"
MODAL=~/Dev/kev/.venv/bin/modal
PY=~/Dev/kev/.venv/bin/python
P=flair/modal_pipeline.py
mkdir -p runs
exec > >(tee -a runs/etape_e.log) 2>&1
if ! "$MODAL" volume ls flair-data /packed 2>/dev/null | grep -q sp2; then
  echo "==> $(date '+%H:%M:%S') Envoi et format compact des parties du 2e tour"
  rm -rf runs/sp2_envoi && mkdir -p runs/sp2_envoi
  "$PY" -m flair.selfplay_clean data/selfplay runs/sp2_envoi/sp2.jsonl "sp-20261216-2317*"
  "$MODAL" volume put --force flair-data runs/sp2_envoi/ /raw/sp2/
  "$MODAL" run $P::pack --name sp2
fi
"$MODAL" volume rm flair-data /models/flair-large-v5sp.pt.done 2>/dev/null || true
echo "==> $(date '+%H:%M:%S') Lancement de l'entraînement de v5sp (moy + parties des deux tours)"
"$MODAL" run --detach $P::train_bg --data c19,d,sp:2,sp2:4 --blocks 12 --channels 160 --epochs 2 --batch 2048 --lr 3e-4 \
  --init models/flair/flair-large-moy.pt --out models/flair/flair-large-v5sp.pt
echo "==> $(date '+%H:%M:%S') En attente de la fin (environ 40 min ; suivi en direct sur modal.com, onglet Apps)"
for i in $(seq 1 60); do
  sleep 120
  if "$MODAL" volume ls flair-data /models 2>/dev/null | grep -q "flair-large-v5sp.pt.done"; then
    echo "==> $(date '+%H:%M:%S') Entraînement terminé"
    break
  fi
  echo "    $(date '+%H:%M:%S') toujours en cours…"
done
"$MODAL" volume get --force flair-data /models/flair-large-v5sp.pt models/flair/flair-large-v5sp.pt
echo "==> $(date '+%H:%M:%S') Moyenne moy + v5sp -> moy2"
"$PY" -m flair.average models/flair/flair-large-moy.pt models/flair/flair-large-v5sp.pt models/flair/flair-large-moy2.pt
echo "==> $(date '+%H:%M:%S') Terminé. Tu peux fermer cette fenêtre."
