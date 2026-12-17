#!/usr/bin/env bash
# Départage moy et moy3 contre Stockfish (1 s par coup, Mac seul et branché) : 40 parties de plus pour chacun,
# en alternant les blocs pour que les deux réseaux jouent dans les mêmes conditions. ~2 h 30. Journal : runs/comparer.log
cd ~/Dev/chess-bot
PY=~/Dev/kev/.venv/bin/python
mkdir -p runs
exec > >(tee -a runs/comparer.log) 2>&1
for tour in 1 2; do
  for elo in 2800 3100; do
    for net in moy3 moy; do
      echo "==> $(date '+%H:%M:%S') $net contre $elo (bloc $tour)"
      caffeinate -i -s "$PY" -m flair.uci_match --net models/flair/flair-large-$net.pt --elo $elo --games 10 --movetime 1.0 \
        --label cmp-$net-$elo-$tour 2>&1 | grep --line-buffered -E "Elo estimé|partie 10/10"
    done
  done
done
"$PY" - <<'PY'
import json, glob
from flair.elo import estimate
for net in ("moy3", "moy"):
    ms = []
    for f in sorted(glob.glob(f"results/elo/cmp-{net}-*.json")) + [f"results/elo/flair-uci-{net}-1s.json"]:
        for m in json.load(open(f))["matches"]:
            ms.append((m["opponent_elo"], m["wins"], m["draws"], m["losses"]))
    n = sum(w + d + l for _, w, d, l in ms)
    elo, lo, hi = estimate(ms)
    print(f"{net:<5} : {elo} (IC 95 % {lo} – {hi}) sur {n} parties")
PY
echo "Terminé."
