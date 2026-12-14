#!/usr/bin/env bash
# Démo complète sur ton Mac : données -> deux réseaux -> banc d'essai -> parties contre Stockfish.
# Compte ~1 h sur un Mac M1/M2/M3 (les données sont l'étape la plus longue).
set -euo pipefail
cd "$(dirname "$0")/.."

POSITIONS=${POSITIONS:-100000}
mkdir -p data runs
for f in data/positions_*.jsonl.gz; do [ -f "${f%.gz}" ] || gunzip -c "$f" > "${f%.gz}"; done

# 1. Positions annotées par Stockfish (tous les cœurs sauf un)
ls data/positions*.jsonl >/dev/null 2>&1 || python -m flair.datagen --out data/positions.jsonl --positions "$POSITIONS" --nodes 6000
DATA=$(ls data/positions*.jsonl)

# 2. Le brouillon (petit, rapide) et un réseau plus gros qui joue le rôle de Kev en attendant le vrai
python -m flair.train --data $DATA --out runs/small.pt --blocks 4 --channels 48 --epochs 10
python -m flair.train --data $DATA --out runs/big.pt   --blocks 8 --channels 96 --epochs 10

# 3. Banc d'essai : précision vs calcul (flair seul, MCTS fixe, adaptatif, cascade)
python -m flair.bench --data $(ls data/positions*.jsonl | tail -1) --net runs/small.pt --strong_net runs/big.pt --n 500 --sims 160 --json runs/bench.json

# 4. Parties : contre un joueur aléatoire, puis contre Stockfish bridé
python -m flair.arena --net runs/small.pt --games 10 --sims 0   --opponent random  --json runs/arena_random.json
python -m flair.arena --net runs/small.pt --strong_net runs/big.pt --games 20 --sims 200 --opponent skill:0 --pgn runs/games.pgn --json runs/arena_sf0.json

# 5. Export au format Kev pour le fine-tuning
python -m flair.kev_format --data $DATA --out data/kev_train.jsonl --heldout data/kev_heldout.jsonl
