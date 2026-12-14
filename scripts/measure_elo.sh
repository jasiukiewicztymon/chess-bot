#!/usr/bin/env bash
# Mesure l'Elo de Kev (entraîné aux échecs) et de Flair contre des adversaires de niveau connu.
# Kev est servi en local (MLX sur Mac Apple Silicon, CUDA sinon). Résultats dans results/elo/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KEV="${KEV:-$(dirname "$ROOT")/kev}"
KEV_RUN="${KEV_RUN:-$ROOT/models/kev-chess-0.8b}"
GAMES="${GAMES:-10}"
OUT="$ROOT/results/elo"
mkdir -p "$OUT"
command -v stockfish >/dev/null || brew install stockfish

(cd "$KEV" && uv run --extra serve python -m kev.serve --run "$KEV_RUN" --port 8009 > "$OUT/kev_serve.log" 2>&1) &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
until curl -s -o /dev/null http://127.0.0.1:8009/; do sleep 2; done

cd "$ROOT"
ARENA=(uv run --project "$KEV" --with chess python -m flair.arena --stockfish "$(command -v stockfish)" --movetime 0.1 --device cpu)
K=(--kev http://127.0.0.1:8009)
for opp in random skill:0 elo:1320; do
  tag=${opp//:/}
  "${ARENA[@]}" "${K[@]}" --kev_only --label kev --opponent "$opp" --games "$GAMES" --pgn "$OUT/kev_$tag.pgn" --json "$OUT/kev_$tag.json"
done
for opp in skill:0 elo:1320; do
  tag=${opp//:/}
  "${ARENA[@]}" --net models/flair/flair-small.pt --strong_net models/flair/flair-big.pt --sims 200 --label flair \
    --opponent "$opp" --games "$GAMES" --pgn "$OUT/flair_$tag.pgn" --json "$OUT/flair_$tag.json"
done
