#!/usr/bin/env bash
# Estimation de l'Elo de Flair sur l'échelle CCRL Blitz : matchs à pendule égale (1 min + 1 s) contre
# Stockfish 1.6.3 / 1.8 / 2.0.1 / 3, dont les classements CCRL Blitz sont publiés.
# Compile ces anciennes versions depuis le dépôt officiel (une fois), puis 16 parties contre chacune : ~4 h.
# Mac seul et branché. Journal : runs/ccrl.log
cd ~/Dev/chess-bot
PY=~/Dev/kev/.venv/bin/python
mkdir -p runs data/engines
exec > >(tee -a runs/ccrl.log) 2>&1
for t in sf_1.6.3 sf_1.8 sf_2.0.1 sf_3; do
  if [ ! -x data/engines/stockfish-$t ]; then
    echo "==> Compilation de Stockfish ${t#sf_}"
    rm -rf /tmp/flair-$t && git clone -q --depth 1 --branch $t https://github.com/official-stockfish/Stockfish.git /tmp/flair-$t
    perl -pi -e 's/^\s*#\s*define USE_BSFQ\s*$/\n/' /tmp/flair-$t/src/types.h
    (cd /tmp/flair-$t/src && clang++ -O3 -std=c++11 -w -fno-exceptions -fno-rtti -DNDEBUG -DIS_64BIT -DNO_PREFETCH *.cpp -lpthread \
      -o ~/Dev/chess-bot/data/engines/stockfish-$t) && echo "    ok" || echo "    échec : cette version sera sautée"
  fi
done
caffeinate -i -s "$PY" -m flair.ccrl_match --games 16 --base 60 --inc 1 --label flair-ccrl-moy 2>&1 \
  | grep --line-buffered -v -E "Failed to load|ops/s|passes/s|has not been tested|Tuple detected|scikit-learn"
echo "Terminé. Tu peux fermer cette fenêtre."
