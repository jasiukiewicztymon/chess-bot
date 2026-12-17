# chess-bot — Flair et kev-chess

Peut-on faire jouer aux échecs un **modèle décisionnel** comme [Kev](https://github.com/jaredpalmer/kev)
(un Qwen qui choisit parmi des options en un seul passage, sans générer de texte) ? Et peut-on
battre la recette d'AlphaZero en efficacité, à petite échelle, avec un Mac et quelques dollars de GPU ?

Ce dépôt contient le moteur **Flair**, le modèle **kev-chess-0.8b**, toutes les données,
les mesures et les tests. Le récit complet, avec les erreurs, est dans [docs/JOURNAL.md](docs/JOURNAL.md). La suite est dans [docs/PLAN.md](docs/PLAN.md).
Les chiffres sont dans [RESULTS.md](RESULTS.md).

## En bref

- **Flair ≈ 3060 équivalent CCRL Blitz** (IC 95 % 2962 – 3160, 48 parties), sur un MacBook Air M4, à pendule égale
  (60 s + 1 s) contre trois anciens Stockfish dont le classement CCRL Blitz est publié : 1.8 (3058) 50 %,
  2.0.1 (3089) 40,6 %, 3 (3127) 46,9 %. Mesure maison, pas un classement officiel CCRL (voir le journal, découverte 28).
- **L'entraîneur d'échecs** (`coach/`) : ton profil depuis chess.com, tes erreurs en exercices, tes parties revues coup
  par coup, des puzzles Lichess ciblés et la théorie guidée de 12 ouvertures (voir plus bas).
- **Apprendre de ses propres parties (un tour de boucle, ~320 000 positions) : +56 Elo en duel** (v4sp-full contre v3b),
  **puis encore +56 en faisant la moyenne des poids** de la v3b et de la v4sp-full (`flair-large-moy`, le réseau par défaut).
- **Positions des parties de Flair annotées par Stockfish : encore +70 Elo en duel** (`flair-large-moy3`).
- **Bilan, toutes les parties contre Stockfish réunies (1 s par coup, Mac) : v3b 2941, moy 2933, moy3 2929** (~110 parties
  chacun, ± 75) : les réseaux qui ont suivi la v3b ne sont pas mesurablement meilleurs ; les gains vus en duel étaient
  des effets de famille (voir le journal, découvertes 26–27).
- **Avec le réseau « moy » : ~2990 Elo à 1 s par coup sur MacBook Air** (IC 95 % 2874 – 3111, 40 parties : 67,5 % contre
  Stockfish 2800, 42,5 % contre 3100).
- **Sur un MacBook Air M4 (recherche Rust + Neural Engine, réseau v3b) : ~2900 Elo à 1 s par coup** (IC 95 % 2802 – 3002, 70 parties ;
  10/10 contre Stockfish 2200 et 2500, 45 % contre 2800 (30 parties), 48 % contre 3100 (20 parties) ; 0 coup illégal).
- **Flair v3 : 2223 Elo à 200 simulations par coup, 2606 Elo à 1 600** (IC 95 % 2557 – 2655, 360 parties), contre Stockfish 19 limité.
  Progression : v1 1431 → v2 ~1930 → v3 2223 → **v3 avec plus de calcul ~2600**, pour une quinzaine de dollars de calcul loué.
  Voir [RESULTS.md](RESULTS.md#elo-v3).
- **Les « experts » ajoutés à la main (menace, phases de jeu), le livre et les tables de finales n'apportent rien de mesurable** :
  avec 6 M positions, le réseau apprend déjà seul ce qu'ils lui donnent.

- **Flair v2 : 1883 Elo** (IC 95 % 1817 – 1952, 180 parties contre Stockfish 19 limité), **+452 Elo** sur la v1 (1431).
  Ce qui a changé : 2 millions de positions annotées (~1 $ de CPU loué) et un réseau de 3 M paramètres entraîné
  sur un MacBook Air. Voir [RESULTS.md](RESULTS.md#elo-v2).

- *Première mesure (10 parties, avant corrections) :* **Flair joue à environ 1320 Elo** : 5 victoires et 5 défaites
  contre Stockfish 19 limité à 1320. **kev-chess-0.8b joué seul : environ 940 Elo.** Le petit moteur
  spécialisé, environ 450× plus léger (1,75 M contre 800 M paramètres), a environ 400 Elo d'avance. Échelle de Stockfish, ±250 Elo sur 10 parties.
- **Kev apprend vraiment les échecs, sans rien oublier.** Après 10 000 positions (55 min de H100),
  il passe de 10 % à 18 % de coups de Stockfish trouvés, et de 24 % à 53 % pour juger qui est mieux.
  Il garde exactement son score sur ses tâches d'origine.
- **Mais un petit réseau spécialisé de 0,27 M paramètres fait mieux sur le choix du coup** (~30 %).
  Le meilleur rôle pour Kev est donc celui de juge de la position, pas celui de joueur.
- **Deux idées pour économiser du calcul fonctionnent.**
  - La recherche adaptative économise 15 % des simulations à précision égale.
  - La cascade (brouillon rapide, puis vérificateur seulement quand le brouillon hésite)
    atteint la précision du gros modèle en l'appelant 3,4× moins.
- **Une idée ne marche pas encore à cette échelle : les têtes auxiliaires façon KataGo.**
  Ce sont les données qui limitent, pas le modèle.

## Architecture

```
                 position
                    │
          ┌─────────▼─────────┐
          │  brouillon         │  petit réseau (0,27 M), ~1 ms
          │  policy · value ·  │  + tête « critique ? » + tête « roi en danger ? »
          │  critique · roi    │
          └─────────┬─────────┘
       calme et sûr │ critique ou hésitant (cascade)
          ┌─────────┴───────────────┐
          ▼                         ▼
    avis du brouillon        vérificateur : réseau 1,5 M ou kev-chess-0.8b
                             (Kev : coup + évaluation + critique en UN passage)
                                    │
                MCTS adaptatif : lots (virtual loss) · arbre réutilisé ·
                arrêt quand le choix est joué · budget ×2 si critique · mats en 1
```

| Fichier | Rôle |
|---|---|
| `flair/datagen.py` | Parties et annotations Stockfish (meilleur coup, gain/nulle/perte, « un seul coup ? ») |
| `flair/encode.py` | Position → 18 plans 8×8 du point de vue du camp qui joue ; coup → indice (4 168) |
| `flair/model.py` | Réseau résiduel avec SE et policy « attention » (départ × arrivée) |
| `flair/train.py` | Entraînement : coups légaux masqués, symétrie, arrêt précoce |
| `flair/evaluator.py` | Évaluateurs : réseau, Kev (HTTP), cascade |
| `flair/mcts.py` | MCTS PUCT adaptatif |
| `flair/kev_format.py` | Position ↔ requête Kev System One, export pour le fine-tuning |
| `flair/bench.py` | Banc d'essai précision / calcul |
| `flair/arena.py` | Parties contre Stockfish ou un joueur aléatoire, estimation d'Elo |

## Contenu

```
models/flair/            flair-small.pt (0,27 M) · flair-small-noaux.pt · flair-big.pt (1,5 M)
models/kev-chess-0.8b/   adaptateur LoRA + tête de décision pour Qwen3.5-0.8B-Base · MODEL_CARD.md
data/                    84 000 positions annotées par Stockfish 16 · split Kev (10 000 / 500 / 500)
results/flair/           entraînements, banc d'essai, parties (PGN)
results/kev-chess-0.8b/  avant / après, rapports, erreurs les plus confiantes
results/elo/             matchs de calibrage Elo
tests/                   15 tests (pytest)
```

## Utiliser

```bash
brew install stockfish                      # ou apt install stockfish
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python -m pytest -q                         # 27 tests, ~20 s

# jouer Flair contre Stockfish bridé
python -m flair.arena --net models/flair/flair-small.pt --strong_net models/flair/flair-big.pt \
  --opponent skill:0 --games 10 --sims 200

# banc d'essai
for f in data/positions_*.jsonl.gz; do gunzip -kf "$f"; done
python -m flair.bench --data data/positions_b.jsonl --net models/flair/flair-small.pt \
  --strong_net models/flair/flair-big.pt --n 800 --sims 160 --confidence 0.35 0.2 0.1
```

### Exécutable autonome (Windows, macOS, Linux) — sans Python

Page **Releases** du dépôt : une archive par système (`flair-windows-x64.zip`, `flair-macos-arm64.zip`,
`flair-linux-x64.zip`), construite et vérifiée par GitHub Actions (`.github/workflows/flair-release.yml`).
Chaque archive contient le moteur UCI `flair` (Rust : recherche + livre + tables Syzygy), le réseau `flair.onnx`
(grand réseau « moy ») et ONNX Runtime. Le moteur choisit seul l'accélérateur : n'importe quel GPU sous Windows
(DirectML), Neural Engine / GPU des Mac (Core ML), GPU NVIDIA sous Linux (CUDA), sinon le processeur.

La force dépend du nombre de positions évaluées par seconde : sur processeur seul, Flair calcule plusieurs fois
moins qu'avec un accélérateur. Pour garder exactement la même force sur une machine lente, utiliser l'option
`MaxNodes` (ex. 7000 ≈ 1 s sur un MacBook Air M4) : mêmes coups, simplement plus lents.

Construction locale : `cd rust/flair_core && cargo build --release --no-default-features --features standalone --bin flair`,
réseau : `python -m flair.export_onnx models/flair/flair-large-v3b.pt flair.onnx`.

### Comme moteur UCI (interface d'échecs, Mac)

`flair-uci` lance Flair v3 comme moteur UCI : petit réseau sur le processeur, grand réseau sur le GPU Apple
(MPS), livre d'ouvertures et tables de finales Syzygy (`data/syzygy`, téléchargées par `python -m flair.fetch_syzygy`).
Dans **En Croissant**, **Cute Chess** ou **Banksia** : « ajouter un moteur » → choisir le fichier `flair-uci`.

Options UCI : `SmallNet`, `StrongNet`, `SmallDevice`, `StrongDevice`, `Batch` (64), `Threads`, `Book`, `OwnBook`,
`SyzygyPath`, `MaxSims` (0 = selon la pendule), `MoveOverhead`. Gestion du temps : `movetime`, `wtime/btime/winc/binc`,
`movestogo`, `nodes`, `infinite`, `stop`.

Sur un MacBook Air M4, la recherche tourne à ~1 100–1 300 simulations/s : 1 600 simulations, le réglage mesuré
à ~2600 Elo sur Modal, prennent environ 1,3 s. Pour mesurer la force réelle sur la machine :

```bash
python -m flair.uci_match --elo 2200 2500 --games 10 --movetime 1.0
```

### Avec Kev

Clone [Kev](https://github.com/jaredpalmer/kev) à côté de ce dépôt (`../kev`), puis :

```bash
cd ../kev && uv sync --extra serve
uv run --extra serve python -m kev.serve --run ../chess-bot/models/kev-chess-0.8b --port 8009
# dans un autre terminal, depuis chess-bot :
python -m flair.arena --kev http://127.0.0.1:8009 --kev_only --opponent random --games 10      # Kev seul
python -m flair.arena --net models/flair/flair-small.pt --kev http://127.0.0.1:8009 --sims 64  # cascade
```

### Réentraîner

```bash
bash scripts/demo.sh             # données → réseaux → banc d'essai → parties (CPU ou Mac)
bash scripts/train_kev_modal.sh  # Kev-0.8B sur un H100 Modal (~1 h, quelques $)
bash scripts/train_kev_mac.sh    # Kev-0.8B sur Mac Apple Silicon : possible mais ~23 h pour 4 000 positions
bash scripts/measure_elo.sh      # matchs de calibrage
```

## Prochaines étapes

1. **Plus de données :** 1 à 2 millions de positions (une nuit sur un Mac). C'est le levier principal.
2. **Kev comme juge de la position** (value) plutôt que comme joueur : c'est sa meilleure compétence.
3. **kev-chess sur toutes les positions** (75 600 au lieu de 10 000) : environ 4 h de H100.
4. **Mesurer l'Elo par seconde de calcul** contre Leela Chess Zero sur la même machine.

## Crédits

[Kev](https://github.com/jaredpalmer/kev) (Jared Palmer, Apache-2.0) · Qwen3.5-0.8B-Base
(Alibaba Cloud, Apache-2.0) · [Stockfish](https://stockfishchess.org) pour les annotations ·
[python-chess](https://python-chess.readthedocs.io). Idées reprises d'AlphaZero, de Leela Chess Zero
(policy « attention ») et de KataGo (têtes auxiliaires).

Licence : Apache-2.0.

## Entraîneur d'échecs (`coach/`)

Un entraîneur personnel bâti sur Flair et Stockfish, dans le navigateur (`python -m coach.server`, http://localhost:8765) :
récupère tes parties chess.com (API publique), les analyse (Stockfish pour la vérité, Flair pour les signaux :
chances de gain / nulle / perte, positions critiques, coups difficiles à trouver), en tire ton profil (précision par
phase, erreurs qui reviennent), transforme tes erreurs en exercices, choisit des puzzles Lichess sur tes thèmes faibles
à ta difficulté (base libre de la Lichess), et compare tes ouvertures à ce que jouent les joueurs un peu plus forts
(explorateur Lichess). Plateau : chess.js (BSD-2), livré avec.
