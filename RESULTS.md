# Résultats

Toutes les mesures du 14 décembre 2026. Les fichiers bruts sont dans `results/`.

## 1. Réseaux Flair

84 000 positions annotées par Stockfish 16, validation sur 8 400 positions issues d'autres parties.
Entraînement sur CPU (2 cœurs), arrêt précoce sur la validation.

| Réseau | Paramètres | Meilleure époque | Coup de Stockfish (sans recherche) |
|---|---|---|---|
| `flair-small` 4×48 | 0,27 M | 4 | 29,9 % |
| `flair-small-noaux` 4×48, sans têtes auxiliaires | 0,27 M | 7 | 30,5 % |
| `flair-big` 8×96 | 1,48 M | 7 | 30,3 % |

Au hasard, on serait à ~3 %. La mesure est sévère : seul le coup exact de Stockfish compte,
alors que souvent deux ou trois coups se valent.

## 2. Précision et calcul

800 positions jamais vues (dont 56 critiques), budget de 160 simulations. Le mode adaptatif
double son budget dans les positions jugées critiques. Incertitude : environ ±1,7 point.

| Mode | Coup de Stockfish | Positions critiques | Simulations | Évaluations du gros modèle |
|---|---|---|---|---|
| petit · sans recherche | 30,0 % | 67,9 % | 0 | — |
| petit · MCTS fixe | 32,5 % | 71,4 % | 157,8 | — |
| petit · MCTS adaptatif | 32,5 % | 71,4 % | 134,9 | — |
| gros · sans recherche | 29,2 % | 64,3 % | 0 | — |
| gros · MCTS adaptatif | 34,4 % | 73,2 % | 131,0 | 95 285 |
| cascade, seuil 0,35 | 35,4 % | 78,6 % | 132,4 | 61 597 |
| cascade, seuil 0,2 | 34,2 % | 80,4 % | 133,5 | 28 018 |
| cascade, seuil 0,1 | 32,6 % | 71,4 % | 134,5 | 1 699 |

Ces mesures datent d'avant l'ajout de la détection des mats en 1 (voir le journal).

## 3. kev-chess-0.8b

Kev-0.8B affiné sur 10 000 positions (H100, 55 min). Test sur 500 positions jamais vues.

| | Kev-0.8B | kev-chess-0.8b |
|---|---|---|
| Coup de Stockfish | 10,2 % | 18,4 % |
| Évaluation (5 niveaux) | 23,6 % | 53,4 % |
| Position critique | 91,6 % | 94,6 % |
| Précision globale | 41,8 % | 55,5 % |
| Brier | 0,646 | 0,528 |
| ECE (calibration) | 0,100 | 0,039 |
| Tâches d'origine de Kev | 81,3 % | 81,3 % |

Gain +13,7 points, IC 95 % [+11,2 ; +15,9]. Les 60 erreurs les plus confiantes sont dans
`results/kev-chess-0.8b/errors.jsonl`.

## 4. Parties (cloud, CPU)

| Joueur | Adversaire | Parties | V / N / D | Score |
|---|---|---|---|---|
| petit réseau, sans recherche | aléatoire | 6 | 4 / 2 / 0 | 83 % |
| cascade + MCTS (200 sims, ~0,3 s/coup) | Stockfish 16 Skill 0, 0,05 s/coup | 10 | 2 / 2 / 6 | 30 % |

<a id="elo"></a>
## 5. Elo

Matchs joués sur un MacBook Air M4 (16 Go), contre **Stockfish 19**, 0,1 s par coup pour Stockfish.
Kev est servi en local (~1,8 s par coup, un seul appel, aucune recherche). Flair joue avec
`flair-small` + `flair-big` en cascade et 200 simulations adaptatives (~0,14 s par coup).
Fichiers : `results/elo/` (JSON + PGN, toutes les parties finissent par un mat, un pat ou une répétition).

| Joueur | Adversaire | V / N / D | Score | Écart Elo (IC 95 %) |
|---|---|---|---|---|
| kev-chess-0.8b seul | aléatoire | 10 / 0 / 0 | 100 % | — |
| kev-chess-0.8b seul | Stockfish Skill 0 | 0 / 2 / 8 | 10 % | −382 (−920 ; −216) |
| kev-chess-0.8b seul | Stockfish `UCI_Elo 1320` | 0 / 2 / 8 | 10 % | −382 (−920 ; −216) |
| Flair (sans Kev) | Stockfish Skill 0 | 6 / 1 / 3 | 65 % | +108 (−92 ; +446) |
| **Flair (sans Kev)** | **Stockfish `UCI_Elo 1320`** | **5 / 0 / 5** | **50 %** | **0 (−252 ; +252)** |

### Estimation

Le seul adversaire calibré est Stockfish limité à `UCI_Elo 1320`, son réglage le plus faible.

- **Flair : environ 1320 Elo**, avec un intervalle de confiance d'environ 1070 à 1570.
- **kev-chess-0.8b joué seul : environ 940 Elo**, avec un intervalle très large (de ~400 à ~1100).
  Il bat systématiquement un joueur aléatoire et ne gagne aucune partie contre Stockfish bridé.

Précautions :
- 10 parties par match, d'où des intervalles de ±250 Elo.
- L'échelle `UCI_Elo` de Stockfish est calibrée sur des parties entre moteurs à une autre cadence.
  Ce n'est pas l'Elo chess.com, et la conversion entre les deux n'est pas établie.
- Skill 0 et le joueur aléatoire ne sont pas calibrés en Elo : ils servent de repères.
- Ces parties ont été jouées avec le code d'avant la détection des mats en 1.

Le match « Flair + Kev en vérificateur » est trop lent sur Mac (Kev ~1,8 s par appel, appelé
dans ~30 % des positions) pour donner un résultat ce soir. Il sera ajouté s'il se termine.
