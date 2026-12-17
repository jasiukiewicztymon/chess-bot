# Résultats

## Résumé (15 décembre 2026)

| Version | Réseaux | Données | Elo (IC 95 %) |
|---|---|---|---|
| kev-chess-0.8b seul | Qwen3.5-0.8B + LoRA | 10 000 positions | ~940 (430 – 1230), 10 parties |
| **Flair v1** | 0,27 M + 1,5 M | 84 000 positions | **1431** (1368 – 1493), 180 parties |
| **Flair v2** | 0,27 M + 3,15 M | 2 000 000 positions | **1883** (1817 – 1952) et **1931** (1870 – 1993), 2 × 180 parties |
| Flair v2 + livre d'ouvertures | idem | idem | 1969 (1907 – 2031), 180 parties |
| Flair v2 + livre + tables de finales | idem | idem | 1934 (1873 – 1996), 180 parties |
| **Flair v3** + livre + tables | 0,27 M + **5,82 M** | **6 000 000 positions, Stockfish 19** | **2223** (2162 – 2284) à 200 simulations/coup |
| Flair v3, 800 simulations/coup | idem | idem | **2478** (2412 – 2547) |
| **Flair v3, 1 600 simulations/coup** | idem | idem | **2606** (2557 – 2655), 360 parties de 1900 à 3100 |
| Flair (moy), Rust + Neural Engine, 1 s/coup, MacBook Air M4 | idem | + ~640 000 positions de ses parties | **2933** (2862 – 3005), 116 parties |
| **Flair (moy), pendule 60 s + 1 s, MacBook Air M4** | idem | idem | **≈ 3062 équivalent CCRL Blitz** (2962 – 3160), 48 parties contre Stockfish 1.8 / 2.0.1 / 3 |

Elo sur l'échelle `UCI_Elo` de Stockfish 19 (pas l'Elo chess.com), sauf la dernière ligne : échelle CCRL Blitz, mesure maison (voir le journal, découverte 28). Détails en section 6.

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

- **Flair : environ 1320 Elo**, avec un intervalle de confiance d'environ 1100 à 1540.
- **kev-chess-0.8b joué seul : environ 940 Elo**, avec un intervalle très large (de ~430 à ~1230).
  Il bat systématiquement un joueur aléatoire et ne gagne aucune partie contre Stockfish bridé.

Précautions :
- 10 parties par match, d'où des intervalles de ±250 Elo.
- L'échelle `UCI_Elo` de Stockfish est calibrée sur des parties entre moteurs à une autre cadence.
  Ce n'est pas l'Elo chess.com, et la conversion entre les deux n'est pas établie.
- Skill 0 et le joueur aléatoire ne sont pas calibrés en Elo : ils servent de repères.
- Ces parties ont été jouées avec le code d'avant la détection des mats en 1.

Le match « Flair + Kev en vérificateur » est trop lent sur Mac (Kev ~1,8 s par appel, appelé
dans ~30 % des positions) pour donner un résultat ce soir. Il sera ajouté s'il se termine.

<a id="elo-v2"></a>
## 6. Phase 1 : Flair v1 contre Flair v2 (Modal, 180 parties chacun)

Mêmes conditions pour les deux : Stockfish 19 limité par `UCI_Elo` à 1320, 1600 et 1900, 0,1 s par coup,
60 parties par niveau (couleurs alternées), MCTS adaptatif 200 simulations, cascade brouillon → vérificateur,
détection des mats en 1 et règle « en passant » corrigée. Un CPU Modal par partie.

| Version | contre 1320 | contre 1600 | contre 1900 | Elo (IC 95 %) | ms/coup |
|---|---|---|---|---|---|
| v1 : `flair-small` + `flair-big` | 30 V · 10 N · 20 D (58 %) | 11 · 10 · 39 (27 %) | 2 · 13 · 45 (14 %) | **1431** (1368 – 1493) | ~400 |
| v2 : `flair-small-v2` + `flair-medium-v2` | 59 · 0 · 1 (98 %) | 43 · 8 · 9 (78 %) | 25 · 11 · 24 (51 %) | **1883** (1817 – 1952) | ~370 |

**+452 Elo** entre v1 et v2. Les deux mesures ont coûté ~0,15 $ et ~2 minutes chacune.
Sur les 180 parties de la v2 : 161 finissent par un mat, 16 par une répétition, 3 par un pat ou un matériel insuffisant.

La v2 change deux choses à la fois : 24× plus de données (et mieux annotées) **et** un vérificateur 2× plus gros.
Indice que les données comptent le plus : le petit réseau seul passe de ~30 % à 36,9 % de coups de Stockfish
à taille identique, et le réseau moyen (40,7 %) n'aurait pas battu le petit sans ces données (voir v1).

Réseaux v2 (entraînés sur le GPU d'un MacBook Air M4) :

| Réseau | Paramètres | Vitesse | Durée | Coup de Stockfish (val.) | Value |
|---|---|---|---|---|---|
| `flair-small-v2` | 0,27 M | ~5 000 pos/s | 4 × 5 min | 36,9 % | 0,432 |
| `flair-medium-v2` | 3,15 M | ~880 pos/s | 4 × 35 min | 40,7 % | 0,376 |

Le réseau v1 mesuré ici (1431) est plus fort que lors de la mesure sur Mac (≈1320 sur 10 parties) : les
corrections (mats en 1, « en passant ») et l'échantillon 18× plus grand expliquent l'écart.

<a id="elo-v3"></a>
## 7. Flair v3 (15 décembre, soir)

Données : 2 M positions de la phase 1 réannotées + 4 M nouvelles, toutes par **Stockfish 19 à 40 000 nœuds**
(volume Modal ; génération 3,22 $, réannotation 1,59 $). Entraînement sur GPU L4 chez Modal.

| Réseau | Paramètres | Époques | Coup de Stockfish (val.) | Value | Durée / coût |
|---|---|---|---|---|---|
| `flair-small-v3` | 0,27 M | 4 | 38,7 % | 0,393 | 9 min, ~0,22 $ |
| `flair-large-v3` | 5,82 M | 3 (4e interrompue) | 43,5 % | 0,329 | ~73 min, ~1,75 $ |
| `flair-large-v3b` | 5,82 M | v3 + 3 (lr 5e-4) | 44,4 % | 0,316 | 35 min, ~0,83 $ |

Elo (Stockfish 19 limité, 0,1 s/coup, 60 parties par niveau, petit v3 + grand v3 en cascade, MCTS 200 sims,
livre d'ouvertures + tables de finales) :

| contre 1900 | contre 2200 | contre 2500 | **Elo (IC 95 %)** | ms/coup |
|---|---|---|---|---|
| 35 V · 10 N · 15 D (67 %) | 24 · 14 · 22 (52 %) | 10 · 26 · 24 (38 %) | **2223** (2162 – 2284) | ~425 |

**+290 Elo sur la v2** (~1930), pour ~5,50 $ de calcul loué.

**v3b** (grand réseau entraîné 3 époques de plus, mêmes données, même réglage à 200 simulations) :
33 · 14 · 13 (67 %) contre 1900, 29 · 15 · 16 (61 %) contre 2200, 14 · 16 · 30 (37 %) contre 2500 →
**2249** (2187 – 2310), soit +26 sur la v3 : dans la marge d'erreur. Plus d'entraînement sur les mêmes données
n'apporte presque plus rien. 130 parties sur 180 finissent par un mat, 41 par une répétition.

## 8. Plus de calcul par coup (15 décembre, nuit)

Même v3, mêmes adversaires (Stockfish 19 limité à 1900 / 2200 / 2500, 0,1 s/coup), seul le budget de recherche change.

| Simulations (budget) | Simulations réellement jouées* | Temps/coup | contre 1900 | contre 2200 | contre 2500 | **Elo (IC 95 %)** |
|---|---|---|---|---|---|---|
| 200 | ~160 | ~0,4 s | 67 % | 52 % | 38 % | **2223** (2162 – 2284) |
| 800 | ~525 | ~1,5 s | 86 % | 79 % | 62 % | **2478** (2412 – 2547) |
| 1 600 | ~1 025 | ~2,8 s | 91 % | 83 % | 73 % | **2571** (2500 – 2647) |

\* la recherche adaptative s'arrête avant le budget quand le choix ne peut plus changer.

Précautions : Flair utilise ici jusqu'à ~28× plus de temps par coup que Stockfish limité (0,1 s) ; c'est la force
à cadence de Flair, pas à temps égal. À 1 600 simulations, Flair marque 73 % contre l'adversaire le plus fort de
l'échelle : l'estimation au-delà de 2500 est moins sûre, il faudra des adversaires plus forts.

**Contre-vérification vers le haut** (même v3 à 1 600 simulations, 180 parties de plus, ~0,51 $) :

| Adversaire | V / N / D | Score |
|---|---|---|
| Stockfish 19 à 2500 | 32 / 14 / 14 | 65 % |
| Stockfish 19 à 2800 | 3 / 22 / 35 | 23 % |
| Stockfish 19 à 3100 | 0 / 16 / 44 | 13 % |

Cette série seule : **2631** (2567 – 2694). Les deux séries ensemble (360 parties, de 1900 à 3100) :
**2606 (IC 95 % 2557 – 2655)**, la meilleure estimation de Flair v3 à 1 600 simulations.
Les deux mesures contre 2500 (73 % puis 65 %) restent dans le bruit de 60 parties.
Flair ne gagne presque jamais contre 2800 et 3100, mais y arrache beaucoup de nulles (38 sur 120).

## 9. Étape C : les experts (15 décembre, nuit)

Trois petits réseaux 4×48 identiques (2 époques, lots de 2048, bfloat16, 6 M positions), joués **seuls**
(sans vérificateur, sans livre ni tables), 200 simulations, contre Stockfish 19 à 1600 / 1900 / 2200.

| Réseau | Coup de Stockfish (val.) | Value | Elo (IC 95 %) |
|---|---|---|---|
| référence | 37,5 % | 0,425 | **1954** (1893 – 2016) |
| + menace et captures | 37,9 % | 0,406 | 1940 (1879 – 2002) |
| + phases de jeu (4 sorties) | 37,7 % | 0,425 | 1923 (1862 – 1984) |

Aucun expert ne gagne d'Elo mesurable. La menace améliore très légèrement la précision et la value, sans effet en
partie, et ralentit chaque coup d'environ 50 %. Entraînement : ~3 min et ~0,07 $ par réseau.
