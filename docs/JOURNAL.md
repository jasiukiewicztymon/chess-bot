# Journal de bord

Ce qu'on a essayé, ce qu'on a mesuré, ce qu'on en a appris. Les chiffres viennent des
fichiers de `results/` ; rien n'est arrondi à notre avantage.

---

## 14 décembre 2026 — la question de départ

**Idée.** Kev est un « modèle décisionnel » construit sur Qwen : on lui donne un état
et des options, il renvoie une probabilité par option en un seul passage, sans générer
de texte. Si on lui donne une position d'échecs et les coups légaux comme options,
peut-il jouer très bien ?

**Ce qu'on savait déjà.**
- Les modèles de langage sont faibles aux échecs : sur ChessBench, le meilleur modèle
  évalué en juillet 2026 était autour de 1150 Elo.
- Kev lui-même est « au plancher » sur la tâche `chessbench` de son propre benchmark.
- Connaître les règles donne les coups *légaux*, pas les *bons*. Ce qui fait le niveau,
  ce sont les données d'entraînement et la recherche (le calcul de variantes).

**Le plan retenu.**
1. Apprendre de Stockfish (des millions de positions annotées gratuitement) plutôt que
   repartir de zéro comme AlphaZero.
2. Une recherche MCTS façon AlphaZero, guidée par une « intuition » (policy) et un juge
   (value).
3. Trois idées pour faire mieux à petite échelle :
   - **têtes auxiliaires** (« tactique ? », « roi en danger ? ») pendant l'entraînement,
     comme KataGo ;
   - **brouillon + vérificateur** : un petit réseau rapide partout, le gros modèle (Kev)
     seulement quand le petit hésite ;
   - **recherche adaptative** : s'arrêter dès que le choix ne peut plus changer.

---

## Étape 1 — données et petits réseaux (CPU, 2 cœurs, sans GPU)

**Données.** 84 000 positions jouées et annotées par Stockfish 16 (24 000 à 20 000 nœuds,
60 000 à 6 000 nœuds). Parties tirées parmi les 4 meilleurs coups de Stockfish après
une ouverture aléatoire, pour la variété.

**Premier essai raté : sur-apprentissage.** Avec 24 000 positions, le petit réseau
mémorisait dès la 3e époque : la perte d'entraînement s'effondrait (4,3 → 0,5) pendant
que la précision en validation reculait (24 % → 20 %). Corrections : 3,5× plus de
données, symétrie gauche-droite (quand il n'y a plus de roque), dropout sur la value,
arrêt précoce.

**Résultats (8 400 positions de validation, issues d'autres parties) :**

| Réseau | Paramètres | Coup de Stockfish trouvé, sans recherche |
|---|---|---|
| petit 4×48 | 0,27 M | 29,9 % |
| petit 4×48 sans têtes auxiliaires | 0,27 M | 30,5 % |
| gros 8×96 | 1,48 M | 30,3 % |

**Découverte 1 : à cette échelle, les données limitent, pas le modèle.** Un réseau 5×
plus gros ne fait pas mieux. **Découverte 2 : les têtes auxiliaires n'aident pas (encore).**
L'écart de 0,6 point est dans le bruit. Elles restent utiles pour autre chose : la tête
« tactique » sert de signal « position critique » à la cascade.

---

## Étape 2 — recherche adaptative et cascade

Banc d'essai sur 800 positions jamais vues, budget de 160 simulations
(`results/flair/bench.log`) :

| Mode | Coup de Stockfish | Simulations | Évaluations par le gros modèle |
|---|---|---|---|
| petit · sans recherche | 30,0 % | 0 | — |
| petit · MCTS fixe | 32,5 % | 158 | — |
| petit · MCTS adaptatif | 32,5 % | **135** | — |
| gros · MCTS adaptatif | 34,4 % | 131 | 95 285 |
| cascade, seuil 0,35 | 35,4 % | 132 | 61 597 (−35 %) |
| **cascade, seuil 0,2** | **34,2 %** | 134 | **28 018 (−71 %)** |
| cascade, seuil 0,1 | 32,6 % | 135 | 1 699 (−98 %) |

**Découverte 3 : la recherche adaptative économise 15 % du calcul sans rien perdre.**
**Découverte 4 : la cascade marche.** Avec le seuil 0,2, même précision que le gros
modèle seul en l'appelant 3,4× moins. Incertitude sur 800 positions : environ ±1,7 point.

**Parties** (`results/flair/`) :
- petit réseau sans recherche contre un joueur aléatoire : 4 victoires, 2 nulles ;
- cascade + MCTS (200 sims) contre Stockfish « Skill Level 0 » (0,05 s/coup) :
  2 victoires par mat, 2 nulles, 6 défaites.

---

## Étape 3 — entraîner Kev

**Sur le Mac (M4, 16 Go).** Ça tourne (`device=mps`, 3,3 Go de mémoire au pic), mais à
~165 s par pas de 8 exemples : 23 h pour 4 000 positions. Cause : les noyaux optimisés
du réseau de Qwen3.5 (`flash-linear-attention`, `causal_conv1d`) n'existent que pour les
GPU Nvidia ; sur Mac, PyTorch prend la version de référence, très lente.

**Sur un H100 loué (Modal).** Même script que le dépôt Kev (`skills/kev-finetune`).
10 000 positions + 2 000 exemples d'origine de Kev (pour qu'il n'oublie rien),
1 500 pas, 55 minutes, environ 0,19 s par exemple : **~90× plus rapide que le Mac**.

Piège rencontré : le client Modal figé par Kev (1.5.5) refuse le format d'image
`2026.10` des comptes Modal récents. Solution : `MODAL_IMAGE_BUILDER_VERSION=2025.06`.

**Résultats sur 500 positions jamais vues** (`results/kev-chess-0.8b/result.json`) :

| Question | Kev-0.8B d'origine | Kev-0.8B entraîné |
|---|---|---|
| Trouve le coup de Stockfish | 10,2 % | **18,4 %** |
| Dit qui est mieux (5 niveaux) | 23,6 % | **53,4 %** |
| Repère une position critique | 91,6 % | **94,6 %** |
| Précision globale | 41,8 % | **55,5 %** (+13,7, IC 95 % [+11,2 ; +15,9]) |
| Tâches d'origine de Kev (non-oubli) | 81,3 % | **81,3 %** |

**Découverte 5 : Kev apprend vraiment les échecs, et sans rien oublier.**
**Découverte 6 : son point fort est l'évaluation, pas le choix du coup.** Sur le coup,
avec 10 000 positions, il reste derrière le petit réseau spécialisé (18 % contre 30 %).
Le 94,6 % sur les positions critiques flatte : ~8 % des positions le sont, donc
« jamais critique » ferait déjà 92 % ; mais ses probabilités y sont devenues bien plus
fiables (Brier 0,30 → 0,10).

---

## Étape 4 — un bug trouvé par les tests

En écrivant les tests, le petit réseau seul (200 simulations) a raté le coup du berger,
un mat en 1 : son intuition donnait trop peu de poids au bon coup pour que la recherche
l'explore. Correction : la recherche teste maintenant explicitement les mats en 1 (en ne
regardant que les coups qui donnent échec, c'est rapide). Le banc d'essai et les parties
ci-dessus ont été mesurés **avant** cette correction.

---

## Étape 4 bis — un deuxième bug trouvé par les tests (15 décembre)

En écrivant le format compact, un test a comparé l'encodage des positions des deux côtés :
- **à l'entraînement**, les positions venaient de FEN, qui ne notent la case « en passant » que si une
  prise en passant est vraiment possible ;
- **en jeu**, le réseau voyait la case après *chaque* poussée de pion de deux cases.

Le réseau recevait donc en jeu un signal qu'il n'avait presque jamais vu à l'entraînement.
Corrigé : les deux côtés utilisent maintenant la même règle. Les mesures précédentes ont été faites avec le bug.

## Étape 5 — l'Elo

Matchs sur le Mac contre Stockfish 19, 10 parties chacun (détails dans [RESULTS.md](../RESULTS.md#elo)).

| Joueur | Contre Stockfish `UCI_Elo 1320` | Estimation |
|---|---|---|
| kev-chess-0.8b seul | 0 V · 2 N · 8 D | ~940 Elo (large incertitude) |
| Flair (petits réseaux + MCTS, sans Kev) | 5 V · 0 N · 5 D | ~1320 Elo (±250) |

**Découverte 7 : Flair, avec ses deux réseaux de 0,27 M et 1,5 M paramètres, est environ
400 Elo au-dessus de Kev (0,8 milliard de paramètres) joué seul.** C'est la combinaison
« petite intuition + recherche » qui fait le niveau, pas la taille du modèle.
Kev reste utile pour juger les positions, mais à ~1,8 s par appel sur Mac, il est trop lent
pour servir de vérificateur pendant la recherche : le match « Flair + Kev » n'a pas pu finir.

---

## 15 décembre — Phase 1 : 2 millions de positions

Génération sur Modal (64 CPU, Stockfish du paquet Debian — très probablement 15.1, pas la 19 — à 25 000 nœuds par position, soit une profondeur d'environ 10 à 12 coups) :
**2 000 000 positions en ~17 minutes, ~1,00 $** (estimation : 31 min et 1,80 $). Quelques conteneurs
ont été interrompus par Modal (« preemption ») et relancés automatiquement : aucune position perdue.
Format compact : 345 Mo, 172 octets par position, converti en 50 secondes.

**Petit réseau v2** (même taille que la v1 : 4×48, 0,27 M paramètres), 4 époques sur le GPU du Mac M4,
~5 000 positions/s, ~5 min 20 par époque :

| Époque | Coup de Stockfish (validation) | Value |
|---|---|---|
| 1 | 33,5 % | 0,550 |
| 2 | 35,4 % | 0,494 |
| 3 | 36,5 % | 0,446 |
| 4 | **36,9 %** | **0,432** |

**Découverte 8 : les données paient.** Le même petit réseau passe de ~30 % à 36,9 %, et sa value
s'améliore nettement (0,81 → 0,43). Il progressait encore à la 4e époque : il n'a pas fini d'apprendre.
Le jeu de validation n'est pas le même qu'en v1 (annotations plus profondes), donc seul l'Elo tranchera.

Le réseau moyen n'a pas démarré : le Mac a perdu internet au moment où `uv` re-téléchargeait python-chess.
Les lanceurs utilisent maintenant directement l'environnement déjà installé.

**Réseau moyen v2** (10×128, 3,15 M paramètres), ~880 positions/s sur le M4, ~35 min par époque :
35,2 % → 37,7 % → 40,2 % → **40,7 %** de coups de Stockfish, value 0,376.
**Découverte 9 : avec assez de données, la taille paie enfin.** Avec 84 000 positions, un réseau 5× plus gros
ne gagnait rien ; avec 2 M, un réseau 12× plus gros gagne 4 points sur le petit.

**L'Elo, mesuré proprement** (Modal, 180 parties par version, Stockfish 19 à 1320 / 1600 / 1900) :

| | Elo | IC 95 % |
|---|---|---|
| Flair v1 | 1431 | 1368 – 1493 |
| **Flair v2** | **1883** | **1817 – 1952** |

**Découverte 10 : +452 Elo pour environ 1 $ de calcul loué.** La v2 bat Stockfish limité à 1320 dans 59 parties sur 60
et fait jeu égal avec Stockfish limité à 1900. L'objectif de la phase 1 (1600–1900) est atteint par le haut.
Les mesures elles-mêmes ont coûté ~0,15 $ et 2 minutes, contre une soirée pour 10 parties sur le Mac.

---

## 15 décembre (soir) — Étape A : livre d'ouvertures et tables de finales

**Livre d'ouvertures** : 1,74 million de parties de la Lichess Elite Database (2400+ contre 2200+,
janvier à juin 2023), 20 premiers demi-coups, positions vues au moins 20 fois. 2,7 Mo. Construit en ~6 min
sur 6 conteneurs Modal. Flair y puise en moyenne ~4,5 coups par partie.

| Version (Stockfish 19 à 1600 / 1900 / 2200, 180 parties) | Elo | IC 95 % |
|---|---|---|
| v2 seule | 1931 | 1870 – 1993 |
| v2 + livre | 1969 | 1907 – 2031 |

**Découverte 11 : le livre ne change presque rien (+38 Elo, dans la marge d'erreur).** Les intervalles se
chevauchent largement. Le livre couvre ~4-5 coups par partie : trop peu pour peser, et Flair joue déjà
correctement les ouvertures courantes grâce à ses 2 M de positions. On le garde (il ne coûte rien et
fait gagner du temps de calcul), sans compter dessus.

La v2 seule mesure 1931 ici contre 1883 la veille (autres adversaires : 1600 / 1900 / 2200 au lieu de
1320 / 1600 / 1900). Les deux intervalles se recouvrent : c'est la même force, mesurée deux fois.

**Tables de finales : deux échecs de téléchargement.**
1. Depuis Modal, le téléchargement depuis Lichess ne progressait pas (bloqué ou très lent).
2. Depuis le Mac, Python refusait les certificats HTTPS (« CERTIFICATE_VERIFY_FAILED ») : le Python installé
   par uv ne trouvait pas les certificats du système. Correction : certificats `certifi`, et `curl` en secours.

**Réannotation** des 2 M positions de la phase 1 avec Stockfish 19 à 40 000 nœuds : 30 minutes, ~1,59 $,
stockées dans le volume Modal (`/packed/c19`).

**Tables de finales, enfin.** Lichess range maintenant les tables 3-4-5 dans deux dossiers
(`3-4-5-wdl/` et `3-4-5-dtz/`) : l'ancien chemin `3-4-5/` répond 404. Téléchargées depuis le Mac
(290 fichiers, 984 Mo, 73 s), envoyées dans le volume Modal.

| Version (Stockfish 19 à 1600 / 1900 / 2200, 180 parties chacune) | Elo | IC 95 % | Coups du livre / partie | Coups des tables / partie |
|---|---|---|---|---|
| v2 seule | 1931 | 1870 – 1993 | — | — |
| v2 + livre | 1969 | 1907 – 2031 | ~4,5 | — |
| v2 + livre + tables | 1934 | 1873 – 1996 | ~4,4 | ~2,6 |

**Découverte 12 : à ce niveau, ni le livre ni les tables ne changent la force de façon mesurable.**
Les trois mesures sont dans la marge d'erreur l'une de l'autre (±60 Elo). Les tables ne servent que
~2,6 coups par partie : Flair, déjà à ~1900, convertit lui-même la plupart de ses finales simples, et
les parties se décident avant. Les outils « exacts » ne remplacent pas ce qui manque vraiment : la qualité
du jugement en milieu de partie, c'est-à-dire les données et le réseau. On garde le livre et les tables
(gratuits, et ils évitent des erreurs rares), mais l'effort va à l'étape B.

---

## 15 décembre (nuit) — Étape B : Flair v3 à 2223 Elo

- 4 M nouvelles positions avec **Stockfish 19** à 40 000 nœuds : 56 min sur 64 CPU, 3,22 $.
- Conversion au format compact avec l'expert « menace » précalculé : ~15 min.
- `flair-small-v3` (4×48) : 38,7 % de coups de Stockfish (contre 36,9 % en v2), 9 min de GPU.
- `flair-large-v3` (12×160, 5,8 M paramètres) : 39,2 % → 41,9 % → **43,5 %** en 3 époques de ~24 min (~3 700 positions/s
  sur un L4 : c'est le calcul du grand réseau qui limite). La 4e époque a été interrompue par erreur ; l'époque 3
  était sauvegardée dans le volume.

**Erreur de suivi de ma part** : pendant l'entraînement, j'ai pris les lignes du grand réseau pour celles du petit
(qui avait déjà fini) et conclu à tort que la préparation des données limitait la vitesse. Le calcul en bfloat16
(`--amp`) a été ajouté depuis, pour les prochains entraînements.

| | Elo | IC 95 % |
|---|---|---|
| v1 | 1431 | 1368 – 1493 |
| v2 (+ livre + tables) | ~1930 | ±60 |
| **v3 (+ livre + tables)** | **2223** | **2162 – 2284** |

**Découverte 13 : la recette « plus de données, mieux annotées + un réseau plus gros » paie encore : +290 Elo.**
Pronostic avant la mesure : 2050–2150 ; le résultat le dépasse. La v3 tient tête à Stockfish limité à 2500
(10 victoires, 26 nulles, 24 défaites).

---

## 15 décembre (nuit) — Étape C : les experts, et le test des simulations

**Experts** (trois petits réseaux identiques, joués seuls) : référence 1954, + menace 1940, + phases 1923.
**Découverte 14 : aucun expert ne gagne.** La menace améliore à peine la précision (37,5 → 37,9 %) et la value
(0,425 → 0,406), sans effet en partie, pour une recherche ~50 % plus lente. Avec 6 M positions, le réseau a déjà
appris à voir les pièces en prise et les menaces, et la recherche les trouve en calculant.
Au passage : le petit réseau seul (0,27 M paramètres) joue à ~1950, autant que toute la v2.

Le calcul en bfloat16 + lots de 2048 a fait passer le petit réseau à ~62 000 positions/s : 3 min et 0,07 $ par entraînement.

**Simulations** (v3, mêmes adversaires) : 200 → 2223 ; 800 → **2478** ; 1 600 → **2571**.
**Découverte 15 : le calcul par coup est maintenant le plus gros levier.** +255 Elo en passant de 200 à 800
simulations, +93 de plus à 1 600. Les gains diminuent à chaque doublement (comme pour tous les moteurs), mais restent
grands. Une recherche bien plus rapide (Rust, réseau évalué par lots) permettrait ces budgets à cadence raisonnable.
Réserve : Flair utilise ici jusqu'à ~2,8 s par coup contre 0,1 s pour Stockfish limité.

## 15 décembre (nuit) — Où part le temps, et Flair comme moteur UCI

**Profil d'une recherche** (v3, cascade) : grand réseau 69 % du temps, petit réseau 21 %, la recherche Python ~10 %.
**Découverte 16 : réécrire la recherche en Rust ne gagnerait presque rien.** Le temps part dans les réseaux ;
c'est là qu'il faut accélérer (GPU, lots, Neural Engine), pas dans l'arbre.

**Vitesse sur le MacBook Air M4** (`python -m flair.speed`, 800 simulations) : processeur 1 cœur 539 sims/s ;
4 cœurs et lots de 32 : 818 ; petit réseau sur le processeur + grand réseau sur le GPU (MPS), lots de 64 : 1 119 ;
lots de 128 : **1 273**. Le float16 n'aide pas. 1 600 simulations (~2570 Elo mesurés) tiennent donc en ~1,3 s par coup.

D'où **`flair-uci`** : Flair v3 comme moteur UCI, utilisable dans n'importe quelle interface d'échecs, avec gestion
de la pendule, livre, tables Syzygy, réutilisation de l'arbre entre les coups et arrêt sur `stop`.
`python -m flair.uci_match` mesure sa force réelle sur la machine, à cadence réelle.
Piège rencontré : le mode « sans gradient » de PyTorch est propre à chaque thread ; la recherche lancée dans un thread
UCI doit le réactiver (`torch.inference_mode()`).

## 15 décembre (nuit) — Flair v3 face à Stockfish 2800 et 3100

180 parties de plus à 1 600 simulations, contre 2500 / 2800 / 3100 : 65 %, 23 %, 13 %. Cette série seule donne 2631 ;
avec la précédente (360 parties de 1900 à 3100), **2606 (2557 – 2655)**. La mesure tient donc vers le haut.
**Découverte 17 : face à plus fort, Flair perd rarement d'un coup — il annule beaucoup.** 38 nulles sur 120 parties
contre 2800 et 3100, pour seulement 3 victoires (toutes contre 2800). Le réseau défend bien ; il lui manque la profondeur
de calcul pour convertir.

## 15 décembre (soir) — Le Neural Engine

Les deux réseaux convertis en Core ML (float16), exécutés sur le Neural Engine du M4.
Précision : même coup préféré que PyTorch dans 98,4 % des positions, écart moyen de value 0,004.
Vitesse brute du grand réseau : **~8 800 positions/s** (lots de 64–128), contre ~200 en PyTorch sur le processeur.

Recherche complète, 800 simulations (mesures de la même séance) :

| Configuration | Simulations/s |
|---|---|
| petit processeur + grand GPU (PyTorch), lots de 128 | 907 |
| petit processeur + grand Neural Engine, lots de 128 | 1 081 |
| **petit + grand Neural Engine, lots de 128** | **1 940** |

**Découverte 18 : sur le Neural Engine, le grand réseau ne coûte presque plus rien.** Appeler le grand réseau 23 fois
moins souvent (seuil de confiance 0,2 → 0,1) n'accélère plus que de ~25 % : ça ne vaut plus la perte de qualité.
Le goulot d'étranglement devient le code Python (génération des coups, encodage, arbre) : c'est maintenant
qu'une recherche en Rust, ou un processeur et un Neural Engine qui travaillent en parallèle, deviennent rentables.
`flair-uci` utilise désormais le Neural Engine par défaut sur Mac.

## 15 décembre (soir) — v3b : plus d'époques, presque rien de plus

Le grand réseau repris pour 3 époques (lr 5e-4, 35 min, ~0,83 $) : coup de Stockfish 43,5 → 44,4 %, value 0,329 → 0,316.
En parties, à 200 simulations : **2249** (2187 – 2310) contre 2223 pour la v3. +26, dans le bruit.
**Découverte 19 : le grand réseau a fait le tour de ses 6 M positions.** Les prochains Elo viendront de données
nouvelles (plus de positions, ou des parties de Flair contre lui-même), ou de plus de calcul par coup —
pas de nouvelles époques sur les mêmes données. La v3b reste le grand réseau par défaut : un peu meilleure, jamais pire.

## 15 décembre (nuit) — Grand réseau partout, profil, premier match sur le Mac, et la recherche en Rust

**Grand réseau partout.** Sur le Neural Engine, se passer du petit réseau va *plus vite* que la cascade
(2 217 contre 2 107 simulations/s, lots de 256) : un seul appel au lieu de deux. Et chaque position est jugée par le
meilleur réseau. La cascade, utile quand le grand réseau coûtait cher, n'a plus de raison d'être sur Mac.

**Profil** (les deux réseaux sur le Neural Engine) : hors chargement des modèles, le réseau ne prend plus que ~0,4 s
sur ~3 s. Le reste, c'est python-chess : jouer les coups (`push`), générer les coups légaux, tester les échecs (mat en 1).
**Découverte 20 : une fois le réseau accéléré, c'est le code de la recherche qui freine.**

**Premier match sur le Mac** (`flair-uci`, Neural Engine, cascade, 1 s par coup ; Stockfish limité à 0,1 s/coup) :
4 V / 3 N / 3 D contre 2200, 3 V / 5 N / 2 D contre 2500 → **2392** (2225 – 2562). Seulement 20 parties : la marge
est large. Prudence aussi : Stockfish tourne ici sur le processeur du M4, plus rapide que les serveurs Modal, et
joue donc probablement un peu au-dessus de son `UCI_Elo`.

**La recherche en Rust** (`rust/flair_core`, PyO3 + shakmaty) : même algorithme que `flair/mcts.py`, mais coups,
encodage et arbre en Rust ; seul le réseau reste en Python. Encodage et indices de coups vérifiés identiques à
Python sur 300 positions aléatoires. Sur le serveur de développement (2 cœurs) :

| | Python | Rust |
|---|---|---|
| recherche seule (réseau factice) | 3 375 sims/s | **255 718 sims/s** (×75) |
| avec le petit réseau sur processeur | 2 316 sims/s | **9 415 sims/s** (×4) |

Sur le Mac, le plafond devient celui du Neural Engine (~8 800 positions/s pour le grand réseau).

## 16 décembre (nuit) — Flair en Rust sur le MacBook Air : ~2850 à 1 s par coup

Vitesse (800 simulations, Neural Engine) : recherche Python, grand réseau partout, lots de 256 : 2 408 sims/s ;
**recherche Rust : 7 003 / 6 772 / 7 657 sims/s** (lots de 64 / 128 / 256), proche du plafond du Neural Engine (~8 800).

Match (`flair-uci`, Rust + Neural Engine, grand réseau v3b partout, lots de 128, 1 s par coup ;
Stockfish 19 limité, 0,1 s par coup, sur le même Mac) :

| contre 2200 | contre 2500 | contre 2800 | **Elo (IC 95 %)** |
|---|---|---|---|
| 10 V · 0 N · 0 D | 10 V · 0 N · 0 D | 1 V · 7 N · 2 D (45 %) | **2859** (2690 – 3052) |

Même réglage avec la recherche Python et la cascade : **2392** (2225 – 2562). **+~470 Elo** à temps égal,
uniquement par la vitesse (×3,5 simulations) et le grand réseau partout.

Vérification (`flair.check_games`) : **0 coup illégal** sur 30 parties ; 21 victoires de Flair par mat, 2 défaites par mat,
7 nulles ; 62 coups en moyenne ; ouvertures et parties normales à la relecture.

**Découverte 21 : à temps égal, la vitesse de la recherche valait plus que tout le reste.** Mêmes réseaux, mêmes données :
~470 Elo gagnés en ne changeant que la façon de calculer.

Réserves : 30 parties seulement (marge de ±180) ; Flair a 10 fois plus de temps par coup que Stockfish limité ;
l'échelle `UCI_Elo` n'est pas l'Elo humain ni celui des listes de moteurs. Prochaine mesure utile : plus de parties,
et contre Stockfish 3000+ ou à temps égal.

## 16 décembre (nuit) — Confirmation vers le haut, et premières parties contre soi-même

**Confirmation** (même réglage, 40 parties de plus) : contre Stockfish 2800, 5 V / 8 N / 7 D (45 %) ; contre 3100,
2 V / 15 N / 3 D (48 %). Cette série : 2919 (2800 – 3036). **Les 70 parties ensemble : 2901 (IC 95 % 2802 – 3002).**
0 coup illégal. Beaucoup de nulles par répétition contre 3100 (15 sur 20) : Flair tient, sans réussir à convertir.

**Parties contre soi-même** (`flair.selfplay`, 800 simulations par coup, Neural Engine + Rust) : ~34 000 positions/h,
191 parties (74 gains des Blancs, 56 nulles, 61 gains des Noirs), 16 259 positions avant que la batterie du Mac ne lâche
(la machine n'était pas branchée). Le format passe tel quel dans `flair.pack`. Trop peu pour entraîner : il en faut
plusieurs centaines de milliers.

## 16 décembre (soir) — Apprendre de ses propres parties : +56 Elo

**Parties contre soi-même** : ~320 000 positions (9 h de Mac, 800 simulations par coup, bruit de Dirichlet, livre).
Correction en cours de route : l'étiquette only_move était marquée dès que la recherche donnait ≥ 90 % de ses
visites à un coup (33 % des positions contre 7,6 % chez Stockfish) ; remise à 0 pour ces parties (`flair.selfplay_clean`),
et `flair.selfplay` utilise désormais la même règle que Stockfish (écart ≥ 150 cp).

**Entraînement** (Modal) : v3b + 6 M positions Stockfish + parties contre soi-même comptées 4 fois, lr 3e-4.

**Duels sur le Mac** (`flair.duel` : recherche Rust, Neural Engine, grand réseau partout, 800 simulations, 100 parties,
chaque ouverture jouée avec les deux couleurs) :

| A contre v3b | V · N · D | Écart (IC 95 %) |
|---|---|---|
| v4sp (1 époque, la 2e coupée par l'arrêt du Mac) | 33 · 25 · 42 | −31 (−92 à +27) |
| **v4sp-full (2 époques)** | **47 · 22 · 31** | **+56 (−4 à +119)** |

**Découverte 22 : un premier tour de boucle « à la AlphaZero » fait progresser Flair d'environ +50 Elo**, à condition
d'aller au bout de l'entraînement (une seule époque : pas de gain). La v4sp-full devient le grand réseau par défaut.

**Analyse des parties contre Stockfish** (`flair.analyse_games`, Stockfish 16 à 0,1 s, 70 parties, 4 740 coups de Flair) :
perte moyenne 9 cp en ouverture, 33 cp en milieu de jeu, 34 cp en finale ; gaffes (≥ 300 cp) : 0 / 16 / 40, soit
~1,3–1,5 % des coups en milieu et en finale. 8 des 12 défaites basculent en finale (les parties sont longues).
Pas de défaut unique et massif comparable aux « boucles » réparées à la main chez Qwen : les erreurs sont dispersées.
Le réseau juge « en faveur de Flair » des positions que Stockfish (0,1 s) estime égales (0,65 au lieu de 0,5),
que Flair ait le trait ou non : ce n'est donc pas un biais du camp au trait, et ce peut être Stockfish limité
qui sous-estime ces positions — pas de correction simple à faire sur les poids.

**Moyenne de poids** (`flair.average`) : v3b ⊕ v4sp-full → `flair-large-moy.pt`, à départager en duel.

**Moyenne de poids, résultat** : `flair-large-moy` (½ v3b + ½ v4sp-full) contre v4sp-full, même duel :
49 V · 18 N · 33 D, **+56 Elo (IC 95 % −5 à +121)**. **Découverte 23 : faire la moyenne des poids de l'ancien et du
nouveau réseau donne un réseau meilleur que les deux**, gratuitement (une seconde de calcul, aucune donnée).
Les deux réseaux partent du même point (v3b) : leur moyenne lisse les excès de l'entraînement sur les parties contre
soi-même tout en gardant leur apport. `flair-large-moy` devient le grand réseau par défaut.

## 17 décembre — Flair « moy » contre Stockfish : ~2990

Même mesure que la v3b (Mac seul, recherche Rust + Neural Engine, 1 s par coup ; Stockfish limité à 0,1 s) :

| | contre 2800 | contre 3100 | Elo (IC 95 %) |
|---|---|---|---|
| v3b (15–16 déc.) | 5 · 8 · 7 (45 %) | 2 · 15 · 3 (48 %) | 2919 (2800 – 3036) |
| **moy** (½ v3b + ½ v4sp-full) | **9 · 9 · 2 (67,5 %)** | **6 · 5 · 9 (42,5 %)** | **2992 (2874 – 3111)** |

0 coup illégal ; 15 victoires de Flair par mat, 11 défaites, 14 nulles. Contre 3100 Flair joue beaucoup plus pour gagner
(6 victoires contre 2) au prix de plus de défaites. **+73 Elo** sur la v3b contre Stockfish, cohérent avec les duels.
Attention (journal du 16) : un premier essai de cette mesure avait été faussé par des parties contre soi-même qui
tournaient en même temps sur le Mac : Flair n'avait alors que la moitié de sa puissance de calcul.

Incident : la copie de v5sp téléchargée depuis Modal juste après la fin de l'entraînement était corrompue
(bloc illisible) ; à retélécharger, et à vérifier systématiquement après chaque téléchargement.

## 17 décembre — 2e tour de boucle : pas de gain

Parties contre soi-même jouées par « moy » (303 610 positions, une nuit), entraînement v5sp en partant de moy
(Stockfish + 1er tour ×2 + 2e tour ×4, 2 époques ; lancé en arrière-plan sur Modal après une coupure réseau),
puis moy2 = ½ moy + ½ v5sp. Duel moy2 contre moy, 100 parties : 36 V · 19 N · 45 D, **−31 Elo (IC 95 % −95 à +30)**.
**Découverte 24 : le 2e tour n'a rien apporté.** Hypothèses : les parties d'un réseau déjà plus fort, à seulement
800 simulations, apprennent peu de neuf au réseau ; et l'entraînement sur ses propres coups renforce aussi ses
erreurs. « moy » reste le réseau par défaut (~2990 à 1 s par coup sur le Mac).

## 17 décembre — Les positions de Flair, annotées par Stockfish : +70 Elo

Les 623 257 positions des deux tours de parties contre soi-même, sans doublons : **567 572 positions**, celles que
Flair rencontre vraiment. Réannotées par Stockfish 19 à 40 000 nœuds sur Modal (9 min, ~0,45 $), puis
v6 = moy + 2 époques sur Stockfish d'origine + ces positions (×3), entraînée en arrière-plan (31 min), et
moy3 = ½ moy + ½ v6.

Duel moy3 contre moy (100 parties, 800 simulations) : 44 V · 32 N · 24 D, **+70 Elo (IC 95 % +15 à +130)** —
le premier gain dont la marge exclut zéro.

**Découverte 25 : les parties contre soi-même valent surtout pour leurs *positions*.** Apprendre ses propres coups
n'a marché qu'une fois (+56, puis −31 au 2e tour) ; apprendre les coups de Stockfish *dans les positions que Flair
joue réellement* donne +70 d'un coup. Ce sont les positions où le réseau doit être bon, et Stockfish y donne de
meilleures réponses que Flair. moy3 devient le grand réseau par défaut.

**moy3 contre Stockfish** (même mesure, 40 parties) : 9 · 7 · 4 contre 2800, 3 · 7 · 10 contre 3100 → **2929
(2811 – 3047)**, contre 2992 pour moy. 19 points sur 40 contre 22 : un écart de 3 points, dans le bruit de 40 parties
(chaque mesure ±120). Le duel (+70, marge +15 à +130) et ce match ne se contredisent pas statistiquement, mais
ne concordent pas non plus : départage en cours avec 40 parties de plus pour chacun, en blocs alternés.

**Départage contre Stockfish** (40 parties de plus chacun, blocs alternés ; total 80 parties par réseau, 2800 et 3100) :
moy **2950 (2867 – 3033)**, moy3 **2903 (2819 – 2986)**. Les marges se recouvrent, mais moy est devant contre Stockfish
alors que moy3 la bat en duel (+70). **Découverte 26 : un duel entre réseaux de la même famille peut surestimer un
progrès.** moy3 a appris sur les positions de ses propres parties ; ça l'aide contre un adversaire qui joue comme elle,
pas contre Stockfish. Désormais, un réseau n'est adopté qu'après un match contre des adversaires extérieurs.
moy redevient le réseau par défaut ; un tournoi (Stockfish à trois niveaux, Leela, et tous contre tous) doit trancher.

## 17 décembre (soir) — Le tournoi : tous les réseaux se valent

Tournoi « gauntlet » sur le Mac (`flair.gauntlet`, 216 parties, 1 s par coup ; Leela absente : réseau non téléchargé) :
v3b, v4sp-full, moy et moy3 contre Stockfish 2500 / 2800 / 3100 et entre eux, 12 parties par confrontation.

| Réseau | sf-2500 | sf-2800 | sf-3100 | v3b | v4sp-full | moy | moy3 | Elo commun |
|---|---|---|---|---|---|---|---|---|
| v3b | 11/12 | 8,5/12 | 6/12 | — | 9/12 | 4,5/12 | 8/12 | 3036 |
| moy3 | 10,5/12 | 8/12 | 6,5/12 | 4/12 | 6/12 | 7,5/12 | — | 2991 |
| moy | 11,5/12 | 5,5/12 | 4/12 | 7,5/12 | 9/12 | — | 4,5/12 | 2986 |
| v4sp-full | 12/12 | 8,5/12 | 6/12 | 3/12 | — | 3/12 | 6/12 | 2951 |

**Toutes les parties contre Stockfish réunies** (matchs des 15–17 décembre + tournoi, 1 s par coup) :
v3b **2941** (2860 – 3024, 106 parties), moy **2933** (2862 – 3005, 116), moy3 **2929** (2858 – 3001, 116).

**Découverte 27 : aucune version après la v3b n'est mesurablement meilleure contre Stockfish.** Les +56, +56 et +70 des
duels étaient des effets de famille et de bruit ; les écarts réels sont plus petits que ce que 100 parties
permettent de voir (± 75). Le classement change d'une mesure à l'autre. Le bond de Flair (~2400 → ~2940 sur le Mac)
vient de la vitesse de la recherche (Rust + Neural Engine), pas des réglages du réseau qui ont suivi.
Le réseau a atteint ce qu'il peut tirer de ses ~6 M positions : pour progresser, il faut changer d'échelle
(beaucoup plus de données variées, réseau plus gros), pas d'astuce.

## 17 décembre (nuit) — Une mesure comparable au CCRL : ~3060

Pour situer Flair sur une échelle reconnue, il a joué à pendule égale (60 s + 1 s, MacBook Air M4, réseau moy,
`flair.ccrl_match`) contre trois anciennes versions de Stockfish dont le classement CCRL Blitz est publié, compilées sur
le Mac (16 parties chacune, ouvertures appariées ; Stockfish 1.6.3 n'a pas compilé sur Apple Silicon) :

| Adversaire (CCRL Blitz) | V / N / D | Score | Elo de performance |
|---|---|---|---|
| Stockfish 1.8 (3058) | 6 / 4 / 6 | 50,0 % | ~3058 |
| Stockfish 2.0.1 (3089) | 5 / 3 / 8 | 40,6 % | ~3023 |
| Stockfish 3 (3127) | 6 / 3 / 7 | 46,9 % | ~3105 |

**Équivalent CCRL Blitz : 3062 (IC 95 % 2962 – 3160, 48 parties).**

**Découverte 28 : à pendule égale, Flair joue au niveau des Stockfish de 2010–2013, autour de 3060 CCRL Blitz.**
Ma prévision était ~2850 : je me suis trompé de 200 points vers le bas. Le score contre Stockfish 3 (le plus fort) est
meilleur que contre 2.0.1 : avec 16 parties par adversaire, c'est du bruit (± 170 par adversaire). Réserves : ce n'est
pas un classement officiel (machine, compilation et livre d'ouvertures différents de ceux du CCRL ; les anciens
Stockfish ont été compilés sans les instructions x86 pour lesquelles ils étaient optimisés, ce qui peut les affaiblir
un peu). La conclusion prudente : **Flair est un moteur de l'ordre de 3000 CCRL Blitz sur un ordinateur portable.**
