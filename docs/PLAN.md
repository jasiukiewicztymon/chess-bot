# Plan : de ~1300 à 2000+ Elo, pour moins de 20 $

Point de départ (14 décembre 2026) : Flair ≈ 1320 Elo (échelle Stockfish, ±250), entraîné sur
75 600 positions, recherche en Python à ~1 000 simulations par seconde. Le facteur limitant mesuré,
ce sont les données. Kev est mis de côté pour la force de jeu (trop lent, plus faible).

Règle du plan : **une seule nouveauté à la fois, mesurée contre la version précédente**, avec les
mêmes données et le même budget de calcul. Une idée qui ne gagne rien de mesurable n'est pas gardée.

## Qui calcule quoi

| Travail | Où | Pourquoi | Coût |
|---|---|---|---|
| Annoter des positions avec Stockfish | **Modal, CPU** (64 cœurs en parallèle) | travail parfaitement parallèle ; ~0,05 $ par cœur-heure | ~3–6 $ |
| Entraîner les réseaux | **Mac (GPU M4)**, Modal GPU seulement si trop lent | les réseaux convolutifs tournent bien sur Mac | 0–6 $ |
| Matchs de calibrage (centaines de parties) | **Modal, CPU** en parallèle | 100 parties en même temps au lieu d'une à la fois | ~2–3 $ |
| Développement, tests, banc d'essai | Mac / cloud | | 0 $ |

Budget prévu : ~12 $ sur les 20 $ disponibles, le reste en réserve.

## Phase 0 — l'outillage (indispensable avant de grossir)

1. **Format de données compact.** Aujourd'hui, chaque position est stockée en 18 plans de
   flottants (2,3 Ko) : 5 millions de positions feraient 11 Go, trop pour 16 Go de RAM.
   Nouveau format : bitboards (~100 octets par position), lus depuis le disque (memmap).
2. **Génération sur Modal.** `datagen` lancé sur 64 conteneurs CPU, chacun avec son Stockfish.
3. **Arène sur Modal.** Matchs en parallèle contre une échelle de Stockfish calibrés
   (`UCI_Elo` 1320, 1600, 1900, 2200), au moins 60 parties par point, pour un Elo à ±80 au lieu de ±250.
4. **Recherche en lots sur le GPU du Mac**, pour évaluer 32 à 64 positions à la fois.

Critère de réussite : générer 2 M positions en moins de 2 h, et mesurer un Elo à ±80.

## Phase 1 — des données, beaucoup plus

- 2 M positions, annotées plus profondément (25 000 nœuds au lieu de 6 000).
- Réentraîner le petit réseau (0,27 M) et un réseau moyen (~5 M).
- **Attendu : ~1600–1900 Elo.** C'est le gain le plus sûr du plan.

## Phase 2 — les finales

- **Pendant le jeu :** tables Syzygy 3-4-5 pièces (~1 Go, gratuites). Résultat exact dès qu'il
  reste 5 pièces ou moins, et la recherche s'en sert pour viser les bonnes finales.
- **Pendant l'entraînement :** ~500 000 positions de finales annotées par la table (résultat parfait),
  et correction du résultat des parties d'entraînement dès qu'elles atteignent la table.
- Mesure : taux de conversion des positions gagnantes, plus l'Elo.

## Phase 3 — les ouvertures

- **Pendant le jeu :** un livre d'ouvertures construit à partir de parties de maîtres
  (les 8 à 12 premiers coups joués instantanément).
- **Pendant l'entraînement :** des positions issues de ces parties, pour apprendre les plans
  typiques après la sortie du livre.

## Phase 4 — l'idée de l'adversaire (test A/B)

- Entrée supplémentaire : cases menacées et « coup que l'adversaire jouerait s'il avait le trait ».
- Tête auxiliaire : « quelle est la menace ? », entraînée avec Stockfish en passant le trait.
- Deux réseaux identiques, avec et sans. On garde l'idée seulement si l'Elo progresse.

## Phase 5 — spécialisation par phase de jeu (test A/B)

- Un seul réseau, mais plusieurs sorties selon le matériel restant, comme le réseau NNUE de Stockfish.
- Trois réseaux séparés seulement si une phase reste nettement plus faible.

## Phase 6 — la vitesse

- MCTS réécrit en Rust ou C++ quand le reste sera stable (chaque doublement de vitesse ≈ +50 à 100 Elo).

## Jalons

| Après | Elo visé | Comment on le vérifie |
|---|---|---|
| Phase 1 ✅ | 1600–1900 → **1883 mesuré** | 180 parties contre Stockfish 1320 / 1600 / 1900 |
| Phases 2–3 ✅ | +50 à +150 → **pas d'effet mesurable** | 3 × 180 parties (réf. / livre / livre + tables) |
| Phase 4 | +0 à +100 | A/B à données égales |
| Phase 6 | 2000–2300 | échelle complète jusqu'à Stockfish 2200 |

Ces Elo visés sont des estimations, pas des promesses. Le journal (`docs/JOURNAL.md`) notera ce qui
marche et ce qui ne marche pas, chiffres à l'appui.

## Mise à jour du 15 décembre (après la phase 1 : 1883 Elo)

Les données ont rapporté +452 Elo : elles redeviennent prioritaires.

- **Étape A** : livre d'ouvertures (Lichess Elite, 2400+) + tables Syzygy 3-4-5, testés sur la v2 seule
  (référence et version outillée, mêmes adversaires 1600 / 1900 / 2200).
- **Étape B** : 4 M positions de plus avec **Stockfish 19** à 40 000 nœuds (la phase 1 utilisait la version
  du paquet Debian, plus ancienne), tout dans un volume Modal ; entraînement sur GPU L4
  (`flair/modal_pipeline.py`) d'un petit réseau v3 et d'un grand réseau 12×160 (5,8 M paramètres) ;
  Elo contre 1900 / 2200 / 2500. Budget ~6-7 $.
- **Étape C** : les « experts » (menace/captures, puis sorties par phase), A/B sur la v3.

### Étape C — les experts (code prêt le 15 décembre)

- **Menace et captures** (`--threat`) : 7 plans d'entrée calculés exactement — cases attaquées par chaque camp,
  pièces en prise de chaque camp, la menace de l'adversaire s'il avait le trait (un mat d'abord, sinon sa
  meilleure capture : départ et arrivée), cases d'où il peut donner échec. Coût : ~1 ms par position,
  soit ~+50 % de temps de recherche à nombre de simulations égal.
- **Phase de jeu** (`--buckets 4`) : un seul tronc, 4 sorties value/aux selon le nombre de pièces (comme NNUE).
- Protocole : trois petits réseaux 4×48 sur les mêmes 6 M positions et les mêmes réglages, Elo de chacun
  joué seul (sans vérificateur ni livre) contre Stockfish 19 à 1600 / 1900 / 2200. On garde un expert
  seulement s'il gagne nettement plus que la marge d'erreur.

**Bilan au 15 décembre (nuit)** : v3 à **2223 Elo**, au-dessus du jalon « 2000–2300 » prévu pour la phase 6.
Prochaine décision : mesurer la v3 à 800 et 1 600 simulations pour savoir si la vitesse de recherche
(réécriture en Rust) est le prochain levier.

**Après les mesures de la nuit du 15 décembre** : les experts n'ont rien apporté ; le calcul par coup rapporte gros
(2223 → 2571 de 200 à 1 600 simulations). Prochaines étapes, dans l'ordre :
1. **Recherche en Rust** (shakmaty pour les règles, réseau exporté en ONNX, évaluation par lots), et un **moteur UCI**
   pour jouer dans n'importe quelle interface ou sur Lichess.
2. **Échelle d'adversaires plus haute** (Stockfish 19 limité à 2500 / 2800 / 3100) pour mesurer au-delà de 2500.
3. **Jeu contre soi-même** à partir de la v3, une fois la recherche rapide (parties 20× moins chères).
