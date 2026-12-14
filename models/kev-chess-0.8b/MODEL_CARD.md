# kev-chess-0.8b

Kev-0.8B affiné sur 10 000 positions d'échecs annotées par Stockfish 16.
C'est un adaptateur LoRA (rang 16) et une tête de décision, à charger sur
`Qwen/Qwen3.5-0.8B-Base` (révision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`)
avec le code de [Kev](https://github.com/jaredpalmer/kev).

## Ce qu'il fait

Une requête System One avec une position d'échecs (échiquier en texte, FEN, derniers
coups) et trois questions, répondues en **un seul passage** :

| Question | Type | Réponse |
|---|---|---|
| `move` | choice | probabilité de chaque coup légal d'être le meilleur |
| `evaluation` | score | qui est mieux, sur 5 niveaux, du point de vue des Blancs |
| `critical` | noul | un seul coup tient-il la position ? |

Le format exact est dans `flair/kev_format.py` (`build_request`). Il faut envoyer les
mêmes textes de questions qu'à l'entraînement.

## Résultats (500 positions de parties jamais vues)

| Question | Kev-0.8B d'origine | kev-chess-0.8b |
|---|---|---|
| Coup de Stockfish trouvé | 10,2 % | 18,4 % |
| Évaluation (5 niveaux) | 23,6 % | 53,4 % |
| Position critique | 91,6 % | 94,6 % |
| Précision globale | 41,8 % | 55,5 % |
| Brier (plus bas = mieux) | 0,646 | 0,528 |
| Tâches d'origine de Kev (417 exemples) | 81,3 % | 81,3 % |

Gain global +13,7 points, intervalle de confiance à 95 % [+11,2 ; +15,9]. Température
calibrée : 1,11. Détails : `results/kev-chess-0.8b/`.

**Elo, joué seul** (un appel par coup, sans recherche, MacBook Air M4) : 10 victoires sur 10 contre
un joueur aléatoire ; 0 victoire, 2 nulles, 8 défaites contre Stockfish 19 limité à `UCI_Elo 1320`.
Soit **environ 940 Elo** sur l'échelle de Stockfish, avec une large incertitude (10 parties).
Voir [RESULTS.md](../../RESULTS.md#elo).

## Entraînement

- Départ : `jaredpalmer/kev-0.8b` (mode delta, LoRA et tête repris)
- Données : 10 000 positions + 2 000 exemples d'origine de Kev mélangés pour éviter l'oubli
- 1 époque, 1 500 pas, lr 2e-5, batch 4 × accum 2, bf16
- 1 × H100 80 Go chez Modal, 55 min d'entraînement
- Données : `data/kev-modal/`, script : `scripts/train_kev_modal.sh`

## Limites

- Il joue faiblement seul : 18 % de coups de Stockfish, contre ~30 % pour le petit
  réseau convolutif de Flair (0,27 M paramètres) entraîné sur 7,5× plus de positions.
- Sur un Mac, un appel prend ~1,8 s. Utilisé comme vérificateur, il ne peut être appelé
  que sur une petite partie des positions.
- Le 94,6 % sur les positions critiques est flatteur : « jamais critique » donnerait 92 %.

## Licence et crédits

Apache-2.0, comme Qwen3.5-0.8B-Base et Kev. Kev est de Jared Palmer ; Qwen3.5 est
d'Alibaba Cloud. Annotations par Stockfish 16.
