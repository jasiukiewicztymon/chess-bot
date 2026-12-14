"""Estimation d'Elo à partir de matchs contre des adversaires de niveau connu (une « échelle »).

Méthode : maximum de vraisemblance du modèle logistique d'Elo sur tous les matchs à la fois,
intervalle de confiance à 95 % par le rapport de vraisemblance (on garde les Elo dont la
log-vraisemblance est à moins de 1,92 du maximum).
"""
import math


def expected(r: float, opp: float) -> float:
    return 1.0 / (1.0 + 10 ** ((opp - r) / 400.0))


def log_likelihood(r: float, matches) -> float:
    ll = 0.0
    for opp, w, d, l in matches:
        e = min(max(expected(r, opp), 1e-12), 1 - 1e-12)
        ll += w * math.log(e) + l * math.log(1 - e) + d * 0.5 * (math.log(e) + math.log(1 - e))
    return ll


def estimate(matches, lo: int = -500, hi: int = 4000):
    """matches : liste de (Elo de l'adversaire, victoires, nulles, défaites). -> (Elo, bas, haut)."""
    grid = range(lo, hi + 1)
    lls = [log_likelihood(r, matches) for r in grid]
    best = max(range(len(lls)), key=lls.__getitem__)
    inside = [r for r, ll in zip(grid, lls) if ll >= lls[best] - 1.92]
    return grid[best], min(inside), max(inside)


def score_diff(score: float) -> float:
    s = min(max(score, 0.01), 0.99)
    return -400 * math.log10(1 / s - 1)
