"""Entraîneur d'échecs personnel bâti sur Flair et Stockfish.

1. récupère tes parties chess.com (API publique),
2. les analyse (Stockfish pour la vérité, Flair pour les signaux qui s'expliquent),
3. en tire ton profil (où tu perds tes points, quelles erreurs reviennent),
4. te propose des puzzles Lichess ciblés sur tes faiblesses, à ta difficulté,
5. te montre ce que jouent les joueurs un peu plus forts dans tes ouvertures.

Lancement : python -m coach.server  (puis http://localhost:8765)
"""
