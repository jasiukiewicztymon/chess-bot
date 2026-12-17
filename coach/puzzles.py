"""Puzzles Lichess (base libre, plusieurs millions, avec difficulté et thèmes), choisis selon ton profil."""
import csv
import io
import json
import os
import random

from .http import download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "coach")
URL = "https://database.lichess.org/lichess_db_puzzle.csv.zst"
FIELDS = ["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation", "Popularity", "NbPlays", "Themes", "GameUrl",
          "OpeningTags"]


def ensure_db(progress=print) -> str:
    """Télécharge la base une fois (~300 Mo) et en garde un extrait filtré (puzzles populaires) de taille raisonnable."""
    os.makedirs(DATA, exist_ok=True)
    small = os.path.join(DATA, "puzzles_extrait.csv")
    if os.path.exists(small):
        return small
    zst = os.path.join(DATA, "lichess_db_puzzle.csv.zst")
    if not os.path.exists(zst):
        progress("Téléchargement de la base de puzzles Lichess (~300 Mo, une seule fois)…")
        download(URL, zst + ".part", timeout=3600)
        os.replace(zst + ".part", zst)
    import zstandard
    progress("Préparation d'un extrait (puzzles populaires, 400 à 2600)…")
    kept = 0
    with open(zst, "rb") as fh, open(small + ".part", "w", newline="") as out:
        reader = csv.reader(io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8"))
        w = csv.writer(out)
        for row in reader:
            if not row or row[0] == "PuzzleId":
                continue
            try:
                rating, pop, plays = int(row[3]), int(row[5]), int(row[6])
            except (ValueError, IndexError):
                continue
            if 400 <= rating <= 2600 and pop >= 80 and plays >= 200:
                w.writerow(row[:8])
                kept += 1
    os.replace(small + ".part", small)
    progress(f"{kept:,} puzzles gardés.")
    return small


def pick(profile: dict, rating: int, n: int = 30, seed: int | None = None) -> list[dict]:
    """n puzzles : 70 % sur tes thèmes faibles, 30 % variés ; difficulté de ton niveau à +250."""
    path = ensure_db()
    themes = [t for t, _ in profile.get("themes", [])][:6] or ["fork", "hangingPiece", "mateIn2"]
    lo, hi = rating - 50, rating + 250
    pool_theme, pool_other = [], []
    with open(path) as f:
        for row in csv.reader(f):
            r = int(row[3])
            if not lo <= r <= hi:
                continue
            ts = row[7].split()
            item = {"id": row[0], "fen": row[1], "moves": row[2].split(), "rating": r, "themes": ts}
            (pool_theme if any(t in ts for t in themes) else pool_other).append(item)
    rng = random.Random(seed)
    k = min(len(pool_theme), int(n * 0.7))
    chosen = rng.sample(pool_theme, k) + rng.sample(pool_other, min(len(pool_other), n - k))
    rng.shuffle(chosen)
    chosen.sort(key=lambda p: p["rating"])  # du plus facile au plus dur
    return chosen


def load_progress() -> dict:
    p = os.path.join(DATA, "puzzles_progres.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {"rating": None, "done": []}


def record(puzzle_id: str, puzzle_rating: int, success: bool, base_rating: int):
    """Petit classement de puzzles (Elo, K=24), en partant de ton niveau."""
    prog = load_progress()
    r = prog["rating"] or base_rating
    e = 1 / (1 + 10 ** ((puzzle_rating - r) / 400))
    prog["rating"] = round(r + 24 * ((1.0 if success else 0.0) - e))
    prog["done"].append({"id": puzzle_id, "rating": puzzle_rating, "ok": success})
    with open(os.path.join(DATA, "puzzles_progres.json"), "w") as f:
        json.dump(prog, f)
    return prog["rating"]
