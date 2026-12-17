"""Tes parties chess.com, via l'API publique (aucun mot de passe)."""
import json
import os

from .http import get_json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "coach")


def fetch_games(username: str, max_games: int = 80, time_classes=("rapid", "blitz")) -> list[dict]:
    """Les dernières parties classées (cadences choisies), les plus récentes d'abord."""
    archives = get_json(f"https://api.chess.com/pub/player/{username.lower()}/games/archives")["archives"]
    out = []
    for url in reversed(archives):
        for g in reversed(get_json(url).get("games", [])):
            if g.get("rules") != "chess" or not g.get("rated") or g.get("time_class") not in time_classes or not g.get("pgn"):
                continue
            me_white = g["white"]["username"].lower() == username.lower()
            me, opp = (g["white"], g["black"]) if me_white else (g["black"], g["white"])
            out.append({
                "url": g["url"], "pgn": g["pgn"], "end_time": g.get("end_time", 0), "time_class": g["time_class"],
                "time_control": g.get("time_control"), "color": "white" if me_white else "black",
                "my_rating": me.get("rating"), "opp_rating": opp.get("rating"), "opp_name": opp.get("username"),
                "result": me.get("result"), "eco": g.get("eco", ""),
            })
            if len(out) >= max_games:
                return out
    return out


def player_stats(username: str) -> dict:
    s = get_json(f"https://api.chess.com/pub/player/{username.lower()}/stats")
    out = {}
    for k in ("chess_rapid", "chess_blitz", "chess_bullet", "tactics"):
        if k in s:
            last = s[k].get("last", {}).get("rating") if "last" in s[k] else s[k].get("highest", {}).get("rating")
            best = s[k].get("best", {}).get("rating") if "best" in s[k] else s[k].get("highest", {}).get("rating")
            out[k.replace("chess_", "")] = {"rating": last, "best": best}
    return out


def save(obj, name):
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, name), "w") as f:
        json.dump(obj, f)


def load(name, default=None):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        return default
    with open(p) as f:
        return json.load(f)
