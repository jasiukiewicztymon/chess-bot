"""Théorie des ouvertures : fiches guidées (theory_data.py) et lien avec tes parties.

library() : les fiches, chaque coup avec sa position (FEN) et son UCI, pour le plateau guidé.
link_games(analyses) : pour chaque partie, la variante la plus proche et le moment où l'un des deux en sort.
"""
import io

import chess
import chess.pgn

from .theory_data import OPENINGS

_LIB = None


def library() -> list[dict]:
    global _LIB
    if _LIB is not None:
        return _LIB
    out = []
    for o in OPENINGS:
        vs = []
        for v in o["variations"]:
            b = chess.Board()
            steps = []
            for san, note in v["moves"]:
                mv = b.parse_san(san)  # lève une erreur si un coup de la fiche est illégal
                steps.append({"san": san, "uci": mv.uci(), "fen": b.fen(), "note": note})
                b.push(mv)
            vs.append({"name": v["name"], "idea": v["idea"], "steps": steps, "end_fen": b.fen()})
        out.append({k: o[k] for k in ("id", "name", "eco", "side", "match", "intro", "ideas")} | {"variations": vs})
    _LIB = out
    return out


def _sans(pgn: str) -> list[str]:
    g = chess.pgn.read_game(io.StringIO(pgn))
    b, out = g.board(), []
    for mv in g.mainline_moves():
        out.append(b.san(mv))
        b.push(mv)
    return out


def link_games(analyses: list[dict]) -> dict:
    """{id d'ouverture: {games, points, links:[...]}} — seulement pour les ouvertures de la bibliothèque."""
    lib = library()
    res = {}
    for a in analyses:
        try:
            sans = _sans(a["pgn"])
        except Exception:
            continue
        best = None  # (longueur commune, ouverture, variante)
        for o in lib:
            for vi, v in enumerate(o["variations"]):
                n = 0
                for st, s in zip(v["steps"], sans):
                    if st["san"] != s:
                        break
                    n += 1
                name_hit = any(m.lower() in (a.get("opening") or "").lower() for m in o["match"])
                key = (n + (2 if name_hit else 0), n)
                if best is None or key > best[0]:
                    best = (key, o, vi, v, n)
        if best is None:
            continue
        _, o, vi, v, n = best
        name_hit = any(m.lower() in (a.get("opening") or "").lower() for m in o["match"])
        if n < 4 and not name_hit:
            continue
        me_white = a["color"] == "white"
        link = {"url": a["url"], "opp": a.get("opp_name"), "color": a["color"], "score": a.get("score"), "variation": vi,
                "variation_name": v["name"], "in_book": n, "end_time": a.get("end_time")}
        if n < len(v["steps"]) and n < len(sans):
            who_me = (n % 2 == 0) == me_white
            plies = a.get("plies") or []
            link |= {"ply": n, "move_no": n // 2 + 1, "who": "toi" if who_me else "adversaire", "played": sans[n],
                     "book": v["steps"][n]["san"], "book_note": v["steps"][n]["note"],
                     "drop": plies[n].get("drop") if n < len(plies) else None}
        r = res.setdefault(o["id"], {"games": 0, "points": 0.0, "links": []})
        r["games"] += 1
        r["points"] += a.get("score") or 0
        r["links"].append(link)
    for r in res.values():
        r["score"] = round(100 * r["points"] / r["games"])
        r["links"].sort(key=lambda l: -(l.get("end_time") or 0))
        r["links"] = r["links"][:15]
    return res
