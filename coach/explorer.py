"""Ce que jouent les joueurs un peu plus forts que toi dans tes ouvertures (explorateur Lichess, par tranche d'Elo)."""
import io
import urllib.parse

import chess
import chess.pgn

from .http import get_json

BANDS = [400, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2500]


def bands_above(rating: int) -> list[int]:
    """La tranche juste au-dessus de ton niveau et la suivante (ex. 1100 -> 1200, 1400)."""
    up = [b for b in BANDS if b > rating]
    return up[:2] or [2200, 2500]


def compare(analyses: list[dict], rating: int, max_positions: int = 12) -> list[dict]:
    """Pour tes ouvertures les plus jouées : à quel coup tu t'écartes de ce que jouent les joueurs plus forts."""
    out, seen = [], set()
    ratings = ",".join(map(str, bands_above(rating)))
    for a in analyses:
        if len(out) >= max_positions:
            break
        game = chess.pgn.read_game(io.StringIO(a.get("pgn", ""))) if a.get("pgn") else None
        if game is None:
            continue
        me = chess.WHITE if a["color"] == "white" else chess.BLACK
        board = game.board()
        for i, move in enumerate(game.mainline_moves()):
            if i >= 16:
                break
            if board.turn == me:
                key = board.fen()
                if key in seen:
                    board.push(move)
                    continue
                seen.add(key)
                try:
                    url = "https://explorer.lichess.ovh/lichess?" + urllib.parse.urlencode(
                        {"variant": "standard", "speeds": "blitz,rapid", "ratings": ratings, "fen": key})
                    data = get_json(url, timeout=15)
                except Exception:
                    return out  # explorateur indisponible : on s'arrête sans erreur
                total = sum(m["white"] + m["draws"] + m["black"] for m in data.get("moves", []))
                if total >= 50:
                    top = data["moves"][0]
                    mine = next((m for m in data["moves"] if m["uci"] == move.uci()), None)
                    share = (mine["white"] + mine["draws"] + mine["black"]) / total if mine else 0.0
                    if top["uci"] != move.uci() and share < 0.15:
                        out.append({"opening": a["opening"], "move_no": board.fullmove_number, "fen": key,
                                    "played": board.san(move), "stronger": top["san"],
                                    "share_stronger": round(100 * (top["white"] + top["draws"] + top["black"]) / total),
                                    "share_mine": round(100 * share), "games": total, "bands": ratings})
                        break
            board.push(move)
    return out
