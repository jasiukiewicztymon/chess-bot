"""Serveur local de l'entraîneur : http://localhost:8765

  python -m coach.server --user titithechessplayer
"""
import argparse
import json
import os
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import explorer, games, puzzles
from .profile import build_profile

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
STATE = {"status": "prêt", "busy": False, "log": []}
LOCK = threading.Lock()


def say(msg):
    with LOCK:
        STATE["status"] = msg
        STATE["log"] = (STATE["log"] + [time.strftime("%H:%M:%S ") + msg])[-40:]
    print(msg, flush=True)


def refresh(username: str, n_games: int, seconds: float):
    from .analyse import Analyser
    try:
        STATE["busy"] = True
        say("Récupération de tes parties chess.com…")
        gs = games.fetch_games(username, max_games=n_games)
        try:
            stats = games.player_stats(username)
        except Exception:
            stats = {}
        from .analyse import VERSION
        cache = {a["url"]: a for a in games.load("analyses.json", [])}
        todo = [g for g in gs if g["url"] not in cache or cache[g["url"]].get("v") != VERSION]
        say(f"{len(gs)} parties trouvées, {len(todo)} nouvelles à analyser.")
        if todo:
            an = Analyser(seconds=seconds)
            try:
                for i, g in enumerate(todo, 1):
                    say(f"Analyse de la partie {i}/{len(todo)} (contre {g['opp_name']})…")
                    try:
                        cache[g["url"]] = an.analyse_game(g)
                    except Exception as e:
                        say(f"  partie ignorée ({e})")
                    if i % 5 == 0:
                        games.save(list(cache.values()), "analyses.json")
            finally:
                an.close()
        games.save(list(cache.values()), "analyses.json")
        urls = {g["url"] for g in gs}
        analyses = sorted((a for a in cache.values() if a["url"] in urls), key=lambda a: -a["end_time"])
        prof = build_profile(analyses, stats)
        try:
            from . import theory
            prof["theory_links"] = theory.link_games(analyses)
        except Exception as e:
            say(f"  théorie : {e}")
        games.save(prof, "profil.json")
        rating = prof.get("rating_now") or 1200
        say("Ouvertures : comparaison avec les joueurs un peu plus forts (explorateur Lichess)…")
        try:
            cmp = explorer.compare(analyses, rating)
        except Exception:
            cmp = []
        games.save(cmp, "ouvertures.json")
        say("Choix des puzzles selon ton profil…")
        prog = puzzles.load_progress()
        pz = puzzles.pick(prof, prog.get("rating") or rating, n=30, seed=int(time.time()) // 86400)
        games.save(pz, "puzzles.json")
        say("Prêt.")
    except Exception as e:
        traceback.print_exc()
        say(f"Erreur : {e}")
    finally:
        STATE["busy"] = False


class Handler(BaseHTTPRequestHandler):
    username = "titithechessplayer"
    n_games = 60
    seconds = 0.08

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            with open(os.path.join(WEB, "index.html"), "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/chess.js":  # chess.js 1.0.0 (licence BSD-2), livré avec l'entraîneur : marche sans Internet
            with open(os.path.join(WEB, "chess.js"), "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/api/state":
            prof = games.load("profil.json", {})
            prog = puzzles.load_progress()
            self._json({"user": self.username, "status": STATE["status"], "busy": STATE["busy"], "log": STATE["log"][-8:],
                        "profile": prof, "openings": games.load("ouvertures.json", []),
                        "puzzles": games.load("puzzles.json", []), "puzzle_rating": prog.get("rating"),
                        "puzzles_done": len(prog.get("done", []))})
        elif u.path == "/api/games":
            keep = ("url", "color", "my_rating", "opp_rating", "opp_name", "result", "score", "accuracy", "opening",
                    "time_class", "end_time")
            rows = [{k: a.get(k) for k in keep} | {"blunders": sum(1 for m in a.get("moves", []) if m.get("level") == "gaffe")}
                    for a in games.load("analyses.json", [])]
            self._json(sorted(rows, key=lambda r: -(r["end_time"] or 0)))
        elif u.path == "/api/theory":
            from . import theory
            self._json(theory.library())
        elif u.path == "/api/game":
            url = parse_qs(u.query).get("url", [""])[0]
            a = next((x for x in games.load("analyses.json", []) if x["url"] == url), None)
            self._json(a or {}, 200 if a else 404)
        else:
            self._json({"error": "introuvable"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        data = json.loads(self.rfile.read(n) or b"{}")
        if u.path == "/api/refresh":
            if not STATE["busy"]:
                threading.Thread(target=refresh, args=(self.username, int(data.get("games", self.n_games)), self.seconds),
                                 daemon=True).start()
            self._json({"ok": True})
        elif u.path == "/api/puzzle":
            prof = games.load("profil.json", {})
            r = puzzles.record(data["id"], int(data["rating"]), bool(data["ok"]), prof.get("rating_now") or 1200)
            self._json({"rating": r})
        elif u.path == "/api/more_puzzles":
            prof = games.load("profil.json", {})
            prog = puzzles.load_progress()
            pz = puzzles.pick(prof, prog.get("rating") or prof.get("rating_now") or 1200, n=30, seed=int(time.time()))
            games.save(pz, "puzzles.json")
            self._json({"ok": True})
        else:
            self._json({"error": "introuvable"}, 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="titithechessplayer")
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--seconds", type=float, default=0.08, help="temps Stockfish par position")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    Handler.username, Handler.n_games, Handler.seconds = args.user, args.games, args.seconds
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://localhost:{args.port}"
    print(f"Entraîneur prêt : {url}  (Ctrl+C pour arrêter)", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
