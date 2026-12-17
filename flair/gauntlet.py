"""Tournoi « gauntlet » : plusieurs réseaux Flair contre plusieurs adversaires de styles différents, et entre eux.

  python -m flair.gauntlet --nets v3b v4sp-full moy moy3 --sf 2500 2800 3100 --lc0 --games 12

Adversaires :
  - Stockfish 19 limité (UCI_Elo), 0,1 s par coup : moteur classique, l'échelle de référence ;
  - Leela Chess Zero (petit réseau 256x10, nombre de nœuds fixé) : même famille que Flair (réseau + MCTS),
    mais entraînée tout autrement ;
  - les réseaux Flair entre eux (tous contre tous).
Flair : flair-uci (recherche Rust + Neural Engine), 1 s par coup. Les parties sont jouées en tournées
(chaque tournée = 2 parties, couleurs inversées, par appariement), pour que tous jouent dans les mêmes conditions.

À la fin : score par adversaire, et un classement Elo commun (maximum de vraisemblance, Stockfish fixé à son UCI_Elo).
Tout est enregistré au fur et à mesure dans results/gauntlet/ : on peut arrêter et relancer, ça reprend.
"""
import argparse
import itertools
import json
import math
import os
import random
import shutil

import chess
import chess.engine
import chess.pgn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "gauntlet")


def book_opening(rng, plies):
    from .book import Book
    path = os.path.join(ROOT, "data/book/elite.json.gz")
    if not hasattr(book_opening, "book"):
        book_opening.book = Book.load(path) if os.path.exists(path) else None
    b = chess.Board()
    for _ in range(plies):
        m = book_opening.book.move(b) if book_opening.book else None
        if m is None:
            break
        b.push(m)
    return b


class Player:
    def __init__(self, name, kind, **kw):
        self.name, self.kind, self.kw, self.engine = name, kind, kw, None

    def start(self):
        if self.engine is None:
            if self.kind == "flair":
                self.engine = chess.engine.SimpleEngine.popen_uci([os.path.join(ROOT, "flair-uci")], timeout=None)
                self.engine.configure({"StrongNet": os.path.join(ROOT, f"models/flair/flair-large-{self.kw['net']}.pt"),
                                       "OwnBook": False})
            elif self.kind == "sf":
                self.engine = chess.engine.SimpleEngine.popen_uci(self.kw["path"])
                self.engine.configure({"UCI_LimitStrength": True, "UCI_Elo": self.kw["elo"], "Threads": 1})
            else:
                self.engine = chess.engine.SimpleEngine.popen_uci([self.kw["path"], f"--weights={self.kw['weights']}"])
        return self.engine

    def limit(self, movetime):
        if self.kind == "sf":
            return chess.engine.Limit(time=0.1)
        if self.kind == "lc0":
            return chess.engine.Limit(nodes=self.kw["nodes"])
        return chess.engine.Limit(time=movetime)

    def stop(self):
        if self.engine is not None:
            try:
                self.engine.quit()
            except Exception:
                pass
            self.engine = None


def play(white, black, start, movetime):
    board = start.copy()
    for p in (white, black):
        p.start()
    while not board.is_game_over(claim_draw=True) and board.ply() < 400:
        p = white if board.turn == chess.WHITE else black
        move = p.engine.play(board, p.limit(movetime)).move
        if move not in board.legal_moves:
            raise RuntimeError(f"{p.name} : coup illégal {move.uci()} dans {board.fen()}")
        board.push(move)
    res = board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "1/2-1/2"
    return board, res


def fit_elo(results, anchors):
    """Elo par maximum de vraisemblance (modèle logistique, nulle = demi-point), anchors : {nom: elo fixé}."""
    names = sorted({r["white"] for r in results} | {r["black"] for r in results})
    elo = {n: anchors.get(n, 2800.0) for n in names}
    for _ in range(2000):
        grad = {n: 0.0 for n in names}
        for r in results:
            s = {"1-0": 1.0, "0-1": 0.0}.get(r["result"], 0.5)
            e = 1 / (1 + 10 ** ((elo[r["black"]] - elo[r["white"]]) / 400))
            grad[r["white"]] += s - e
            grad[r["black"]] -= s - e
        for n in names:
            if n not in anchors:
                elo[n] += 8 * grad[n] / max(1, sum(1 for r in results if n in (r["white"], r["black"])))
    return elo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", nargs="+", default=["v3b", "v4sp-full", "moy", "moy3"])
    ap.add_argument("--sf", nargs="*", type=int, default=[2500, 2800, 3100])
    ap.add_argument("--lc0", action="store_true", help="ajouter Leela Chess Zero (lc0 + petit réseau)")
    ap.add_argument("--lc0-weights", default=os.path.join(ROOT, "data/lc0/t1-256x10-distilled-swa-2432500.pb.gz"))
    ap.add_argument("--lc0-nodes", type=int, default=800)
    ap.add_argument("--games", type=int, default=12, help="parties par appariement (paires de couleurs)")
    ap.add_argument("--movetime", type=float, default=1.0)
    ap.add_argument("--no-round-robin", action="store_true")
    ap.add_argument("--stockfish", default=shutil.which("stockfish") or "/opt/homebrew/bin/stockfish")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    flair = [Player(f"flair-{n}", "flair", net=n) for n in args.nets]
    opps = [Player(f"stockfish-{e}", "sf", path=args.stockfish, elo=e) for e in args.sf]
    if args.lc0:
        lc0 = shutil.which("lc0") or "/opt/homebrew/bin/lc0"
        if os.path.exists(args.lc0_weights) and os.path.exists(lc0):
            opps.append(Player(f"lc0-{args.lc0_nodes}n", "lc0", path=lc0, weights=args.lc0_weights, nodes=args.lc0_nodes))
        else:
            print("Leela introuvable (lc0 ou réseau absent) : tournoi sans elle.")
    pairs = [(f, o) for f in flair for o in opps]
    if not args.no_round_robin:
        pairs += list(itertools.combinations(flair, 2))
    log_path = os.path.join(OUT, "parties.jsonl")
    done = []
    if os.path.exists(log_path):
        done = [json.loads(line) for line in open(log_path) if line.strip()]
    count = {}
    for r in done:
        key = tuple(sorted((r["white"], r["black"])))
        count[key] = count.get(key, 0) + 1
    rng = random.Random(1)
    total = len(pairs) * args.games
    print(f"{len(pairs)} appariements × {args.games} parties = {total} parties (déjà jouées : {len(done)})", flush=True)
    try:
        for rnd in range(args.games // 2):
            for a, b in pairs:
                key = tuple(sorted((a.name, b.name)))
                if count.get(key, 0) >= 2 * (rnd + 1):
                    continue
                start = book_opening(rng, rng.randint(4, 10))
                for white, black in ((a, b), (b, a)):
                    if count.get(key, 0) >= 2 * (rnd + 1):
                        break
                    board, res = play(white, black, start, args.movetime)
                    rec = {"white": white.name, "black": black.name, "result": res, "plies": board.ply()}
                    with open(log_path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    with open(os.path.join(OUT, "parties.pgn"), "a") as f:
                        g = chess.pgn.Game.from_board(board)
                        g.headers.update({"White": white.name, "Black": black.name, "Result": res})
                        f.write(str(g) + "\n\n")
                    done.append(rec)
                    count[key] = count.get(key, 0) + 1
                    print(f"[{len(done)}/{total}] {white.name} – {black.name} : {res}", flush=True)
    finally:
        for p in flair + opps:
            p.stop()
    # résumé
    names = [p.name for p in flair]
    cols = [o.name for o in opps] + ([n for n in names] if not args.no_round_robin else [])
    print("\nScore de chaque réseau (points / parties) :")
    print(f"{'':<18}" + "".join(f"{c.replace('stockfish', 'sf'):>14}" for c in cols))
    for n in names:
        line = f"{n:<18}"
        for c in cols:
            pts = games = 0
            for r in done:
                if {r["white"], r["black"]} == {n, c} and n != c:
                    s = {"1-0": 1.0, "0-1": 0.0}.get(r["result"], 0.5)
                    pts += s if r["white"] == n else 1 - s
                    games += 1
            line += f"{(f'{pts:g}/{games}' if games else '—'):>14}"
        print(line)
    anchors = {o.name: float(o.kw["elo"]) for o in opps if o.kind == "sf"}
    elo = fit_elo(done, anchors)
    print("\nClassement Elo commun (Stockfish fixé à son UCI_Elo) :")
    for n, e in sorted(elo.items(), key=lambda kv: -kv[1]):
        if n not in anchors:
            g = sum(1 for r in done if n in (r["white"], r["black"]))
            print(f"  {n:<18} {e:6.0f}  ({g} parties)")
    with open(os.path.join(OUT, "classement.json"), "w") as f:
        json.dump({"elo": elo, "games": len(done)}, f, indent=2)


if __name__ == "__main__":
    main()
