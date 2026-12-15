"""Fait jouer Flair contre Stockfish bridé (ou contre un joueur aléatoire) et estime l'écart d'Elo.

Usage :
  python -m flair.arena --net runs/flair.pt --games 20 --sims 200 --opponent skill:0
  python -m flair.arena --net runs/flair.pt --games 20 --sims 0 --opponent random      # pur flair, sans recherche
  python -m flair.arena --net runs/small.pt --kev http://127.0.0.1:8009 --sims 200     # cascade avec Kev
Adversaires : random · skill:N (Stockfish « Skill Level » 0..20) · elo:N (Stockfish limité, N >= 1320)
"""
import argparse
import json
import math
import random
import time

import chess
import chess.engine
import chess.pgn

from .datagen import find_stockfish
from .evaluator import CascadeEvaluator, KevEvaluator, NetEvaluator
from .mcts import MCTS, policy_move


class Opponent:
    def __init__(self, spec: str, stockfish: str | None, movetime: float):
        self.spec, self.engine, self.movetime = spec, None, movetime
        self.rng = random.Random(1)
        if spec != "random":
            self.engine = chess.engine.SimpleEngine.popen_uci(find_stockfish(stockfish))
            kind, val = spec.split(":")
            if kind == "skill":
                self.engine.configure({"Skill Level": int(val), "Threads": 1})
            elif kind == "elo":
                self.engine.configure({"UCI_LimitStrength": True, "UCI_Elo": int(val), "Threads": 1})

    def move(self, board):
        if self.engine is None:
            return self.rng.choice(list(board.legal_moves))
        return self.engine.play(board, chess.engine.Limit(time=self.movetime)).move

    def close(self):
        if self.engine:
            self.engine.quit()


def elo_diff(score: float) -> float:
    s = min(max(score, 0.01), 0.99)
    return -400 * math.log10(1 / s - 1)


def play_game(evaluator, opp: Opponent, flair_white: bool, sims: int, adaptive: bool, max_plies: int = 300,
              book=None, tablebase=None, stats: dict | None = None):
    """Joue une partie. book : livre d'ouvertures (flair.book) ; tablebase : tables de finales (flair.tablebase)."""
    board = chess.Board()
    mcts = MCTS(evaluator) if sims > 0 else None
    sims_used, moves_flair, t_flair = 0, 0, 0.0
    stats = stats if stats is not None else {}
    stats.setdefault("book_moves", 0)
    stats.setdefault("tablebase_moves", 0)
    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        if (board.turn == chess.WHITE) == flair_white:
            t = time.perf_counter()
            move = book.move(board) if book else None
            if move is not None:
                stats["book_moves"] += 1
            elif tablebase is not None and (move := tablebase.best_move(board)) is not None:
                stats["tablebase_moves"] += 1
            elif mcts:
                r = mcts.search(board, max_sims=sims, adaptive=adaptive)
                move = r.move
                sims_used += r.sims
            else:
                move = policy_move(evaluator, board)
            t_flair += time.perf_counter() - t
            moves_flair += 1
        else:
            move = opp.move(board)
        board.push(move)
        if mcts:
            mcts.advance(move, board)
    result = board.result(claim_draw=True)
    if result == "*":
        result = "1/2-1/2"  # limite de coups atteinte
    score = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result]
    if not flair_white:
        score = 1 - score
    game = chess.pgn.Game.from_board(board)
    game.headers["White"] = "Flair" if flair_white else opp.spec
    game.headers["Black"] = opp.spec if flair_white else "Flair"
    game.headers["Result"] = result
    return score, sims_used / max(1, moves_flair), t_flair / max(1, moves_flair), str(game)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default=None, help="petit réseau (le brouillon)")
    ap.add_argument("--kev_only", action="store_true", help="Kev joue seul, sans réseau ni recherche (avec --kev)")
    ap.add_argument("--label", default=None, help="nom du joueur dans le résumé")
    ap.add_argument("--strong_net", default=None, help="réseau plus gros servant de vérificateur (à la place de Kev)")
    ap.add_argument("--kev", default=None, help="URL d'un serveur Kev, ex. http://127.0.0.1:8009 (vérificateur)")
    ap.add_argument("--opponent", default="skill:0")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--sims", type=int, default=200, help="0 = pas de recherche (pur flair)")
    ap.add_argument("--fixed", action="store_true", help="désactive la recherche adaptative")
    ap.add_argument("--movetime", type=float, default=0.05, help="secondes par coup pour Stockfish")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stockfish", default=None)
    ap.add_argument("--pgn", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    if args.kev_only:
        if not args.kev:
            raise SystemExit("--kev_only demande --kev http://127.0.0.1:8009")
        evaluator = KevEvaluator(args.kev)
        args.sims = 0
    else:
        if not args.net:
            raise SystemExit("--net est requis (sauf avec --kev_only)")
        evaluator = NetEvaluator(args.net, args.device)
    if not args.kev_only and (args.kev or args.strong_net):
        strong = KevEvaluator(args.kev) if args.kev else NetEvaluator(args.strong_net, args.device)
        evaluator = CascadeEvaluator(evaluator, strong)
    opp = Opponent(args.opponent, args.stockfish, args.movetime)
    scores, sims, times, pgns = [], [], [], []
    try:
        for g in range(args.games):
            s, avg_sims, avg_t, pgn = play_game(evaluator, opp, g % 2 == 0, args.sims, not args.fixed)
            scores.append(s); sims.append(avg_sims); times.append(avg_t); pgns.append(pgn)
            tot = sum(scores) / len(scores)
            print(f"partie {g + 1}/{args.games} : {'+' if s == 1 else '=' if s == 0.5 else '-'}  · score {tot * 100:.0f} % · "
                  f"{avg_sims:.0f} sims/coup · {avg_t * 1000:.0f} ms/coup", flush=True)
    finally:
        opp.close()
    score = sum(scores) / len(scores)
    w, d, l = scores.count(1.0), scores.count(0.5), scores.count(0.0)
    summary = {"player": args.label or ("kev" if args.kev_only else "flair"), "opponent": args.opponent, "games": args.games, "sims": args.sims, "adaptive": not args.fixed,
               "wins": w, "draws": d, "losses": l, "score": score, "elo_diff": round(elo_diff(score)),
               "avg_sims_per_move": sum(sims) / len(sims), "avg_ms_per_move": 1000 * sum(times) / len(times)}
    if isinstance(evaluator, CascadeEvaluator):
        summary["strong_share"] = evaluator.strong_share()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.pgn:
        open(args.pgn, "w").write("\n\n".join(pgns))
    if args.json:
        json.dump(summary, open(args.json, "w"), indent=2)


if __name__ == "__main__":
    main()
