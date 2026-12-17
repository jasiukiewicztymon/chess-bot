"""Analyse de tes parties : Stockfish (la vérité) + Flair (les signaux qui s'expliquent).

Pour chaque coup que TU as joué : perte en « chances de gain » (même échelle que Lichess), catégorie
(imprécision, erreur, gaffe), type d'erreur (pièce laissée en prise, tactique ratée, mat raté ou subi, coup unique raté,
finale), et pour les moments clés une explication en français.
"""
import io
import math
import os
import shutil

import chess
import chess.engine
import chess.pgn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
NAMES = {chess.PAWN: "pion", chess.KNIGHT: "cavalier", chess.BISHOP: "fou", chess.ROOK: "tour", chess.QUEEN: "dame",
         chess.KING: "roi"}
MATE = 10000
VERSION = 2  # incrémenter quand le contenu de l'analyse change : le cache est alors refait


def find_stockfish():
    for p in (shutil.which("stockfish"), "/opt/homebrew/bin/stockfish", "/usr/local/bin/stockfish", "/usr/games/stockfish"):
        if p and os.path.exists(p):
            return p
    raise RuntimeError("Stockfish introuvable (brew install stockfish)")


def cp_of(score: chess.engine.PovScore, color) -> int:
    return score.pov(color).score(mate_score=MATE)


def win_chances(cp: int) -> float:
    """Entre -1 (perdu) et 1 (gagné), formule de Lichess."""
    return 2 / (1 + math.exp(-0.00368208 * max(-1500, min(1500, cp)))) - 1


def accuracy(wc_before: float, wc_after: float) -> float:
    """Précision d'un coup (0–100), formule de Lichess sur les chances de gain en pourcentage."""
    drop = max(0.0, (wc_before - wc_after) * 50)
    return max(0.0, min(100.0, 103.1668 * math.exp(-0.04354 * drop) - 3.1669))


def phase(board: chess.Board) -> str:
    pieces = sum(len(board.pieces(t, c)) for t in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN) for c in chess.COLORS)
    if board.fullmove_number <= 12 and pieces >= 12:
        return "ouverture"
    return "finale" if pieces <= 6 else "milieu"


def attacked_valuable(board: chess.Board, sq: chess.Square, color) -> list:
    """Cibles adverses attaquées par la pièce en sq : pièces de valeur (>= 3), le roi, ou toute pièce non défendue."""
    out = []
    for t in board.attacks(sq):
        p = board.piece_at(t)
        if p and p.color != color and (VAL[p.piece_type] >= 3 or p.piece_type == chess.KING
                                       or not board.is_attacked_by(p.color, t)):
            out.append(p.piece_type)
    return out


def _after_reply(board: chess.Board, reply: chess.Move) -> chess.Board:
    b = board.copy()
    b.push(reply)
    return b


def motif(board: chess.Board, move: chess.Move, score_after) -> tuple[str, list]:
    """Motif probable du meilleur coup (pour choisir les thèmes de puzzles)."""
    color = board.turn
    if score_after is not None and score_after.pov(color).is_mate() and score_after.pov(color).mate() > 0:
        n = score_after.pov(color).mate()
        return f"mat en {n}", ["mateIn1"] if n <= 1 else ["mateIn2", "mateIn3", "mate"]
    captured = board.piece_at(move.to_square)
    b = board.copy()
    b.push(move)
    if captured and not board.is_attacked_by(not color, move.to_square):
        return f"gain d'un {NAMES[captured.piece_type]} laissé sans défense", ["hangingPiece"]
    targets = attacked_valuable(b, move.to_square, color)
    if len(targets) >= 2:
        return "fourchette (une pièce attaque deux cibles)", ["fork"]
    if b.is_check():
        return "échec qui gagne du matériel", ["kingsideAttack", "attraction", "fork"]
    if captured:
        return "échange qui gagne du matériel", ["advantage", "crushing"]
    return "coup fort (avantage positionnel ou menace)", ["advantage", "quietMove"]


def explain(m: dict) -> str:
    """Une explication courte, en français, d'un moment clé."""
    parts = []
    if m["kind"] == "en_prise":
        parts.append(f"Ton coup {m['played']} laisse du matériel : l'adversaire peut répondre {m['reply']}.")
    elif m["kind"] == "mat_subi":
        parts.append(f"Après {m['played']}, l'adversaire a un mat ({m['reply']}…). Il fallait d'abord défendre le roi.")
    elif m["kind"] == "tactique_subie":
        parts.append(f"Après {m['played']}, l'adversaire a une tactique : {m['reply']}. Vérifie toujours ses échecs, "
                     "captures et attaques doubles avant de jouer.")
    elif m["kind"] == "tactique_ratee":
        parts.append(f"Occasion manquée : {m['best']} ({m['motif']}) gagnait nettement.")
    elif m["kind"] == "coup_unique":
        parts.append(f"Position critique : un seul coup tenait, {m['best']}. {m['played']} perd l'équilibre.")
    else:
        parts.append(f"{m['played']} est moins bon que {m['best']}.")
    if m.get("prior") is not None:
        if m["prior"] < 0.08:
            parts.append("Le bon coup était difficile à voir (peu naturel) : c'est un bon exercice.")
        elif m["prior"] > 0.4:
            parts.append("Le bon coup était pourtant le plus naturel : prends le temps de vérifier les captures et les échecs.")
    if m.get("critical") and m["critical"] > 0.5 and m["kind"] != "coup_unique":
        parts.append("Flair jugeait la position critique : c'était le moment de ralentir.")
    if m["phase"] == "finale":
        parts.append("En finale, chaque tempo compte : active le roi et calcule les courses de pions.")
    return " ".join(parts)


class Analyser:
    def __init__(self, seconds: float = 0.08, threads: int = 2, flair_net: str | None = None):
        self.engine = chess.engine.SimpleEngine.popen_uci(find_stockfish())
        self.engine.configure({"Threads": threads, "Hash": 128})
        self.limit = chess.engine.Limit(time=seconds)
        self.flair = None
        net = flair_net or os.path.join(ROOT, "models/flair/flair-large-moy.pt")
        if os.path.exists(net):
            try:
                from flair.evaluator import NetEvaluator
                self.flair = NetEvaluator(net, "cpu")
            except Exception:
                self.flair = None

    def close(self):
        self.engine.quit()

    def flair_signals(self, board: chess.Board, move: chess.Move):
        """(probabilité du coup selon Flair, criticité, [gain, nulle, perte]) ou None."""
        if self.flair is None:
            return None
        try:
            import numpy as np
            import torch

            from flair.encode import board_planes, legal_moves_and_indices
            with torch.inference_mode():
                pl, wdl, aux = self.flair._forward(np.stack([board_planes(board)]))
            moves, idx = legal_moves_and_indices(board)
            logits = pl[0][idx]
            p = np.exp(logits - logits.max())
            p /= p.sum()
            prior = float(p[list(moves).index(move)]) if move in moves else None
            return prior, float(aux[0][0]), [float(x) for x in wdl[0]]
        except Exception:
            return None

    def analyse_game(self, game_info: dict) -> dict:
        game = chess.pgn.read_game(io.StringIO(game_info["pgn"]))
        me = chess.WHITE if game_info["color"] == "white" else chess.BLACK
        board = game.board()
        nodes = list(game.mainline())
        infos = []  # analyse de chaque position (côté au trait)
        positions = [board.copy()]
        for node in nodes:
            board.push(node.move)
            positions.append(board.copy())
        for pos in positions:
            if pos.is_game_over():
                infos.append(None)
                continue
            multipv = 2 if pos.turn == me else 1
            infos.append(self.engine.analyse(pos, self.limit, multipv=multipv))
        # toute la partie, demi-coup par demi-coup (pour la revue) : éval côté Blancs, meilleur coup, meilleure suite
        evals = []
        for k, pos in enumerate(positions):
            if infos[k] is None:
                evals.append(MATE if pos.is_checkmate() and pos.turn == chess.BLACK else -MATE if pos.is_checkmate() else 0)
            else:
                evals.append(cp_of(infos[k][0]["score"], chess.WHITE))
        plies = []
        for i, node in enumerate(nodes):
            pos = positions[i]
            mover = pos.turn
            rec = {"san": pos.san(node.move), "uci": node.move.uci(), "fen": pos.fen(), "me": mover == me}
            if infos[i] is not None and infos[i][0].get("pv"):
                pv = infos[i][0]["pv"]
                rec["best_uci"], rec["best"] = pv[0].uci(), pos.san(pv[0])
                b, line = pos.copy(), []
                for mv in pv[:8]:
                    if not b.is_legal(mv):
                        break
                    line.append(b.san(mv))
                    b.push(mv)
                rec["pv"] = line
                sign = 1 if mover == chess.WHITE else -1
                drop = win_chances(sign * evals[i]) - win_chances(sign * evals[i + 1])
                rec["drop"] = round(drop, 3)
                if node.move != pv[0]:
                    rec["level"] = "gaffe" if drop >= 0.3 else "erreur" if drop >= 0.2 else "imprécision" if drop >= 0.1 else None
                    if rec["level"] is None:
                        del rec["level"]
            plies.append(rec)
        moves, accs = [], []
        for i, node in enumerate(nodes):
            pos = positions[i]
            if pos.turn != me or infos[i] is None:
                continue
            best_info = infos[i][0]
            best_cp = cp_of(best_info["score"], me)
            after = positions[i + 1]
            if infos[i + 1] is None:  # partie finie après mon coup
                after_cp = MATE if after.is_checkmate() else 0
            else:
                after_cp = cp_of(infos[i + 1][0]["score"], me)
            wb, wa = win_chances(best_cp), win_chances(after_cp)
            drop = wb - wa
            acc = accuracy(wb, wa)
            accs.append(acc)
            best_move = best_info["pv"][0]
            second_cp = cp_of(infos[i][1]["score"], me) if len(infos[i]) > 1 else None
            rec = {"ply": i, "move_no": pos.fullmove_number, "played": pos.san(node.move), "best": pos.san(best_move),
                   "played_uci": node.move.uci(), "best_uci": best_move.uci(), "pv": plies[i].get("pv", []),
                   "before": best_cp, "after": after_cp, "drop": round(drop, 3), "accuracy": round(acc, 1),
                   "phase": phase(pos), "fen": pos.fen()}
            if drop >= 0.3:
                rec["level"] = "gaffe"
            elif drop >= 0.2:
                rec["level"] = "erreur"
            elif drop >= 0.1:
                rec["level"] = "imprécision"
            if rec.get("level") in ("gaffe", "erreur") and node.move != best_move:
                reply_info = infos[i + 1][0] if infos[i + 1] is not None else None
                reply = reply_info["pv"][0] if reply_info and reply_info.get("pv") else None
                rec["reply"] = after.san(reply) if reply else ""
                if reply_info and reply_info["score"].pov(not me).is_mate() and reply_info["score"].pov(not me).mate() > 0:
                    rec["kind"], rec["themes"] = "mat_subi", ["mateIn1", "mateIn2", "defensiveMove"]
                elif reply and after.is_capture(reply) and after_cp <= best_cp - 250 and after.piece_at(reply.to_square) \
                        and VAL[after.piece_at(reply.to_square).piece_type] >= 3:
                    rec["kind"], rec["themes"] = "en_prise", ["hangingPiece", "trappedPiece"]
                elif not (best_cp >= 150 and best_cp - after_cp >= 150) and reply and (after.is_capture(reply) or after.gives_check(reply)
                                or len(attacked_valuable(_after_reply(after, reply), reply.to_square, not me)) >= 2):
                    rec["kind"], rec["themes"] = "tactique_subie", ["fork", "pin", "discoveredAttack", "defensiveMove"]
                elif best_cp >= 150 and best_cp - after_cp >= 150:
                    m, th = motif(pos, best_move, infos[i][0]["score"])
                    rec["kind"], rec["motif"], rec["themes"] = "tactique_ratee", m, th
                elif second_cp is not None and best_cp - second_cp >= 150:
                    rec["kind"], rec["themes"] = "coup_unique", ["defensiveMove", "equality"]
                else:
                    rec["kind"], rec["themes"] = "autre", ["advantage"]
                if rec["phase"] == "finale":
                    rec["themes"] = rec["themes"] + ["endgame"]
                sig = self.flair_signals(pos, best_move)
                if sig:
                    rec["prior"], rec["critical"], rec["wdl"] = round(sig[0], 3) if sig[0] is not None else None, round(sig[1], 2), [round(x, 2) for x in sig[2]]
                rec["explication"] = explain(rec)
            moves.append(rec)
        res = game_info["result"]
        score = 1.0 if res == "win" else 0.5 if res in ("agreed", "repetition", "stalemate", "insufficient", "50move",
                                                         "timevsinsufficient") else 0.0
        return {**{k: game_info[k] for k in ("url", "color", "my_rating", "opp_rating", "opp_name", "result", "eco",
                                             "time_class", "end_time")},
                "v": VERSION, "plies": plies, "evals": evals, "start_fen": positions[0].fen(),
                "pgn": game_info["pgn"], "score": score, "accuracy": round(sum(accs) / max(1, len(accs)), 1), "moves": moves,
                "opening": opening_name(game_info.get("eco", ""), game)}


def opening_name(eco_url: str, game) -> str:
    if eco_url and "/openings/" in eco_url:
        name = eco_url.rsplit("/openings/", 1)[1].replace("-", " ")
        words = name.split()
        # garde le nom de l'ouverture sans la suite de coups ajoutée par chess.com (« ... 3.Nf3 »)
        cut = [w for w in words if not any(ch.isdigit() for ch in w)]
        return " ".join(cut[:5])
    return game.headers.get("Opening") or game.headers.get("ECO") or "?"
