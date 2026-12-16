"""Flair comme moteur UCI : à utiliser dans n'importe quelle interface d'échecs (En Croissant, Cute Chess,
Arena, Banksia…) ou avec lichess-bot.

  python -m flair.uci                      # puis parler UCI sur l'entrée standard
  ./flair-uci                              # lanceur à donner à l'interface (racine du dépôt)

SmallDevice / StrongDevice : cpu, mps (GPU Apple), ane (Neural Engine via Core ML), coreml (Core ML choisit).

Réglages par défaut, mesurés sur un MacBook Air M4 : petit réseau v3 sur le processeur, grand réseau v3 sur le
GPU Apple, lots de 64. Le livre d'ouvertures et les tables de finales sont utilisés s'ils sont présents.
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time

import chess
import torch

from .book import Book
from .coreml import make_evaluator
from .evaluator import CascadeEvaluator
from .fast import FastMCTS
from .fast import available as rust_available
from .mcts import MCTS
from .tablebase import TablebaseEvaluator, open_if_exists

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "Flair v3"


def _has_coreml() -> bool:
    if not torch.backends.mps.is_available():  # Core ML : macOS Apple Silicon seulement
        return False
    try:
        import coremltools  # noqa: F401
        return True
    except ImportError:
        return False


def default_options():
    gpu = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    ane = _has_coreml()
    return {
        "SmallNet": os.path.join(ROOT, "models/flair/flair-small-v3.pt"),
        "StrongNet": os.path.join(ROOT, "models/flair/flair-large-v4sp-full.pt"),
        # Mac M4 : les deux réseaux sur le Neural Engine, lots de 128 = 1 940 simulations/s (contre 907 en PyTorch)
        "SmallDevice": "ane" if ane else "cpu",
        "StrongDevice": "ane" if ane else gpu,
        "Batch": 128 if ane else 64 if gpu != "cpu" else 8,
        # le grand réseau est appelé si la position semble critique (>= CriticalThreshold %)
        # ou si le petit réseau hésite (son coup préféré < ConfidenceThreshold %)
        "CriticalThreshold": 50,
        "ConfidenceThreshold": 20,
        "Threads": 4,
        "Book": os.path.join(ROOT, "data/book/elite.json.gz"),
        "SyzygyPath": os.path.join(ROOT, "data/syzygy"),
        "OwnBook": True,
        # recherche en Rust (rust/flair_core) si elle est compilée : grand réseau partout, sans cascade
        "RustSearch": True,
        "MaxSims": 0,  # 0 = selon le temps ; sinon nombre fixe de simulations par coup
        "MoveOverhead": 100,  # ms gardées en réserve à chaque coup (latence de l'interface)
    }


def value_to_cp(v: float) -> int:
    v = max(min(v, 0.999), -0.999)
    return int(round(290.68 * math.tan(1.548 * v)))  # même courbe que les premières versions de Leela


class Engine:
    def __init__(self, out=sys.stdout):
        self.out = out
        self.opts = default_options()
        self.board = chess.Board()
        self.loaded = False
        self.stop_flag = threading.Event()
        self.thread: threading.Thread | None = None
        self.rate = 500.0  # simulations/s, ajusté pendant la partie

    def send(self, line: str):
        self.out.write(line + "\n")
        self.out.flush()

    # ------------------------------------------------------------ chargement
    def load(self):
        if self.loaded:
            return
        torch.set_num_threads(int(self.opts["Threads"]))
        self.book = Book.load(self.opts["Book"]) if self.opts["OwnBook"] and os.path.exists(self.opts["Book"]) else None
        self.tb = open_if_exists(self.opts["SyzygyPath"])
        if self.opts["RustSearch"] and rust_available():
            strong = self.opts["StrongNet"] if self.opts["StrongNet"] and os.path.exists(self.opts["StrongNet"]) else self.opts["SmallNet"]
            self.mcts = FastMCTS(make_evaluator(strong, self.opts["StrongDevice"]), batch=int(self.opts["Batch"]))
            self.mcts.search(chess.Board(), 64, adaptive=False)  # échauffement
            self.mcts.clear()
            self.loaded = True
            return
        small = make_evaluator(self.opts["SmallNet"], self.opts["SmallDevice"])
        ev = small
        if self.opts["StrongNet"] and os.path.exists(self.opts["StrongNet"]):
            ev = CascadeEvaluator(small, make_evaluator(self.opts["StrongNet"], self.opts["StrongDevice"]),
                                  critical_threshold=int(self.opts["CriticalThreshold"]) / 100,
                                  confidence_threshold=int(self.opts["ConfidenceThreshold"]) / 100)
        self.tb = open_if_exists(self.opts["SyzygyPath"])
        self.evaluator = TablebaseEvaluator(ev, self.tb) if self.tb else ev
        self.book = Book.load(self.opts["Book"]) if self.opts["OwnBook"] and os.path.exists(self.opts["Book"]) else None
        self.mcts = MCTS(self.evaluator, batch=int(self.opts["Batch"]))
        self.mcts.search(chess.Board(), 64, adaptive=False)  # échauffement (compilation GPU)
        self.mcts.root = None
        self.loaded = True

    # ------------------------------------------------------------ temps
    def budget(self, args: dict) -> tuple[float | None, int]:
        """Renvoie (secondes pour ce coup, simulations max)."""
        overhead = int(self.opts["MoveOverhead"]) / 1000
        if self.opts["MaxSims"]:
            return None, int(self.opts["MaxSims"])
        if "nodes" in args:
            return None, int(args["nodes"])
        if "movetime" in args:
            t = max(0.05, int(args["movetime"]) / 1000 - overhead)
        elif "infinite" in args:
            return None, 10**9
        else:
            us = "wtime" if self.board.turn == chess.WHITE else "btime"
            inc = "winc" if self.board.turn == chess.WHITE else "binc"
            left = int(args.get(us, 60000)) / 1000
            increment = int(args.get(inc, 0)) / 1000
            moves_to_go = int(args.get("movestogo", 30))
            t = left / max(moves_to_go, 10) + 0.8 * increment
            t = max(0.05, min(t, left * 0.3) - overhead)
        return t, max(32, int(self.rate * t))

    # ------------------------------------------------------------ recherche
    def think(self, args: dict):
        # le mode sans gradient de torch est propre à chaque thread : on le remet ici
        with torch.inference_mode():
            self._think(args)

    def _think(self, args: dict):
        self.load()
        board = self.board.copy()
        t0 = time.perf_counter()
        move = self.book.move(board) if self.book else None
        source = "du livre"
        if move is None and self.tb is not None:
            move = self.tb.best_move(board)
            source = "des tables"
        if move is None:
            seconds, sims = self.budget(args)
            deadline = t0 + seconds if seconds is not None else None
            last = [0.0]

            def info(root, n):
                now = time.perf_counter()
                if now - last[0] < 0.5:
                    return
                last[0] = now
                best, child = max(root.children.items(), key=lambda kv: kv[1].N)
                cp = value_to_cp(child.q()) if child.N else 0
                nps = int(n / max(now - t0, 1e-6))
                self.send(f"info depth {int(math.log2(max(n, 2)))} nodes {n} nps {nps} score cp {cp} time {int((now - t0) * 1000)} pv {best.uci()}")

            r = self.mcts.search(board, max_sims=sims, adaptive=True, deadline=deadline, stop=self.stop_flag.is_set, on_batch=info)
            move = r.move
            dt = time.perf_counter() - t0
            if r.sims > 64 and dt > 0.05:
                self.rate = 0.7 * self.rate + 0.3 * r.sims / dt
            child = self.mcts.root.children.get(move)
            cp = value_to_cp(child.q()) if child is not None and child.N else 0
            self.send(f"info nodes {r.sims} nps {int(r.sims / max(dt, 1e-6))} score cp {cp} time {int(dt * 1000)} pv {move.uci()}")
        else:
            self.send(f"info string coup {source}")
        self.send(f"bestmove {move.uci()}")

    # ------------------------------------------------------------ protocole
    def set_position(self, tokens: list[str]):
        if tokens[0] == "startpos":
            board, rest = chess.Board(), tokens[1:]
        else:
            fen_end = tokens.index("moves") if "moves" in tokens else len(tokens)
            board, rest = chess.Board(" ".join(tokens[1:fen_end])), tokens[fen_end:]
        if rest and rest[0] == "moves":
            for uci in rest[1:]:
                board.push_uci(uci)
        # réutilise l'arbre si la nouvelle position prolonge l'ancienne
        if self.loaded and self.mcts.root is not None and len(board.move_stack) >= len(self.board.move_stack) \
                and board.move_stack[:len(self.board.move_stack)] == self.board.move_stack:
            replay = self.board.copy()
            for m in board.move_stack[len(self.board.move_stack):]:
                replay.push(m)
                self.mcts.advance(m, replay)
        elif self.loaded:
            self.mcts.root = None
        self.board = board

    def handle(self, line: str) -> bool:
        tokens = line.split()
        if not tokens:
            return True
        cmd = tokens[0]
        if cmd == "uci":
            self.send(f"id name {NAME}")
            self.send("id author Tymon Jasiukiewicz & Claude")
            for k, v in default_options().items():
                if isinstance(v, bool):
                    self.send(f"option name {k} type check default {str(v).lower()}")
                elif isinstance(v, int):
                    self.send(f"option name {k} type spin default {v} min 0 max 1000000")
                else:
                    self.send(f"option name {k} type string default {v}")
            self.send("uciok")
        elif cmd == "isready":
            with torch.inference_mode():
                self.load()
            self.send("readyok")
        elif cmd == "setoption" and "name" in tokens:
            i = tokens.index("name")
            j = tokens.index("value") if "value" in tokens else len(tokens)
            name, value = " ".join(tokens[i + 1:j]), " ".join(tokens[j + 1:])
            if name in self.opts:
                old = self.opts[name]
                self.opts[name] = (value.lower() == "true") if isinstance(old, bool) else int(value) if isinstance(old, int) else value
                self.loaded = False
        elif cmd == "ucinewgame":
            if self.loaded:
                if hasattr(self.mcts, "clear"):
                    self.mcts.clear()
                self.mcts.root = None
            self.board = chess.Board()
        elif cmd == "position":
            self.set_position(tokens[1:])
        elif cmd == "go":
            args, k = {}, 1
            while k < len(tokens):
                if tokens[k] == "infinite":
                    args["infinite"] = True
                    k += 1
                else:
                    args[tokens[k]] = tokens[k + 1] if k + 1 < len(tokens) else "0"
                    k += 2
            self.stop_flag.clear()
            self.thread = threading.Thread(target=self.think, args=(args,), daemon=True)
            self.thread.start()
        elif cmd == "stop":
            self.stop_flag.set()
            if self.thread:
                self.thread.join()
        elif cmd == "quit":
            self.stop_flag.set()
            return False
        return True


def main():
    engine = Engine()
    for line in sys.stdin:
        if not engine.handle(line.strip()):
            break


if __name__ == "__main__":
    main()
