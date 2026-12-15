"""MCTS façon AlphaZero (PUCT), avec trois économies de calcul :

1. Lots (virtual loss) : on collecte plusieurs feuilles avant d'appeler le modèle.
   Indispensable pour Kev, dont chaque appel coûte cher.
2. Réutilisation de l'arbre : après un coup, on garde la branche déjà calculée.
3. Recherche adaptative : on s'arrête dès que le choix ne peut plus changer,
   et on joue vite quand le coup est évident et la position calme. Le temps
   économisé peut être réinvesti dans les positions critiques.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import chess
import numpy as np


class Node:
    __slots__ = ("prior", "N", "W", "children", "value", "critical", "expanded", "mate")

    def __init__(self, prior: float):
        self.prior = prior
        self.N = 0
        self.W = 0.0  # du point de vue du joueur qui a joué le coup menant ici
        self.children: dict[chess.Move, Node] = {}
        self.value = 0.0  # estimation du modèle pour le camp qui joue dans ce nœud
        self.critical = 0.0
        self.expanded = False
        self.mate = None  # coup qui mate tout de suite depuis ce nœud, s'il existe

    def q(self) -> float:
        return self.W / self.N if self.N else 0.0


@dataclass
class SearchResult:
    move: chess.Move
    sims: int
    root_value: float
    critical: float
    visits: dict = field(default_factory=dict)
    stopped_early: bool = False


def _terminal_value(board: chess.Board):
    if board.is_checkmate():
        return -1.0
    if board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100 or board.is_repetition(2):
        return 0.0
    return None


class MCTS:
    def __init__(self, evaluator, c_puct: float = 1.8, fpu_reduction: float = 0.25, batch: int = 8):
        self.ev = evaluator
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.batch = batch
        self.root: Node | None = None
        self.root_key = None

    # ---------- arbre ----------
    def _expand(self, node: Node, e, board: chess.Board) -> None:
        node.children = {m: Node(float(p)) for m, p in zip(e.moves, e.priors)}
        node.value, node.critical, node.expanded = e.value, e.critical, True
        node.mate = find_mate_in_one(board)
        if node.mate is not None:
            node.value = 1.0  # le camp qui joue gagne : inutile de demander au réseau

    def _select_child(self, node: Node):
        if node.mate is not None:  # un mat en 1 se joue toujours
            return node.mate, node.children[node.mate]
        sqrt_n = math.sqrt(max(1, node.N))
        fpu = node.value - self.fpu_reduction  # valeur supposée d'un coup jamais exploré
        best, best_score = None, -1e9
        for move, child in node.children.items():
            q = child.q() if child.N else fpu
            score = q + self.c_puct * child.prior * sqrt_n / (1 + child.N)
            if score > best_score:
                best, best_score = (move, child), score
        return best

    def advance(self, move: chess.Move, board_after: chess.Board) -> None:
        """Réutilise la branche du coup joué (le nôtre ou celui de l'adversaire)."""
        if self.root is not None and move in self.root.children and self.root.children[move].expanded:
            self.root = self.root.children[move]
            self.root_key = board_after._transposition_key()
        else:
            self.root, self.root_key = None, None

    # ---------- recherche ----------
    def search(self, board: chess.Board, max_sims: int = 200, adaptive: bool = True, min_sims: int = 16,
               easy_share: float = 0.92, critical_bonus: float = 2.0, deadline: float | None = None,
               stop=None, on_batch=None) -> SearchResult:
        """deadline : heure (time.perf_counter) à ne pas dépasser ; stop : fonction qui renvoie True pour arrêter ;
        on_batch(root, sims) : appelée après chaque lot (pour afficher la progression)."""
        if board.is_game_over():
            raise ValueError("la partie est terminée dans cette position : aucun coup à chercher")
        if self.root is None or self.root_key != board._transposition_key():
            self.root, self.root_key = Node(1.0), board._transposition_key()
        root = self.root
        if not root.expanded:
            self._expand(root, self.ev.evaluate([board])[0], board)
        if root.mate is not None:
            return SearchResult(root.mate, 0, 1.0, root.critical, {root.mate.uci(): 1}, True)
        if len(root.children) == 1:  # coup forcé : rien à calculer
            m = next(iter(root.children))
            return SearchResult(m, 0, root.value, root.critical, {m.uci(): 1}, True)

        # budget adaptatif : plus de calcul si la position est critique
        budget = max_sims
        if adaptive and root.critical > 0.5:
            budget = int(max_sims * critical_bonus)
        sims, stopped_early = 0, False
        while sims < budget:
            leaves = []
            for _ in range(min(self.batch, budget - sims)):
                b = board.copy(stack=8)
                node, path = root, [root]
                while node.expanded and node.children:
                    move, node = self._select_child(node)
                    b.push(move)
                    path.append(node)
                    if _terminal_value(b) is not None:
                        break
                for n in path:  # virtual loss : décourage les autres simulations du lot de prendre le même chemin
                    n.N += 1
                    n.W -= 1.0
                leaves.append((b, node, path))
                sims += 1
            todo = [(b, node, path) for b, node, path in leaves if _terminal_value(b) is None and not node.expanded]
            boards_by_node = {id(node): b for b, node, _ in todo}
            evals = self.ev.evaluate([b for b, _, _ in todo]) if todo else []
            emap = {id(node): e for (b, node, path), e in zip(todo, evals)}
            for b, node, path in leaves:
                tv = _terminal_value(b)
                if tv is not None:
                    v = tv
                elif id(node) in emap:
                    if not node.expanded:
                        self._expand(node, emap[id(node)], boards_by_node[id(node)])
                    v = node.value
                else:
                    v = node.value
                # rétropropagation, en annulant la virtual loss ; le signe alterne à chaque coup
                sign = -1.0
                for n in reversed(path):
                    n.W += 1.0 + sign * v
                    sign = -sign
            if on_batch is not None:
                on_batch(root, sims)
            if (deadline is not None and time.perf_counter() >= deadline) or (stop is not None and stop()):
                break
            if adaptive and sims >= min_sims:
                visits = sorted((c.N for c in root.children.values()), reverse=True)
                top, second = visits[0], (visits[1] if len(visits) > 1 else 0)
                remaining = budget - sims
                if top - second > remaining:  # le 2e coup ne peut plus rattraper le 1er
                    stopped_early = True
                    break
                if root.critical < 0.3 and top / max(1, sum(visits)) >= easy_share and sims >= 2 * min_sims:
                    stopped_early = True  # coup évident dans une position calme
                    break

        best_move, best_child = max(root.children.items(), key=lambda kv: kv[1].N)
        return SearchResult(best_move, sims, root.value, root.critical,
                            {m.uci(): c.N for m, c in root.children.items() if c.N}, stopped_early)


def find_mate_in_one(board: chess.Board):
    """Le coup qui mate immédiatement, s'il existe. Ne teste que les échecs : c'est rapide."""
    for move in board.legal_moves:
        if board.gives_check(move):
            board.push(move)
            mate = board.is_checkmate()
            board.pop()
            if mate:
                return move
    return None


def policy_move(evaluator, board: chess.Board) -> chess.Move:
    """Jouer sans aucune recherche : le coup préféré du réseau (pur « flair »)."""
    e = evaluator.evaluate([board])[0]
    return e.moves[int(np.argmax(e.priors))]
