"""Vérifie un fichier PGN de match : coups légaux, façon dont les parties se terminent, longueur.

  python -m flair.check_games results/elo/flair-uci-rust-1s.pgn
"""
import collections
import sys

import chess
import chess.pgn


def main():
    path = sys.argv[1]
    endings, lengths, illegal, n = collections.Counter(), [], 0, 0
    with open(path) as f:
        while (game := chess.pgn.read_game(f)) is not None:
            n += 1
            if game.errors:
                illegal += 1
                print(f"partie {n} : coup illisible ou illégal -> {game.errors[0]}")
            board = game.board()
            for move in game.mainline_moves():
                if move not in board.legal_moves:
                    illegal += 1
                    print(f"partie {n} : coup illégal {move.uci()} dans {board.fen()}")
                    break
                board.push(move)
            o = board.outcome(claim_draw=True)
            flair_white = game.headers.get("White") == "Flair"
            res = game.headers.get("Result")
            who = "Flair" if (res == "1-0") == flair_white and res != "1/2-1/2" else "Stockfish"
            kind = o.termination.name.lower() if o else "limite de coups"
            endings[(("nulle" if res == "1/2-1/2" else f"victoire {who}"), kind)] += 1
            lengths.append(board.ply())
    print(f"{n} parties · coups illégaux : {illegal} · longueur moyenne : {sum(lengths) / max(1, n) / 2:.0f} coups")
    for (res, kind), c in endings.most_common():
        print(f"  {res:<20} par {kind:<22} {c}")


if __name__ == "__main__":
    main()
