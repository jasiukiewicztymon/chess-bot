"""Tests de Flair. Lancer avec :  python -m pytest -q"""
import json
import random
from pathlib import Path

import chess
import numpy as np
import pytest

from flair.encode import N_POLICY, board_planes, legal_moves_and_indices, mirror_files_index, move_index
from flair.evaluator import CascadeEvaluator, Eval, NetEvaluator
from flair.kev_format import EVAL_LEVELS, build_request, row_to_record, white_level
from flair.mcts import MCTS

ROOT = Path(__file__).resolve().parents[1]
SMALL = ROOT / "models/flair/flair-small.pt"
BIG = ROOT / "models/flair/flair-big.pt"


def random_boards(n=300, seed=0):
    rng = random.Random(seed)
    for _ in range(n):
        b = chess.Board()
        for _ in range(rng.randint(0, 80)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        yield b


# ---------- encodage ----------

def test_move_indices_are_unique_and_in_range():
    for b in random_boards():
        _, idx = legal_moves_and_indices(b)
        assert len(set(idx.tolist())) == len(idx), b.fen()
        assert idx.min(initial=0) >= 0 and idx.max(initial=0) < N_POLICY


def test_underpromotions_are_distinct():
    b = chess.Board("1n6/2P5/8/8/8/8/8/k6K w - - 0 1")  # pion c7 : avance ou prend en b8, 4 promotions chacune
    _, idx = legal_moves_and_indices(b)
    assert len(set(idx.tolist())) == len(idx)


def test_mirror_index_matches_mirrored_move():
    for b in random_boards(200, seed=1):
        flip = b.turn == chess.BLACK
        for m in b.legal_moves:
            mm = chess.Move(chess.square(7 - chess.square_file(m.from_square), chess.square_rank(m.from_square)),
                            chess.square(7 - chess.square_file(m.to_square), chess.square_rank(m.to_square)), m.promotion)
            assert mirror_files_index(np.array([move_index(m, flip)]))[0] == move_index(mm, flip)


def test_planes_are_side_to_move_relative():
    white = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
    black = chess.Board("4k3/4p3/8/8/8/8/8/4K3 b - - 0 1")  # même position, couleurs inversées
    assert np.array_equal(board_planes(white), board_planes(black))


# ---------- format Kev ----------

def test_kev_request_options_are_all_legal_moves():
    for b in random_boards(50, seed=2):
        if b.is_game_over():
            continue
        req, san_to_move = build_request(b)
        assert set(req["questions"]["move"]["criteria"]) == set(san_to_move)
        assert set(san_to_move.values()) == set(b.legal_moves)
        assert req["questions"]["evaluation"]["criteria"] == EVAL_LEVELS


def test_kev_records_have_valid_labels():
    path = ROOT / "data/kev-modal/development.jsonl.gz"
    import gzip
    with gzip.open(path, "rt") as f:
        for i, line in enumerate(f):
            if i == 200:
                break
            q = json.loads(line)["questions"]
            assert q["move"]["label"] in q["move"]["criteria"]
            assert 0 <= q["evaluation"]["label"] < len(EVAL_LEVELS)
            assert isinstance(q["critical"]["label"], bool)


def test_white_level_flips_for_black():
    row = {"wdl": [0.9, 0.1, 0.0]}
    assert white_level(row, chess.Board()) == 4
    assert white_level(row, chess.Board("4k3/8/8/8/8/8/8/4K3 b - - 0 1")) == 0


def test_row_to_record_replays_history():
    b = chess.Board()
    moves = ["e2e4", "e7e5", "g1f3", "b8c6"]
    for m in moves:
        b.push_uci(m)
    rec = row_to_record({"fen": b.fen(), "history": moves, "best": "f1b5", "wdl": [0.2, 0.7, 0.1], "only_move": 0})
    assert rec["questions"]["move"]["label"] == "Bb5"
    assert rec["state"]["recent_moves"].startswith("1. e4")


# ---------- recherche ----------

@pytest.fixture(scope="module")
def small():
    return NetEvaluator(str(SMALL))


@pytest.mark.parametrize("fen,best", [
    ("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "d1d8"),                                  # mat du couloir
    ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7"),    # coup du berger
])
def test_mcts_finds_mate_in_one(small, fen, best):
    assert MCTS(small).search(chess.Board(fen), max_sims=200).move.uci() == best


def test_mcts_refuses_finished_game(small):
    mated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/5PPq/8/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    with pytest.raises(ValueError):
        MCTS(small).search(mated)


def test_evaluator_handles_checkmate(small):
    mated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/5PPq/8/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    e = small.evaluate([mated])[0]
    assert e.moves == [] and e.value == -1.0


def test_adaptive_search_never_uses_more_than_fixed_budget_in_calm_positions(small):
    b = chess.Board()
    r = MCTS(small).search(b, max_sims=128, adaptive=True)
    assert r.sims <= 128 * (2 if r.critical > 0.5 else 1)


def test_tree_reuse_keeps_visits(small):
    b = chess.Board()
    m = MCTS(small)
    r = m.search(b, max_sims=64, adaptive=False)
    child_visits = m.root.children[r.move].N
    b.push(r.move)
    m.advance(r.move, b)
    assert m.root.N == child_visits > 0


# ---------- cascade ----------

class Counting:
    def __init__(self, inner):
        self.inner, self.calls = inner, 0

    def evaluate(self, boards):
        self.calls += len(boards)
        return self.inner.evaluate(boards)


def test_cascade_only_escalates_uncertain_positions(small):
    strong = Counting(NetEvaluator(str(BIG)))
    cascade = CascadeEvaluator(small, strong, critical_threshold=2.0, confidence_threshold=0.0)  # jamais d'escalade
    cascade.evaluate(list(random_boards(20, seed=3)))
    assert strong.calls == 0
    cascade = CascadeEvaluator(small, strong, critical_threshold=-1.0)  # toujours
    boards = [b for b in random_boards(20, seed=4) if not b.is_game_over()]
    cascade.evaluate(boards)
    assert strong.calls == len(boards)


# ---------- format compact ----------

def test_packed_planes_match_board_planes():
    from flair import pack
    from flair.encode import board_planes
    boards = [b for b in random_boards(300, seed=5) if not b.is_game_over()]
    rows = [pack.pack_row({"fen": b.fen(), "best": next(iter(b.legal_moves)).uci(), "wdl": [0.3, 0.4, 0.3],
                           "only_move": 0, "king_danger": 1}) for b in boards]
    x = pack.decode_planes(np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]))
    for b, r, xi in zip(boards, rows, x):
        assert np.array_equal(xi, board_planes(b)), b.fen()
        _, idx = legal_moves_and_indices(b)
        assert np.array_equal(np.sort(r[5]), np.sort(idx))


def test_pack_file_roundtrip(tmp_path):
    from flair import pack
    data = pack.pack_file(str(ROOT / "data/positions_a.jsonl.gz"), workers=2)
    assert len(data["policy"]) == 24000
    off = data["legal_off"]
    assert off[-1] == len(data["legal"])
    # le meilleur coup fait toujours partie des coups légaux
    for i in range(0, 24000, 997):
        assert data["policy"][i] in data["legal"][off[i]:off[i + 1]]
    pack.save(data, str(tmp_path / "p"))
    back = pack.load(str(tmp_path / "p"))
    assert all(np.array_equal(back[k], data[k]) for k in pack.FIELDS)


# ---------- Elo ----------

def test_elo_estimate_recovers_rating():
    from flair.elo import estimate, expected
    true = 1500
    matches = [(opp, round(200 * expected(true, opp)), 0, 200 - round(200 * expected(true, opp))) for opp in (1320, 1600, 1900)]
    elo, lo, hi = estimate(matches)
    assert abs(elo - true) <= 10 and lo < true < hi


def test_elo_interval_shrinks_with_more_games():
    from flair.elo import estimate
    _, lo10, hi10 = estimate([(1320, 5, 0, 5)])
    _, lo100, hi100 = estimate([(1320, 50, 0, 50)])
    assert (hi100 - lo100) < (hi10 - lo10) / 2


# ---------- livre d'ouvertures et tables de finales ----------

def test_opening_moves_parses_pgn_with_comments():
    from flair.book import opening_moves
    text = "1. e4 { [%clk 0:03:00] } 1... c5 (1... e5 2. Nf3) 2. Nf3 $1 d6 3. d4 cxd4 4. Nxd4 Nf6 1-0"
    out = opening_moves("1-0", text, max_ply=20)
    assert [u for _, u, _ in out] == ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6"]
    assert [p for _, _, p in out][:2] == [1.0, 0.0]
    assert opening_moves("*", text) == []


def test_book_picks_only_solid_popular_moves():
    from flair.book import Book
    b = chess.Board()
    key = Book.key(b)
    book = Book({key: [["e2e4", 500, 0.54], ["d2d4", 400, 0.55], ["g2g4", 60, 0.38], ["a2a3", 5, 0.6]]}, seed=1)
    picks = {book.move(chess.Board()).uci() for _ in range(200)}
    assert picks == {"e2e4", "d2d4"}  # g4 trop mauvais, a3 trop rare
    b.push_uci("e2e4")
    assert book.move(b) is None  # position absente du livre


def test_tablebase_best_move_wins_kqk(tmp_path):
    from flair.tablebase import open_if_exists
    tb = open_if_exists("/tmp/syzygy")
    if tb is None:
        pytest.skip("tables Syzygy absentes (/tmp/syzygy)")
    b = chess.Board("8/8/8/8/8/2k5/8/KQ6 w - - 0 1")
    assert tb.value(b) == 1.0
    for _ in range(60):
        if b.is_game_over():
            break
        b.push(tb.best_move(b))
        if not b.is_game_over():
            b.push(next(iter(b.legal_moves)))
    assert b.is_checkmate()


# ---------- experts ----------

def test_packed_threat_planes_match_threat_planes():
    from flair import pack
    from flair.encode import board_planes, threat_planes
    boards = [b for b in random_boards(150, seed=7) if not b.is_game_over()]
    rows = [pack.pack_row({"fen": b.fen(), "best": next(iter(b.legal_moves)).uci(), "wdl": [0.3, 0.4, 0.3],
                           "only_move": 0, "king_danger": 0}) for b in boards]
    x = pack.decode_planes(np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]), np.stack([r[6] for r in rows]))
    assert x.shape[1] == 25
    for b, xi in zip(boards, x):
        assert np.array_equal(xi, np.concatenate([board_planes(b), threat_planes(b)])), b.fen()


def test_threat_expert_sees_mate_threat():
    from flair.encode import threat_squares
    # Noirs au trait ; les Blancs menacent Dxf7#
    b = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3")
    t = threat_squares(b)
    assert t[4] == chess.BB_H5 and t[5] == chess.BB_F7
    assert t[3] & chess.BB_H5  # la dame blanche est en prise (attaquée par le cavalier f6)


def test_phase_buckets_pick_the_right_output():
    import torch
    from flair.model import FlairNet
    net = FlairNet(1, 8, threat=True, buckets=4).eval()
    x = torch.zeros(2, 25, 8, 8)
    x[0, 0, 1, :] = 1; x[0, 6, 6, :] = 1   # 16 pions
    x[0, 5, 0, 4] = 1; x[0, 11, 7, 4] = 1  # + 2 rois ; la 2e position est vide
    with torch.no_grad():
        p, v, a = net(x)
    assert p.shape == (2, 4168) and v.shape == (2, 3) and a.shape == (2, 2)


def test_train_with_experts(tmp_path):
    import subprocess, sys
    from flair import pack
    data = pack.pack_file(str(ROOT / "data/positions_a.jsonl.gz"), workers=2)
    small = {k: (v[:3001] if k == "legal_off" else v[:data["legal_off"][3000]] if k == "legal" else v[:3000]) for k, v in data.items()}
    pack.save(small, str(tmp_path / "p"))
    out = tmp_path / "m.pt"
    r = subprocess.run([sys.executable, "-m", "flair.train", "--data", str(tmp_path / "p"), "--out", str(out), "--blocks", "1",
                        "--channels", "8", "--epochs", "1", "--device", "cpu", "--threat", "--buckets", "4"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    ev = NetEvaluator(str(out))
    e = ev.evaluate([chess.Board()])[0]
    assert len(e.moves) == 20 and abs(e.priors.sum() - 1) < 1e-5


def test_uci_engine_answers_with_a_legal_move():
    import io
    import time

    import chess

    from flair.uci import Engine

    out = io.StringIO()
    e = Engine(out=out)
    e.opts["StrongNet"] = ""
    e.opts["OwnBook"] = False
    e.opts["SyzygyPath"] = "/nonexistent"
    e.opts["Batch"] = 8
    for line in ["uci", "isready", "position startpos moves e2e4 e7e5 g1f3", "go nodes 64"]:
        e.handle(line)
    e.thread.join(timeout=60)
    lines = out.getvalue().splitlines()
    assert "uciok" in lines and "readyok" in lines
    best = [l for l in lines if l.startswith("bestmove")][-1].split()[1]
    board = chess.Board()
    for m in ["e2e4", "e7e5", "g1f3"]:
        board.push_uci(m)
    assert chess.Move.from_uci(best) in board.legal_moves


def _random_boards(n=300, seed=1):
    import random

    import chess

    rng = random.Random(seed)
    out = []
    for _ in range(n):
        b = chess.Board()
        for _ in range(rng.randrange(0, 80)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        out.append(b)
    return out


def test_rust_encoding_matches_python():
    import numpy as np
    import pytest

    flair_core = pytest.importorskip("flair_core")
    from flair.encode import board_planes, legal_moves_and_indices

    for b in _random_boards():
        moves = [m.uci() for m in b.move_stack]
        start = b.root().fen()
        assert np.array_equal(flair_core.encode(start, moves), board_planes(b)), b.fen()
        py = {m.uci(): int(i) for m, i in zip(*legal_moves_and_indices(b))}
        assert dict(flair_core.legal_indices(start, moves)) == py, b.fen()


def test_rust_search_finds_mate_and_plays_legal_moves():
    import pytest

    pytest.importorskip("flair_core")
    import chess

    from flair.evaluator import NetEvaluator
    from flair.fast import FastMCTS

    m = FastMCTS(NetEvaluator("models/flair/flair-small-v3.pt"), batch=16)
    b = chess.Board()
    for u in ["e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6"]:
        b.push_uci(u)
    assert m.search(b, 200).move == chess.Move.from_uci("h5f7")
    for b in _random_boards(20, seed=2):
        if b.is_game_over():
            continue
        r = m.search(b, 64)
        assert r.move in b.legal_moves
