"""Check that the engine still works:  python tests.py

Run this after every change. If "perft" fails, the rules are broken.
"""
import random
import unittest

import book
import evaluate as brains
from board import START, Board, move_name
from evaluate import evaluate
from search import Engine, mate_in


def perft(board, depth):
    """Count all positions reachable in `depth` moves. The right answers are known."""
    if depth == 0:
        return 1
    count = 0
    for move in board.pseudo_moves():
        if board.make(move):
            count += perft(board, depth - 1)
            board.undo()
    return count


class Rules(unittest.TestCase):
    def test_perft(self):
        for fen, depth, expected in [
            (START, 3, 8902),
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238),
            ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 3, 9467),
            ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379),
        ]:
            with self.subTest(fen):
                self.assertEqual(perft(Board(fen), depth), expected)

    def test_running_totals_match_a_fresh_board(self):
        rng = random.Random(1)
        for _ in range(15):
            board = Board()
            while len(board.history) < 150 and board.legal_moves():
                board.make(rng.choice(board.legal_moves()))
                fresh = Board(board.fen())
                self.assertEqual(board.hash, fresh.hash)
                self.assertEqual(evaluate(board), evaluate(fresh))
            while board.history:
                board.undo()
            self.assertEqual(board.fen(), START)

    def test_results(self):
        for fen, word in [
            ("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3", "Black wins"),
            ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "stalemate"),
            ("7k/8/6K1/8/8/8/8/5B2 b - - 0 1", "material"),
            ("7k/8/6K1/8/8/8/8/5R2 b - - 100 90", "fifty"),
        ]:
            self.assertIn(word, Board(fen).result())
        board = Board()
        for name in "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8".split():
            self.assertIsNone(board.result())
            board.make(board.parse_move(name))
        self.assertIn("repetition", board.result())


class Thinking(unittest.TestCase):
    def best(self, fen, depth):
        return Engine().search(Board(fen), 60, depth)

    def test_finds_mate(self):
        for fen, move, moves in [
            ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "a1a8", 1),
            ("kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1", "a1a6", 2),
            ("r1bq2rk/pp3pbp/2p1p1pQ/7P/3P4/2PB1N2/PP3PPR/2KR4 w - - 0 1", "h6h7", 2),
        ]:
            best = self.best(fen, 5)
            self.assertEqual(move_name(best["move"]), move)
            self.assertEqual(mate_in(best["score"]), moves)

    def test_wins_a_piece(self):
        # The knight forks king and queen.
        best = self.best("3q3k/8/8/4N3/8/8/8/4K3 w - - 0 1", 3)
        self.assertEqual(move_name(best["move"]), "e5f7")


class Book(unittest.TestCase):
    def test_book(self):
        firsts, rng = set(), random.Random(3)
        after_e4 = Board()
        after_e4.make(after_e4.parse_move("e2e4"))
        for _ in range(200):  # reading the book also checks that every line is legal
            firsts.add(move_name(book.choose(after_e4, rng)[0]))
        self.assertGreaterEqual(len(firsts), 5)
        self.assertIsNone(book.choose(Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")))


class Brains(unittest.TestCase):
    def tearDown(self):
        brains.use("handwritten")

    def test_learned_brains(self):
        for brain in ("tuned", "network"):
            with self.subTest(brain):
                try:
                    brains.use(brain)
                except (OSError, ImportError) as error:
                    self.skipTest("%s is not available: %s" % (brain, error))
                rng, board = random.Random(2), Board()
                while len(board.history) < 100 and board.legal_moves():
                    board.make(rng.choice(board.legal_moves()))
                    self.assertEqual(evaluate(board), evaluate(Board(board.fen())))
                # A queen up is good, whichever side you look from.
                up = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR %s KQkq - 0 1"
                self.assertGreater(evaluate(Board(up % "w")), 300)
                self.assertLess(evaluate(Board(up % "b")), -300)
                best = Engine().search(Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"), 60, 3)
                self.assertEqual(move_name(best["move"]), "a1a8")


if __name__ == "__main__":
    unittest.main()
