"""The opening book: known good first moves, picked with some luck.

Without it the engine plays the same opening every time, because the same search
always finds the same move. The lines are in openings.txt.
"""
import random
from pathlib import Path

from board import Board, move_name

_book = {}  # position hash -> {move name: [(opening name, White's score), ...]}


def _read():
    for line in Path(__file__).with_name("openings.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, score, moves = (part.strip() for part in line.split("|"))
        board = Board()
        for move in moves.split():
            _book.setdefault(board.hash, {}).setdefault(move, []).append((name, float(score)))
            board.make(board.parse_move(move))


def weight(score, white):
    """How keen we are on an opening. Bad results make it rare, never impossible."""
    ours = score if white else 100 - score
    return max(ours - 30, 2)


def choose(board, rng=random):
    """Return (move, opening name), or None when we are out of the book."""
    if not _book:
        _read()
    options = [(move, name, weight(score, board.white))
               for move, lines in _book.get(board.hash, {}).items()
               for name, score in lines]
    if not options:
        return None
    name_of_move, opening, _ = rng.choices(options, [w for _, _, w in options])[0]
    move = next((m for m in board.legal_moves() if move_name(m) == name_of_move), None)
    return move and (move, opening)
