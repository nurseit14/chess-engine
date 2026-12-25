"""What the board page asks for: the position after some moves, or a move to play."""
import threading

import book
import evaluate
from board import SQUARES, Board, move_name, square_name
from search import Engine, mate_in

# name -> (seconds to think, how many moves ahead to look at most)
LEVELS = {"easy": (2, 1), "medium": (3, 3), "hard": (3, 64), "hardest": (10, 64)}

engines = {}  # one per brain, because each remembers its own scores
engine_lock = threading.Lock()  # one search at a time


def replay(names):
    board, sans = Board(), []
    for name in names:
        move = board.parse_move(name)
        sans.append(board.san(move))
        board.make(move)
    return board, sans


def describe(names):
    board, sans = replay(names)
    result = board.result()
    return {
        "pieces": {square_name(s): board.squares[s] for s in SQUARES
                   if board.squares[s] != "."},
        "white": board.white,
        "check": square_name(board.kings["K" if board.white else "k"])
                 if board.in_check() else None,
        "legal": [] if result else [move_name(m) for m in board.legal_moves()],
        "result": result, "sans": sans, "fen": board.fen(),
    }


def think(names, level, brain):
    board, _ = replay(names)
    known = book.choose(board)
    if known:
        return {"move": move_name(known[0]), "book": known[1]}
    seconds, depth = LEVELS[level]
    with engine_lock:
        evaluate.use(brain)
        board, _ = replay(names)
        best = engines.setdefault(brain, Engine()).search(board, seconds, depth)
    sign = 1 if board.white else -1
    mate = mate_in(best["score"])
    line = []
    for move in best["line"]:
        line.append(board.san(move))
        board.make(move)
    return {"move": move_name(best["move"]), "score": best["score"] * sign,
            "mate": mate and mate * sign, "depth": best["depth"],
            "nodes": best["nodes"], "seconds": best["seconds"], "line": line}
