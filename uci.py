"""UCI, the text protocol chess programs speak.

It lets you load the engine into a chess app (Cute Chess, En Croissant, Arena...)
or connect it to a Lichess bot account. The app starts this file and talks to it.
"""
import book
import evaluate
from board import Board, move_name
from search import Engine, line_text, mate_in


def report(info):
    mate = mate_in(info["score"])
    score = "cp %d" % info["score"] if mate is None else "mate %d" % mate
    speed = int(info["nodes"] / max(info["seconds"], 0.001))
    print("info depth %d score %s nodes %d nps %d time %d pv %s" % (
        info["depth"], score, info["nodes"], speed, info["seconds"] * 1000,
        line_text(info["line"])), flush=True)


def read_position(words):
    moves = []
    if "moves" in words:
        at = words.index("moves")
        words, moves = words[:at], words[at + 1:]
    board = Board(" ".join(words[1:])) if words[0] == "fen" else Board()
    for name in moves:
        board.make(board.parse_move(name))
    return board


def limits(words, white):
    """Turn a 'go' command into (seconds, max depth)."""
    given = {k: int(v) for k, v in zip(words, words[1:]) if v.lstrip("-").isdigit()}
    if "depth" in given:
        return 1e9, given["depth"]
    if "movetime" in given:
        return max(given["movetime"] - 50, 20) / 1000, 64
    left = given.get("wtime" if white else "btime")
    if left is None:
        return 5.0, 64
    extra = given.get("winc" if white else "binc", 0)
    turns = given.get("movestogo", 30)
    return max(min(left / (turns + 1) + extra * 0.8, left * 0.5 - 50), 20) / 1000, 64


def main():
    board, engine, use_book = Board(), Engine(), True
    while True:
        try:
            words = input().split()
        except EOFError:
            return
        command, rest = (words[0], words[1:]) if words else ("", [])
        if command == "uci":
            print("id name First Engine\nid author Nurseiit")
            print("option name Brain type combo default handwritten "
                  + " ".join("var " + b for b in evaluate.BRAINS))
            print("option name OwnBook type check default true")
            print("uciok", flush=True)
        elif command == "setoption" and rest[:3:2] == ["name", "value"]:
            if rest[1] == "Brain" and rest[3] in evaluate.BRAINS:
                evaluate.use(rest[3])
                board, engine = Board(), Engine()
            elif rest[1] == "OwnBook":
                use_book = rest[3] == "true"
        elif command == "isready":
            print("readyok", flush=True)
        elif command == "ucinewgame":
            board, engine = Board(), Engine()
        elif command == "position" and rest:
            board = read_position(rest)
        elif command == "go":
            seconds, depth = limits(rest, board.white)
            known = book.choose(board) if use_book else None
            if known:
                print("bestmove", move_name(known[0]), flush=True)
            elif board.legal_moves():
                best = engine.search(board, seconds, depth, report)
                print("bestmove", move_name(best["move"]), flush=True)
            else:
                print("bestmove 0000", flush=True)
        elif command == "quit":
            return


if __name__ == "__main__":
    main()
