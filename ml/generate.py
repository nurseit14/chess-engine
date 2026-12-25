"""Step 0, collect data:  python ml/generate.py positions.csv 300 4 0

Plays games (300 seconds, 4 processes, first seed 0 here). To collect more later,
use a first seed you haven't used (each process takes one), or you will get the
same games again. Asks Stockfish to score every position on the way. Each line of the result is: game number, score, position.
The score is in centipawns from White's side. Stockfish must be installed.
"""
import multiprocessing
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from board import Board  # noqa: E402

STOCKFISH = shutil.which("stockfish") or "/usr/games/stockfish"
NODES = 700           # how long Stockfish looks at each position
RANDOM_MOVE = 0.12    # play a random move this often, to see lopsided positions


class Teacher:
    def __init__(self):
        self.process = subprocess.Popen([STOCKFISH], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True)
        self.send("setoption name Hash value 16\nisready")

    def send(self, text):
        self.process.stdin.write(text + "\n")
        self.process.stdin.flush()

    def ask(self, fen):
        """Return (score for the side to move or None if it sees mate, best move)."""
        self.send("position fen %s\ngo nodes %d" % (fen, NODES))
        score = None
        for line in self.process.stdout:
            words = line.split()
            if "score" in words and "upperbound" not in words and "lowerbound" not in words:
                at = words.index("score")
                score = int(words[at + 2]) if words[at + 1] == "cp" else None
            elif words and words[0] == "bestmove":
                return score, words[1]


def play_game(teacher, rng):
    board, found = Board(), []
    for _ in range(rng.randint(5, 10)):  # a random opening, so games differ
        moves = board.legal_moves()
        if not moves:
            return found
        board.make(rng.choice(moves))
    for _ in range(200):
        if board.result():
            break
        fen = board.fen()
        score, best = teacher.ask(fen)
        if score is None or abs(score) > 2500:
            break  # decided, nothing more to learn here
        move = board.parse_move(best)
        # Keep only calm positions. The search plays out captures by itself, so
        # the evaluation never has to judge the middle of an exchange.
        quiet = board.squares[move[1]] == "." and not move[2] and not board.in_check()
        if quiet:
            found.append((score if board.white else -score, fen))
        if rng.random() < RANDOM_MOVE:
            move = rng.choice(board.legal_moves())
        board.make(move)
    return found


def worker(number, seconds, path):
    rng, teacher, stop = random.Random(number), Teacher(), time.time() + seconds
    game = number * 1_000_000
    with open(path, "w") as out:
        while time.time() < stop:
            for score, fen in play_game(teacher, rng):
                out.write("%d,%d,%s\n" % (game, score, fen))
            game += 1
    teacher.send("quit")


if __name__ == "__main__":
    target, seconds, count = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    first = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    parts = ["%s.part%d" % (target, i) for i in range(count)]
    jobs = [multiprocessing.Process(target=worker, args=(first + i, seconds, p))
            for i, p in enumerate(parts)]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    with open(target, "w") as out:
        for part in parts:
            out.write(Path(part).read_text())
            Path(part).unlink()
    print(sum(1 for _ in open(target)), "positions in", target)
