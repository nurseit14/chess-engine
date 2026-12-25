"""Step 1, tune the handwritten numbers:  python ml/tune.py positions.csv

The evaluation is a sum: number x how often it applies. So we can ask which
numbers make its winning chances agree best with Stockfish's. This is logistic
regression, and chess programmers call it Texel tuning. Writes ml/tuned.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse import csr_matrix, hstack

sys.path[:0] = [str(Path(__file__).parent.parent), str(Path(__file__).parent)]
import evaluate  # noqa: E402
from data import EMPTY, load, report, sigmoid, split  # noqa: E402

KINDS = "PNBRQK"
PHASES = np.array([evaluate.PHASE[k] for k in KINDS])
STAY_CLOSE = 1e-11 # pulls numbers we have little data on towards the old ones


def features(pieces, white_to_move):
    """One row per position, one column per number we can tune, from White's side.

    Columns: 384 middlegame squares, 384 endgame squares, bishop pair, doubled,
    isolated, passed pawn by rank (8), side to move.
    """
    count = len(pieces)
    real = pieces != EMPTY
    kind, square = pieces // 64 % 6, pieces % 64
    black = pieces // 64 >= 6
    square = np.where(black, square ^ 56, square)  # Black's tables are flipped
    sign = np.where(black, -1.0, 1.0)
    phase = np.minimum((PHASES[kind] * real).sum(1), 24) / 24
    row = np.nonzero(real)[0]
    column, sign = (kind * 64 + square)[real], sign[real]
    shape = (count, 384)
    middle = csr_matrix((sign * phase[row], (row, column)), shape)
    end = csr_matrix((sign * (1 - phase[row]), (row, column)), shape)

    bishops = [((pieces // 64 == n) & real).sum(1) > 1 for n in (2, 8)]
    extra = [bishops[0].astype(float) - bishops[1]]
    # Pawns as [position, file, ranks advanced], with room for files off the board.
    grids = []
    for number in (0, 6):
        grid = np.zeros((count, 10, 8), bool)
        at, slot = np.nonzero((pieces // 64 == number) & real)
        s = pieces[at, slot] % 64
        advanced = 7 - s // 8 if number == 0 else s // 8
        grid[at, s % 8 + 1, advanced] = True
        grids.append(grid)
    doubled = isolated = 0
    passed = np.zeros((count, 8))
    for own, enemy, sign in ((grids[0], grids[1], 1.0), (grids[1], grids[0], -1.0)):
        per_file = own.sum(2)[:, 1:9]
        files = own.any(2)
        doubled = doubled + sign * np.where(per_file > 1, per_file, 0).sum(1)
        alone = ~files[:, 0:8] & ~files[:, 2:10]
        isolated = isolated + sign * (per_file * alone).sum(1)
        near = enemy | np.roll(enemy, 1, 1) | np.roll(enemy, -1, 1)
        for rank in range(8):
            # An enemy pawn on their rank r stands on our rank 7 - r.
            blocked = near[:, 1:9, :7 - rank].any(2)
            passed[:, rank] += sign * (own[:, 1:9, rank] & ~blocked).sum(1)
    extra += [doubled, isolated] + list(passed.T)
    extra.append(np.where(white_to_move, 1.0, -1.0))
    return hstack([middle, end, csr_matrix(np.array(extra).T)]).tocsr()


def current_numbers():
    tables = [[pair[phase] for k in KINDS
               for pair in [evaluate.PIECE_SQUARE[k][21 + i // 8 * 10 + i % 8]
                            for i in range(64)]] for phase in (0, 1)]
    return np.array(tables[0] + tables[1] + [
        evaluate.BISHOP_PAIR, evaluate.DOUBLED_PAWN, evaluate.ISOLATED_PAWN,
        *evaluate.PASSED_PAWN, evaluate.TEMPO], float)


def save(numbers, scale, path):
    numbers = [int(round(n)) for n in numbers]
    squares = {}
    for n, kind in enumerate(KINDS):
        white, black = [[0, 0] for _ in range(120)], [[0, 0] for _ in range(120)]
        for i in range(64):
            mg, eg = numbers[n * 64 + i], numbers[384 + n * 64 + i]
            row, file = divmod(i, 8)
            white[21 + row * 10 + file] = [mg, eg]
            black[21 + (7 - row) * 10 + file] = [-mg, -eg]
        squares[kind], squares[kind.lower()] = white, black
    rest = numbers[768:]
    path.write_text(json.dumps({
        "squares": squares, "bishop_pair": rest[0], "doubled": rest[1],
        "isolated": rest[2], "passed": rest[3:11], "tempo": rest[11],
        "scale": scale}))


def main():
    pieces, turns, target, games = load(*sys.argv[1:])
    choose, test = split(games)
    table = features(pieces, turns)
    learn, goal = table[~(choose | test)], target[~(choose | test)]
    print("%d positions to learn from, %d to test on" % (len(goal), test.sum()))

    old = current_numbers()
    raw = learn @ old
    # How many of our centipawns are worth a given winning chance?
    scale = minimize_scalar(lambda s: np.mean((sigmoid(raw / s) - goal) ** 2),
                            bounds=(50, 1000), method="bounded").x
    print("scale: %.0f" % scale)

    def loss(numbers):
        guess = sigmoid(learn @ numbers / scale)
        error, away = guess - goal, numbers - old
        slope = learn.T @ (error * guess * (1 - guess)) * 2 / len(goal) / scale
        return (np.mean(error ** 2) + STAY_CLOSE * away @ away,
                slope + 2 * STAY_CLOSE * away)

    # Work in units where a typical number is about 1, which L-BFGS prefers.
    unit = 100.0
    found = minimize(lambda x: (lambda v, g: (v, g * unit))(*loss(x * unit)),
                     old / unit, jac=True, method="L-BFGS-B",
                     options={"maxiter": 400, "maxfun": 500})
    new = found.x * unit
    report("handwritten", sigmoid(table[test] @ old / scale), target[test])
    report("tuned", sigmoid(table[test] @ new / scale), target[test])
    for n, kind in enumerate("PNBRQ"):
        squares = range(8, 56) if kind == "P" else range(64)
        print(kind, "average value: middlegame %d, endgame %d" % tuple(
            np.mean([new[p + n * 64 + i] for i in squares]) for p in (0, 384)))
    print("bishop pair, doubled, isolated, passed..., tempo:", new[768:].round().astype(int))
    save(new, scale, Path(__file__).with_name("tuned.json"))


if __name__ == "__main__":
    main()
