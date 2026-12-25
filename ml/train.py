"""Step 2, train the neural network:  python ml/train.py positions.csv more.csv

Options: --hidden 128 (size of the network), --epochs 20 (times through the data),
--limit 1000000 (learn from only the first million positions, to see what more
data is worth), --output file.json.

Everything is written out in numpy, so you can see each part of learning:
guess, measure the error, work out which way each weight should move, move it a
little, repeat. evaluate.Network explains the shape of the network.
Run ml/tune.py first (it finds the scale). Writes ml/network.json.
"""
import argparse
import base64
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).parent))
from data import EMPTY, load, report, sigmoid, split  # noqa: E402

BATCH = 2048
RATE = 0.002  # how far each step moves the weights


def swap_sides(pieces):
    """The same positions as Black sees them: colours swapped, board flipped."""
    swapped = (pieces // 64 + 6) % 12 * 64 + (pieces % 64 ^ 56)
    return np.where(pieces == EMPTY, EMPTY, swapped)


def mirror(pieces):
    """Left and right swapped. (Castling aside, that is an equally good position.)"""
    return np.where(pieces == EMPTY, EMPTY, pieces ^ 7)


def inputs(pieces):
    """A sparse table with a 1 for every (piece, square) that is on the board."""
    real = pieces != EMPTY
    ends = np.concatenate([[0], np.cumsum(real.sum(1))])
    return csr_matrix((np.ones(ends[-1], np.float32), pieces[real].astype(np.int32), ends),
                      (len(pieces), 768))


class Net:
    def __init__(self, hidden, rng):
        self.weights = [
            rng.normal(0, 0.1, (768, hidden)).astype(np.float32),   # board -> hidden
            np.full(hidden, 0.4, np.float32),                       # hidden bias
            rng.normal(0, 0.1, 2 * hidden).astype(np.float32),      # hidden -> score
            np.zeros(1, np.float32)]                                # score bias
        self.speed = [np.zeros_like(w) for w in self.weights]
        self.size = [np.zeros_like(w) for w in self.weights]
        self.steps = 0

    def forward(self, mine, theirs):
        w1, b1, w2, b2 = self.weights
        sums = np.hstack([mine @ w1 + b1, theirs @ w1 + b1])
        active = np.clip(sums, 0, 1)  # the non-linear part: without it this
        return sums, active, active @ w2 + b2  # would be plain addition again

    def learn(self, mine, theirs, goal, rate):
        """One step of learning on one batch."""
        w1, b1, w2, b2 = self.weights
        sums, active, score = self.forward(mine, theirs)
        guess = sigmoid(score)
        # Backpropagation: how does the error change if each part goes up a bit?
        d_score = (2 * (guess - goal) * guess * (1 - guess) / len(goal)).astype(np.float32)
        d_sums = d_score[:, None] * w2 * ((sums > 0) & (sums < 1))
        half = len(b1)
        d_mine, d_theirs = d_sums[:, :half], d_sums[:, half:]
        slopes = [mine.T @ d_mine + theirs.T @ d_theirs,
                  d_mine.sum(0) + d_theirs.sum(0),
                  active.T @ d_score, d_score.sum(keepdims=True)]
        # Adam: move against the slope, with a sensible step size per weight.
        self.steps += 1
        for w, slope, speed, size in zip(self.weights, slopes, self.speed, self.size):
            speed += 0.1 * (slope - speed)
            size += 0.001 * (slope * slope - size)
            w -= rate * (speed / (1 - 0.9 ** self.steps)
                         / (np.sqrt(size / (1 - 0.999 ** self.steps)) + 1e-8))
        return np.mean((guess - goal) ** 2)


def save(net, scale, path):
    """Round the weights to whole numbers, which are small to store and exact."""
    w1, b1, w2, b2 = net.weights
    to_int = lambda x: np.clip(np.round(x), -32768, 32767).astype(int)  # noqa: E731
    out = 1024 * scale / 255
    Path(path).write_text(json.dumps({
        "hidden": len(b1), "bias": to_int(b1 * 255).tolist(),
        "weights": base64.b64encode(to_int(w1 * 255).astype("<i2").tobytes()).decode(),
        "output": to_int(w2 * out).tolist(),
        "output_bias": int(round(float(b2[0]) * 1024 * scale))}))


def for_mover(pieces, white):
    """The board as the side to move sees it, and as the other side sees it. The
    network always judges for the side to move."""
    swapped, white = swap_sides(pieces), white[:, None]
    return np.where(white, pieces, swapped), np.where(white, swapped, pieces)


def judge(net, pieces, white):
    """The network's winning chances for the side to move, for many positions."""
    parts = []
    for at in range(0, len(pieces), 20_000):
        mine, theirs = for_mover(pieces[at:at + 20_000], white[at:at + 20_000])
        parts.append(sigmoid(net.forward(inputs(mine), inputs(theirs))[2]))
    return np.concatenate(parts)


def main():
    options = argparse.ArgumentParser()
    options.add_argument("data", nargs="+")
    options.add_argument("--hidden", type=int, default=64)
    options.add_argument("--epochs", type=int, default=20)
    options.add_argument("--limit", type=int)
    options.add_argument("--output", default=Path(__file__).with_name("network.json"))
    options = options.parse_args()

    pieces, white, target, games = load(*options.data)
    scale = json.loads(Path(__file__).with_name("tuned.json").read_text())["scale"]
    goal = np.where(white, target, 1 - target).astype(np.float32)
    choose, test = split(games)
    learn = np.nonzero(~(choose | test))[0][:options.limit]
    print("%d hidden, %d positions to learn from, %d to choose with, %d to test on"
          % (options.hidden, len(learn), choose.sum(), test.sum()), flush=True)

    rng = np.random.default_rng(1)
    net, start = Net(options.hidden, rng), time.time()
    total = options.epochs * (len(learn) // BATCH)
    for epoch in range(options.epochs):
        order, errors = rng.permutation(learn), []
        for at in range(0, len(order) - BATCH + 1, BATCH):
            batch = order[at:at + BATCH]
            board = mirror(pieces[batch]) if rng.random() < 0.5 else pieces[batch]
            mine, theirs = for_mover(board, white[batch])
            rate = RATE * 0.5 * (1 + np.cos(np.pi * net.steps / total)) + 1e-5
            errors.append(net.learn(inputs(mine), inputs(theirs), goal[batch], rate))
        report("epoch %d" % (epoch + 1), judge(net, pieces[choose], white[choose]), goal[choose])
        print("   while learning: %.5f, %.0f s so far" % (np.mean(errors), time.time() - start),
              flush=True)
        save(net, scale, options.output)
    report("final test", judge(net, pieces[test], white[test]), goal[test])


if __name__ == "__main__":
    main()
