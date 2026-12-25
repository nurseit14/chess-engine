"""Read the collected positions into numpy arrays."""
import os
from pathlib import Path

import numpy as np

PIECES = "PNBRQKpnbrqk"
EMPTY = 768        # filler, because positions have different numbers of pieces
TEACHER_SCALE = 200  # how many of Stockfish's centipawns count as "clearly better"


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def load(*paths):
    """Return (pieces, white_to_move, target, game).

    pieces has 32 numbers per position, each meaning "this piece on this square":
    piece number * 64 + square, with a8 = 0 and h1 = 63.
    target is Stockfish's score turned into White's chance to win, 0 to 1. That
    way +15 and +20 count as nearly the same, but 0 and +1 do not.
    Reading text is slow, so the result is kept next to the first file.
    """
    cache = Path("%s.%d.npz" % (paths[0], len(paths)))
    if cache.exists() and cache.stat().st_mtime > max(os.path.getmtime(p) for p in paths):
        kept = np.load(cache)
        return kept["pieces"], kept["turns"], kept["target"], kept["games"]
    chunks, seen = [], set()
    for path in paths:
        with open(path) as lines:
            while True:
                chunk = _read_chunk(lines, seen)
                if chunk is None:
                    break
                chunks.append(chunk)
    pieces, turns, scores, games = map(np.concatenate, zip(*chunks))
    target = sigmoid(scores.astype(np.float32) / TEACHER_SCALE)
    np.savez(cache, pieces=pieces, turns=turns, target=target, games=games)
    return pieces, turns, target, games


def _read_chunk(lines, seen, size=200_000):
    pieces = np.full((size, 32), EMPTY, np.int16)
    turns, scores, games = [], [], []
    ended = True
    for line in lines:
        game, score, fen = line.rstrip().split(",")
        placement, turn = fen.split()[:2]
        key = hash((placement, turn))  # the same position teaches nothing twice
        if key in seen:
            continue
        seen.add(key)
        row, square = [], 0
        for c in placement:
            if c == "/":
                continue
            if c.isdigit():
                square += int(c)
            else:
                row.append(PIECES.index(c) * 64 + square)
                square += 1
        pieces[len(turns), :len(row)] = row
        turns.append(turn == "w")
        scores.append(int(score))
        games.append(int(game))
        if len(turns) == size:
            ended = False
            break
    if ended and not turns:
        return None
    return pieces[:len(turns)], np.array(turns), np.array(scores), np.array(games)


def split(games):
    """Return two masks: games to choose with, and games to test on.

    Whole games are held out, never just some positions of a game, or we would
    test on near copies of what we trained on. We compare networks on the first
    group. The second is only for the final number, because the winner of a
    comparison always looks a little better than it is on the group that chose it.
    """
    return games % 20 == 1, games % 20 == 0


def report(name, guess, target):
    print("%-12s squared error %.5f, wrong by %.1f points of winning chance on average"
          % (name, np.mean((guess - target) ** 2), 100 * np.mean(np.abs(guess - target))),
          flush=True)
