"""How good is a position? This is the engine's chess knowledge.

Scores are in centipawns: 100 = one pawn. There are three "brains" to choose from:

    handwritten  the numbers below, chosen by people. Change them and play!
    tuned        the same kinds of numbers, learned from data by ml/tune.py
    network      a small neural network, trained by ml/train.py (needs numpy)
"""
import base64
import json
from pathlib import Path

BRAINS = ("handwritten", "tuned", "network")

VALUE = {"P": 100, "N": 320, "B": 330, "R": 500, "Q": 900, "K": 0}

BISHOP_PAIR = 30
DOUBLED_PAWN = -12
ISOLATED_PAWN = -12
# Bonus for a pawn no enemy pawn can stop, by how many ranks it has advanced.
PASSED_PAWN = [0, 5, 10, 20, 35, 60, 100, 0]
TEMPO = 0  # bonus for being the side to move

# How much each piece counts towards "this is still the middlegame" (24 = full).
PHASE = {"P": 0, "N": 1, "B": 1, "R": 2, "Q": 4, "K": 0}
PHASE.update({p.lower(): n for p, n in list(PHASE.items())})

# Bonus per square, drawn as White sees the board (a8 top left, h1 bottom right).
# These are the "Simplified Evaluation Function" tables by Tomasz Michniewski.
TABLES = {
    "P": """  0   0   0   0   0   0   0   0
             50  50  50  50  50  50  50  50
             10  10  20  30  30  20  10  10
              5   5  10  25  25  10   5   5
              0   0   0  20  20   0   0   0
              5  -5 -10   0   0 -10  -5   5
              5  10  10 -20 -20  10  10   5
              0   0   0   0   0   0   0   0""",
    "N": """-50 -40 -30 -30 -30 -30 -40 -50
            -40 -20   0   0   0   0 -20 -40
            -30   0  10  15  15  10   0 -30
            -30   5  15  20  20  15   5 -30
            -30   0  15  20  20  15   0 -30
            -30   5  10  15  15  10   5 -30
            -40 -20   0   5   5   0 -20 -40
            -50 -40 -30 -30 -30 -30 -40 -50""",
    "B": """-20 -10 -10 -10 -10 -10 -10 -20
            -10   0   0   0   0   0   0 -10
            -10   0   5  10  10   5   0 -10
            -10   5   5  10  10   5   5 -10
            -10   0  10  10  10  10   0 -10
            -10  10  10  10  10  10  10 -10
            -10   5   0   0   0   0   5 -10
            -20 -10 -10 -10 -10 -10 -10 -20""",
    "R": """  0   0   0   0   0   0   0   0
              5  10  10  10  10  10  10   5
             -5   0   0   0   0   0   0  -5
             -5   0   0   0   0   0   0  -5
             -5   0   0   0   0   0   0  -5
             -5   0   0   0   0   0   0  -5
             -5   0   0   0   0   0   0  -5
              0   0   0   5   5   0   0   0""",
    "Q": """-20 -10 -10  -5  -5 -10 -10 -20
            -10   0   0   0   0   0   0 -10
            -10   0   5   5   5   5   0 -10
             -5   0   5   5   5   5   0  -5
              0   0   5   5   5   5   0  -5
            -10   5   5   5   5   5   0 -10
            -10   0   5   0   0   0   0 -10
            -20 -10 -10  -5  -5 -10 -10 -20""",
    "K": """-30 -40 -40 -50 -50 -40 -40 -30
            -30 -40 -40 -50 -50 -40 -40 -30
            -30 -40 -40 -50 -50 -40 -40 -30
            -30 -40 -40 -50 -50 -40 -40 -30
            -20 -30 -30 -40 -40 -30 -30 -20
            -10 -20 -20 -20 -20 -20 -20 -10
             20  20   0   0   0   0  20  20
             20  30  10   0   0  10  30  20""",
}
# In the endgame the king should come out and fight for the centre.
KING_ENDGAME = """-50 -40 -30 -20 -20 -30 -40 -50
                  -30 -20 -10   0   0 -10 -20 -30
                  -30 -10  20  30  30  20 -10 -30
                  -30 -10  30  40  40  30 -10 -30
                  -30 -10  30  40  40  30 -10 -30
                  -30 -10  20  30  30  20 -10 -30
                  -30 -30   0   0   0   0 -30 -30
                  -50 -30 -30 -30 -30 -30 -30 -50"""


def _build():
    """piece -> 120 pairs of (middlegame, endgame) score, positive = White."""
    out = {}
    for kind, table in TABLES.items():
        mg = [int(n) for n in table.split()]
        eg = [int(n) for n in KING_ENDGAME.split()] if kind == "K" else mg
        white, black = [(0, 0)] * 120, [(0, 0)] * 120
        for i in range(64):
            pair = (mg[i] + VALUE[kind], eg[i] + VALUE[kind])
            row, file = divmod(i, 8)
            white[21 + row * 10 + file] = pair
            black[21 + (7 - row) * 10 + file] = (-pair[0], -pair[1])
        out[kind], out[kind.lower()] = white, black
    return out


PIECE_SQUARE = _build()
_handwritten = {"squares": dict(PIECE_SQUARE), "bishop_pair": BISHOP_PAIR,
                "doubled": DOUBLED_PAWN, "isolated": ISOLATED_PAWN,
                "passed": PASSED_PAWN, "tempo": TEMPO}
_loaded = {"handwritten": _handwritten}
_pawn_cache = {}
network = None  # the neural network, when it is the brain in use


class Network:
    """A neural network with one hidden layer, looking at the board twice.

    There is one input per (piece, square): 1 if that piece is there, else 0.
    Each input that is 1 adds its row of weights to the hidden layer. So when a
    piece moves we subtract one row and add another instead of recomputing
    everything. The board does that in _put and _remove. This trick is called
    NNUE and it is what makes neural networks fast enough for alpha-beta search.

    The hidden layer has two halves: the board as White sees it and as Black does.
    """

    def __init__(self, data):
        import numpy as np
        self.np = np
        size = data["hidden"]
        weights = np.frombuffer(base64.b64decode(data["weights"]), "<i2")
        weights = weights.reshape(768, size).astype(float)
        self.start = np.tile(np.array(data["bias"], float), 2)
        output = np.array(data["output"], float)  # first half = side to move
        self.output = {True: output, False: np.roll(output, size)}
        self.output_bias = data["output_bias"]
        self.rows = {}
        for number, piece in enumerate("PNBRQKpnbrqk"):
            rows = self.rows[piece] = [None] * 120
            for i in range(64):
                row, file = divmod(i, 8)
                as_white = number * 64 + i
                # Black sees the board upside down, with "mine" and "theirs" swapped.
                as_black = (number + 6) % 12 * 64 + (i ^ 56)
                rows[21 + row * 10 + file] = np.concatenate(
                    [weights[as_white], weights[as_black]])

    def score(self, board):
        np = self.np
        active = np.minimum(np.maximum(board.hidden, 0), 255)
        return int(active @ self.output[board.white] + self.output_bias) >> 10


def load(brain):
    """Read what ml/tune.py or ml/train.py learned."""
    if brain not in _loaded:
        path = Path(__file__).parent / "ml" / (brain + ".json")
        data = json.loads(path.read_text())
        _loaded[brain] = Network(data) if brain == "network" else data
    return _loaded[brain]


def use(brain):
    """Switch brains. Boards made before the switch must not be used after it."""
    global BISHOP_PAIR, DOUBLED_PAWN, ISOLATED_PAWN, PASSED_PAWN, TEMPO, network
    network = load(brain) if brain == "network" else None
    if network:
        return
    known = load(brain)
    PIECE_SQUARE.update(known["squares"])
    BISHOP_PAIR, DOUBLED_PAWN = known["bishop_pair"], known["doubled"]
    ISOLATED_PAWN, PASSED_PAWN = known["isolated"], known["passed"]
    TEMPO = known["tempo"]
    _pawn_cache.clear()


def pawn_structure(white, black):
    """Score pawns, positive = good for White.

    Both arguments list (file, ranks_advanced) for one side's pawns.
    """
    total = 0
    for own, enemy, sign in ((white, black, 1), (black, white, -1)):
        files = [f for f, _ in own]
        for file, rank in own:
            if files.count(file) > 1:
                total += sign * DOUBLED_PAWN
            if file - 1 not in files and file + 1 not in files:
                total += sign * ISOLATED_PAWN
            # An enemy pawn at rank r stands on our rank 7 - r.
            if not any(abs(f - file) <= 1 and 7 - r > rank for f, r in enemy):
                total += sign * PASSED_PAWN[rank]
    return total


def evaluate(board):
    """Score the position for the side to move. Higher is better."""
    if network:
        return network.score(board)
    # Material and piece placement are kept up to date by the board itself.
    phase = min(board.phase, 24)
    score = (board.middlegame * phase + board.endgame * (24 - phase)) // 24

    sq = board.squares
    if sq.count("B") > 1:
        score += BISHOP_PAIR
    if sq.count("b") > 1:
        score -= BISHOP_PAIR

    # Pawn structures repeat a lot during a search, so remember their scores.
    white = tuple([(s % 10, 9 - s // 10) for s in range(31, 89) if sq[s] == "P"])
    black = tuple([(s % 10, s // 10 - 2) for s in range(31, 89) if sq[s] == "p"])
    pawns = _pawn_cache.get((white, black))
    if pawns is None:
        if len(_pawn_cache) > 100000:
            _pawn_cache.clear()
        pawns = _pawn_cache[white, black] = pawn_structure(white, black)
    score += pawns
    return (score if board.white else -score) + TEMPO
