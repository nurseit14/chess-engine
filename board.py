"""The rules of chess: the board, legal moves, making and undoing moves.

The board is a list of 120 one-character strings: the 8x8 board with a border
of '#' around it. A piece that slides off the edge lands on '#', so we never
need to check coordinates. Uppercase is White, lowercase is Black, '.' is empty.

    a8 = 21 ... h8 = 28
    ...
    a1 = 91 ... h1 = 98        up one rank = -10, right one file = +1
"""
import random

import evaluate
from evaluate import PHASE, PIECE_SQUARE

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
A1, H1, A8, H8, E1, E8 = 91, 98, 21, 28, 95, 25
SQUARES = [r * 10 + f for r in range(2, 10) for f in range(1, 9)]

N, S, EAST, WEST = -10, 10, 1, -1
DIAGONAL = (N + EAST, N + WEST, S + EAST, S + WEST)
STRAIGHT = (N, S, EAST, WEST)
KNIGHT = (-21, -19, -12, -8, 8, 12, 19, 21)
STEPS = {"N": KNIGHT, "B": DIAGONAL, "R": STRAIGHT,
         "Q": DIAGONAL + STRAIGHT, "K": DIAGONAL + STRAIGHT}

# Moving from, to, or capturing on these squares loses castling rights.
CASTLING_LOST = {A1: "Q", H1: "K", E1: "KQ", A8: "q", H8: "k", E8: "kq"}

# Zobrist hashing: a random number per (piece, square). XOR them all together
# and each position gets a (practically) unique number that is cheap to update.
_rng = random.Random(2024)
ZOBRIST = {(p, s): _rng.getrandbits(64) for p in "PNBRQKpnbrqk" for s in SQUARES}
ZOBRIST_CASTLING = {c: _rng.getrandbits(64) for c in "KQkq"}
ZOBRIST_EP = [_rng.getrandbits(64) for _ in range(120)]
ZOBRIST_BLACK = _rng.getrandbits(64)


def square_name(s):
    return "abcdefgh"[s % 10 - 1] + str(10 - s // 10)


def parse_square(name):
    return (10 - int(name[1])) * 10 + "abcdefgh".index(name[0]) + 1


def move_name(move):
    """(85, 65, '') -> 'e2e4'. This is the notation UCI programs use."""
    return square_name(move[0]) + square_name(move[1]) + move[2]


class Board:
    """A position. A move is a tuple: (from_square, to_square, promotion)."""

    def __init__(self, fen=START):
        fields = fen.split()
        self.squares = ["#"] * 120
        self.kings = {}
        self.hash = 0
        self.middlegame = self.endgame = self.phase = 0  # running evaluation
        self.network = evaluate.network  # None unless the neural network is in use
        self.hidden = self.network.start.copy() if self.network else None
        for s in SQUARES:
            self.squares[s] = "."
        for r, row in enumerate(fields[0].split("/")):
            f = 0
            for c in row:
                if c.isdigit():
                    f += int(c)
                else:
                    self._put(c, 21 + r * 10 + f)
                    f += 1
        self.white = fields[1] == "w"
        self.castling = "" if fields[2] == "-" else fields[2]
        self.ep = 0  # square a pawn can capture onto en passant, or 0
        if fields[3] != "-":
            self._set_ep(parse_square(fields[3]))
        self.halfmoves = int(fields[4]) if len(fields) > 4 else 0
        self.fullmove = int(fields[5]) if len(fields) > 5 else 1
        for c in self.castling:
            self.hash ^= ZOBRIST_CASTLING[c]
        if not self.white:
            self.hash ^= ZOBRIST_BLACK
        self.history = []  # everything undo() needs

    def copy(self):
        new = Board.__new__(Board)
        new.__dict__.update(self.__dict__)
        new.squares, new.kings = self.squares[:], dict(self.kings)
        new.history = self.history[:]
        if self.network:
            new.hidden = self.hidden.copy()
        return new

    def fen(self):
        rows = []
        for r in range(2, 10):
            row = "".join(self.squares[r * 10 + 1:r * 10 + 9])
            for n in range(8, 0, -1):
                row = row.replace("." * n, str(n))
            rows.append(row)
        return " ".join(["/".join(rows), "w" if self.white else "b",
                         self.castling or "-",
                         square_name(self.ep) if self.ep else "-",
                         str(self.halfmoves), str(self.fullmove)])

    # ---- Placing and removing pieces keeps hash and evaluation up to date ----

    def _put(self, piece, s):
        self.squares[s] = piece
        if piece in "Kk":
            self.kings[piece] = s
        self.hash ^= ZOBRIST[piece, s]
        mg, eg = PIECE_SQUARE[piece][s]
        self.middlegame += mg
        self.endgame += eg
        self.phase += PHASE[piece]
        if self.network:
            self.hidden += self.network.rows[piece][s]

    def _remove(self, s):
        piece = self.squares[s]
        self.squares[s] = "."
        self.hash ^= ZOBRIST[piece, s]
        mg, eg = PIECE_SQUARE[piece][s]
        self.middlegame -= mg
        self.endgame -= eg
        self.phase -= PHASE[piece]
        if self.network:
            self.hidden -= self.network.rows[piece][s]
        return piece

    def _set_ep(self, s):
        """Remember the en passant square only if a pawn could capture there."""
        pawn, back = ("P", S) if self.white else ("p", N)
        if pawn in (self.squares[s + back - 1], self.squares[s + back + 1]):
            self.ep = s
            self.hash ^= ZOBRIST_EP[s]

    # ---- Move generation ----

    def attacked(self, s, by_white):
        """Is square s attacked by the given side? Look outwards from s."""
        sq = self.squares
        pawn, knight, bishop, rook, queen, king = "PNBRQK" if by_white else "pnbrqk"
        d = S if by_white else N  # where an attacking pawn would stand
        if sq[s + d - 1] == pawn or sq[s + d + 1] == pawn:
            return True
        for step in KNIGHT:
            if sq[s + step] == knight:
                return True
        for steps, slider in ((DIAGONAL, bishop), (STRAIGHT, rook)):
            for step in steps:
                t = s + step
                if sq[t] == king:
                    return True
                while sq[t] == ".":
                    t += step
                if sq[t] == slider or sq[t] == queen:
                    return True
        return False

    def in_check(self):
        return self.attacked(self.kings["K" if self.white else "k"], not self.white)

    def pseudo_moves(self, captures_only=False):
        """Moves that follow how pieces move, but may leave the king in check."""
        sq, white = self.squares, self.white
        enemy = "pnbrqk" if white else "PNBRQK"
        own = "PNBRQK" if white else "pnbrqk"
        forward = N if white else S
        start_rank, last_rank = (8, 2) if white else (3, 9)
        moves = []

        def add_pawn(s, t):
            if t // 10 == last_rank:
                moves.extend((s, t, p) for p in "qnrb")
            else:
                moves.append((s, t, ""))

        for s in SQUARES:
            piece = sq[s]
            if piece not in own:
                continue
            kind = piece.upper()
            if kind == "P":
                for t in (s + forward - 1, s + forward + 1):
                    if sq[t] in enemy or (t == self.ep and t):
                        add_pawn(s, t)
                t = s + forward
                if sq[t] == "." and (not captures_only or t // 10 == last_rank):
                    add_pawn(s, t)
                    if s // 10 == start_rank and sq[t + forward] == ".":
                        moves.append((s, t + forward, ""))
                continue
            slides = kind in "BRQ"
            for step in STEPS[kind]:
                t = s + step
                while True:
                    target = sq[t]
                    if target == ".":
                        if not captures_only:
                            moves.append((s, t, ""))
                    else:
                        if target in enemy:
                            moves.append((s, t, ""))
                        break
                    if not slides:
                        break
                    t += step

        if self.castling and not captures_only:
            self._add_castling(moves)
        return moves

    def _add_castling(self, moves):
        sq, enemy = self.squares, not self.white
        king, short, long = (E1, "K", "Q") if self.white else (E8, "k", "q")
        can_short = (short in self.castling
                     and sq[king + 1] == sq[king + 2] == ".")
        can_long = (long in self.castling
                    and sq[king - 1] == sq[king - 2] == sq[king - 3] == ".")
        # The king may not castle out of or through check. Landing in check is
        # caught later, like any other illegal move.
        if (can_short or can_long) and not self.attacked(king, enemy):
            if can_short and not self.attacked(king + 1, enemy):
                moves.append((king, king + 2, ""))
            if can_long and not self.attacked(king - 1, enemy):
                moves.append((king, king - 2, ""))

    def legal_moves(self):
        legal = []
        for move in self.pseudo_moves():
            if self.make(move):
                legal.append(move)
                self.undo()
        return legal

    # ---- Making and undoing moves ----

    def make(self, move):
        """Play a move. If it leaves the king in check, undo it, return False."""
        s, t, promotion = move
        old = (move, self.squares[s], self.squares[t], self.castling, self.ep,
               self.halfmoves, self.hash)
        self.history.append(old)
        white = self.white

        if self.squares[t] != ".":
            self._remove(t)
        piece = self._remove(s)
        if promotion:
            self._put(promotion.upper() if white else promotion, t)
        else:
            self._put(piece, t)

        ep = self.ep
        if ep:
            self.hash ^= ZOBRIST_EP[ep]
            self.ep = 0
        if piece in "Pp":
            if t == ep and ep:
                self._remove(t + (S if white else N))
        elif piece in "Kk" and abs(t - s) == 2:  # castling: move the rook too
            corner = s + 3 if t > s else s - 4
            self._put(self._remove(corner), (s + t) // 2)

        if self.castling:
            for c in CASTLING_LOST.get(s, "") + CASTLING_LOST.get(t, ""):
                if c in self.castling:
                    self.castling = self.castling.replace(c, "")
                    self.hash ^= ZOBRIST_CASTLING[c]

        self.halfmoves = 0 if piece in "Pp" or old[2] != "." else self.halfmoves + 1
        self.fullmove += not white
        self.white = not white
        self.hash ^= ZOBRIST_BLACK
        if piece in "Pp" and abs(t - s) == 20:
            self._set_ep((s + t) // 2)

        if self.attacked(self.kings["K" if white else "k"], not white):
            self.undo()
            return False
        return True

    def undo(self):
        move, piece, captured, castling, ep, halfmoves, old_hash = self.history.pop()
        self.white = not self.white
        self.fullmove -= not self.white
        if move:
            s, t, _ = move
            self._remove(t)
            self._put(piece, s)
            if captured != ".":
                self._put(captured, t)
            if piece in "Pp" and t == ep and ep:
                self._put("p" if self.white else "P", t + (S if self.white else N))
            elif piece in "Kk" and abs(t - s) == 2:
                corner = s + 3 if t > s else s - 4
                self._put(self._remove((s + t) // 2), corner)
        self.castling, self.ep, self.halfmoves = castling, ep, halfmoves
        self.hash = old_hash

    def make_null(self):
        """Pass the turn. Illegal in chess, but useful to the search."""
        self.history.append((None, "", "", self.castling, self.ep,
                             self.halfmoves, self.hash))
        if self.ep:
            self.hash ^= ZOBRIST_EP[self.ep]
            self.ep = 0
        self.fullmove += not self.white
        self.white = not self.white
        self.hash ^= ZOBRIST_BLACK
        self.halfmoves += 1

    # ---- Draws and results ----

    def repetitions(self):
        """How many times this exact position has occurred before."""
        recent = self.history[-self.halfmoves:] if self.halfmoves else []
        return sum(old[6] == self.hash for old in recent)

    def insufficient_material(self):
        pieces = [p for p in self.squares if p not in ".#Kk"]
        return not pieces or (len(pieces) == 1 and pieces[0] in "NnBb")

    def result(self):
        """None while the game goes on, otherwise a sentence saying how it ended."""
        if not self.legal_moves():
            if self.in_check():
                return "Checkmate, %s wins" % ("Black" if self.white else "White")
            return "Draw by stalemate"
        if self.repetitions() >= 2:
            return "Draw by threefold repetition"
        if self.halfmoves >= 100:
            return "Draw by the fifty-move rule"
        if self.insufficient_material():
            return "Draw, not enough material to checkmate"
        return None

    # ---- Reading and writing moves ----

    def parse_move(self, name):
        for move in self.legal_moves():
            if move_name(move) == name:
                return move
        raise ValueError("Illegal move: %s" % name)

    def san(self, move):
        """Human notation, such as Nf3, exd5 or O-O."""
        s, t, promotion = move
        kind = self.squares[s].upper()
        capture = self.squares[t] != "." or (kind == "P" and t == self.ep)
        if kind == "K" and abs(t - s) == 2:
            text = "O-O" if t > s else "O-O-O"
        elif kind == "P":
            text = (square_name(s)[0] + "x" if capture else "") + square_name(t)
            text += "=" + promotion.upper() if promotion else ""
        else:
            twins = [m[0] for m in self.legal_moves() if m[1] == t and m[0] != s
                     and self.squares[m[0]] == self.squares[s]]
            name, extra = square_name(s), ""
            if twins:
                if all(o % 10 != s % 10 for o in twins):
                    extra = name[0]
                elif all(o // 10 != s // 10 for o in twins):
                    extra = name[1]
                else:
                    extra = name
            text = kind + extra + ("x" if capture else "") + square_name(t)
        self.make(move)
        if self.in_check():
            text += "+" if self.legal_moves() else "#"
        self.undo()
        return text
