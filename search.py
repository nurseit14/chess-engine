"""How the engine thinks: look ahead, assume best replies, pick the best line.

The core is negamax with alpha-beta pruning. Everything else here is there to
make that core look deeper in the same time.
"""
import time

from board import move_name
from evaluate import VALUE, evaluate

INFINITY = 1_000_000
MATE = 100_000              # being mated now; mate further away scores less
MATE_SOON = MATE - 1000     # any score beyond this means a forced mate
EXACT, AT_LEAST, AT_MOST = 0, 1, 2


class OutOfTime(Exception):
    pass


class Engine:
    def __init__(self):
        self.table = {}  # transposition table: position hash -> what we learned

    def search(self, board, seconds=2.0, max_depth=64, on_depth=None):
        """Find the best move. Returns a dict with move, score, depth, nodes, line."""
        self.board = board.copy()  # running out of time leaves our copy mid-move
        self.start = time.perf_counter()
        self.deadline = self.start + seconds
        self.nodes = 0
        self.killers = [[None, None] for _ in range(200)]
        self.history = {}
        if len(self.table) > 1_000_000:
            self.table.clear()

        legal = board.legal_moves()
        if not legal:
            raise ValueError("The game is over, there is no move to find")
        best = {"move": legal[0], "score": 0, "depth": 0, "nodes": 0,
                "line": [legal[0]], "seconds": 0.0}

        # Iterative deepening: search 1 move ahead, then 2, then 3... Each round
        # tells the next one which moves to try first, which makes pruning work.
        for depth in range(1, max_depth + 1):
            try:
                score = self.negamax(depth, -INFINITY, INFINITY, 0)
            except OutOfTime:
                break
            line = self.best_line(board, depth)
            best = {"move": line[0], "score": score, "depth": depth,
                    "nodes": self.nodes, "line": line,
                    "seconds": time.perf_counter() - self.start}
            if on_depth:
                on_depth(best)
            if abs(score) > MATE_SOON and MATE - abs(score) <= depth:
                break  # forced mate found, no need to look further
            if len(legal) == 1:
                break
            if time.perf_counter() - self.start > seconds * 0.6:
                break  # the next round would almost certainly not finish
        return best

    def negamax(self, depth, alpha, beta, ply, null_allowed=True):
        """Best score the side to move can force.

        alpha: the score we already have elsewhere. beta: the score at which the
        opponent would avoid this position, so we can stop looking.
        My best score is minus my opponent's best score, hence "negamax".
        """
        self.count_node()
        board = self.board
        if ply and (board.halfmoves >= 100 or board.repetitions()
                    or board.insufficient_material()):
            return 0

        in_check = board.in_check()
        if in_check:
            depth += 1  # never stop thinking in the middle of a check
        if depth <= 0 or ply >= 100:
            return self.quiesce(alpha, beta, ply)

        # Have we been here before, by another move order?
        key = board.hash
        known = self.table.get(key)
        table_move = known[3] if known else None
        if known and ply and known[0] >= depth:
            score = from_table(known[2], ply)
            if (known[1] == EXACT or (known[1] == AT_LEAST and score >= beta)
                    or (known[1] == AT_MOST and score <= alpha)):
                return score

        # Null move: if we could even skip a turn and still be too good, stop.
        # Unsafe with few pieces left, where having to move can be a disadvantage.
        if (null_allowed and ply and depth >= 3 and not in_check
                and abs(beta) < MATE_SOON and self.has_pieces()
                and evaluate(board) >= beta):
            board.make_null()
            score = -self.negamax(depth - 3, -beta, -beta + 1, ply + 1, False)
            board.undo()
            if score >= beta:
                return beta

        best_score, best_move, old_alpha = -INFINITY, None, alpha
        searched = 0
        for move in self.ordered(board.pseudo_moves(), table_move, ply):
            quiet = board.squares[move[1]] == "." and not move[2]
            if not board.make(move):
                continue
            searched += 1
            if searched == 1:
                score = -self.negamax(depth - 1, -beta, -alpha, ply + 1)
            else:
                # Good ordering means the first move is usually best. So check
                # the rest cheaply (only "is it better?"), with less depth for
                # late quiet moves, and search properly if the answer is yes.
                less = 1 if quiet and searched > 4 and depth >= 3 and not in_check else 0
                score = -self.negamax(depth - 1 - less, -alpha - 1, -alpha, ply + 1)
                if score > alpha and (less or score < beta):
                    score = -self.negamax(depth - 1, -beta, -alpha, ply + 1)
            board.undo()

            if score > best_score:
                best_score, best_move = score, move
            alpha = max(alpha, score)
            if alpha >= beta:  # the opponent will never allow this: prune
                if quiet:
                    killers = self.killers[ply]
                    if move != killers[0]:
                        killers[1], killers[0] = killers[0], move
                    spot = (board.squares[move[0]], move[1])
                    self.history[spot] = self.history.get(spot, 0) + depth * depth
                break

        if not searched:
            return -MATE + ply if in_check else 0

        kind = (AT_LEAST if best_score >= beta
                else AT_MOST if best_score <= old_alpha else EXACT)
        self.table[key] = (depth, kind, to_table(best_score, ply), best_move)
        return best_score

    def quiesce(self, alpha, beta, ply):
        """Play out captures before judging, so we never stop mid-exchange."""
        self.count_node()
        board = self.board
        score = evaluate(board)
        if score >= beta or ply >= 120:
            return score
        alpha = max(alpha, score)
        best = score
        for move in self.ordered(board.pseudo_moves(captures_only=True), None, ply):
            victim = board.squares[move[1]].upper()
            gain = VALUE.get(victim, 100) + (800 if move[2] else 0)
            if score + gain + 200 < alpha:
                continue  # even winning this piece would not be enough
            if not board.make(move):
                continue
            value = -self.quiesce(-beta, -alpha, ply + 1)
            board.undo()
            best = max(best, value)
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return best

    def ordered(self, moves, table_move, ply):
        """Most promising first: remembered best move, captures, then quiet moves."""
        sq, history = self.board.squares, self.history
        killers = self.killers[ply]

        def promise(move):
            if move == table_move:
                return 10_000_000
            if sq[move[1]] != "." or move[2]:
                # Prefer taking a big piece with a small one.
                gain = VALUE.get(sq[move[1]].upper(), 0) + VALUE.get(move[2].upper(), 0)
                return 5_000_000 + gain * 10 - VALUE[sq[move[0]].upper()]
            if move in killers:
                return 4_000_000
            return min(history.get((sq[move[0]], move[1]), 0), 3_000_000)

        return sorted(moves, key=promise, reverse=True)

    def has_pieces(self):
        """Does the side to move have at least two pieces besides king and pawns?"""
        own = "NBRQ" if self.board.white else "nbrq"
        return sum(self.board.squares.count(p) for p in own) >= 2

    def count_node(self):
        self.nodes += 1
        if self.nodes % 1024 == 0 and time.perf_counter() > self.deadline:
            raise OutOfTime

    def best_line(self, board, length):
        """Follow remembered best moves to show what the engine expects."""
        board, line = board.copy(), []
        while len(line) < length:
            known = self.table.get(board.hash)
            if not known or known[3] not in board.legal_moves():
                break
            line.append(known[3])
            board.make(known[3])
            if board.repetitions():
                break
        return line


# Mate scores count moves from the root of the search, but a stored position can
# be reached at another distance, so store them relative to the position itself.
def to_table(score, ply):
    return score + ply if score > MATE_SOON else score - ply if score < -MATE_SOON else score


def from_table(score, ply):
    return score - ply if score > MATE_SOON else score + ply if score < -MATE_SOON else score


def mate_in(score):
    """Moves until mate (negative if we are the one being mated), or None."""
    if abs(score) <= MATE_SOON:
        return None
    moves = (MATE - abs(score) + 1) // 2
    return moves if score > 0 else -moves


def line_text(line):
    return " ".join(move_name(m) for m in line)
