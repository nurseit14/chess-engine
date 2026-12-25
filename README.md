# First chess engine

A chess engine in plain Python. It needs Python 3.8 or newer. The
neural network also needs numpy (`pip install numpy`).

    python play.py     play against it in your browser
    python tests.py    check that everything still works (a few seconds)
    python uci.py      connect it to a chess app such as Cute Chess or En Croissant

(On Mac and Linux the command may be `python3`.)

## Where things are

| File | What it does |
|---|---|
| `board.py` | The rules: legal moves, making and undoing moves, draws and checkmate |
| `book.py`, `openings.txt` | The opening book: add a line to teach it an opening |
| `evaluate.py` | Chess knowledge: how good is this position? |
| `search.py` | Thinking: looks ahead and picks the best move |
| `play.py`, `game.py`, `board.html` | The board you play on |
| `uci.py` | The protocol that chess apps use |
| `tests.py` | Run after every change |
| `ml/` | Collects data and trains the learned brains |

Read `evaluate.py` first, then `negamax` in `search.py`. That one function is the
heart of the engine.

## The ML part

The engine has three brains, ways of judging a position. Pick one on the board.

| Brain | Where its knowledge comes from |
|---|---|
| handwritten | Numbers chosen by people, in `evaluate.py` |
| tuned | The same kinds of numbers, learned from data |
| network | A neural network with 128 hidden units, learned from data |

Steps to train them yourself (`pip install numpy scipy`, plus Stockfish):

    python ml/generate.py positions.csv 900 4 0   collect positions, 15 minutes on 4 cores
    python ml/generate.py more.csv 900 4 100      collect different ones (new first seed)
    python ml/tune.py positions.csv               learn the numbers
    python ml/train.py positions.csv more.csv --hidden 128    train the network

The current network learned from 8.8 million positions. It scored 69.1% against the
previous one (1.35 million positions) over 2,000 games, about 140 Elo stronger. The
previous one had scored 70% against the handwritten rules over 200 games. The matches
were played with a JavaScript copy of the engine that is not in this repository.
**[ml/EXPERIMENTS.md](ml/EXPERIMENTS.md) tells the whole story**, including why the
network with the best predictions was not the best player.

The network also played itself 1,000 times from every opening in the book. The scores
decide how often each one is picked ([results](ml/OPENINGS.md)).

Read `ml/train.py` to see how a network learns, with nothing hidden in a library.

## Things to try, easiest first

1. In `evaluate.py`, change `VALUE` or a square table and see how its play changes.
2. Add knowledge: a rook on an open file, or pawns sheltering the king.
3. Add your favourite opening to `openings.txt`.
4. Train on more positions, or give the network a different shape, and compare the error.
5. For a big jump in speed, rewrite `board.py` in C++ or Rust.
