# Does more data help? (25 December 2026)

**Result:** with 6.5 times more training data and a network twice the size, the engine
scored 69.1% against its previous version over 2,000 games. That is about 140 Elo
stronger (95% interval 125 to 155). Nearly all of the gain came from the data.

## The problem

The first network had 64 hidden units and learned from 1.35 million positions. A
128-unit network trained on the same data did slightly worse on games it hadn't
seen, although it fitted its training data better. That is overfitting.

## The experiment

- 9.8 million different positions from engine games, each scored by Stockfish 16
  (700 nodes a position).
- Three sizes, each trained for 20 epochs on 1.28 million and on 8.83 million positions.
- Whole games were held out: 5% to compare networks with, and another 5% for the
  final test numbers below. Positions seen twice were removed.

Squared error on the test games (488,192 positions, lower is better):

| Hidden units | 1.28 million positions | 8.83 million positions | Change |
|---|---|---|---|
| 64 | 0.00761 | 0.00624 | -18% |
| 128 | 0.00751 | 0.00591 | -21% |
| 256 | 0.00750 | 0.00561 | -25% |

On the small dataset, extra size bought almost nothing. On the large one it did,
and the biggest network gained the most from the extra data.

## A better prediction is not always a stronger player

All games were played at up to 0.03 seconds a move, with a JavaScript copy of the
engine that is not in this repository. Each random opening was played
twice with colours swapped. Qualifying round against the previous network, 400 games each:

| Hidden units (large dataset) | Score | Elo, 95% interval |
|---|---|---|
| 64 | 69.3% | 108 to 176 |
| 128 | 70.6% | 119 to 188 |
| 256 | 63.0% | 61 to 125 |

The 256-unit network predicts best but plays worse than 128, most likely because it
is slower to compute, so the search sees less in the same time. The 64 and 128
networks are too close to separate with 400 games. 128 was chosen because it had
the best score and the lower error.

Final, with new openings: 128 units against the previous network, 2,000 games:
**1,248 wins, 269 draws, 483 losses, 69.1%.**

## Roughly how strong is it?

Measured against Stockfish limited to fixed Elo levels, with Stockfish always getting
0.2 seconds a move. These games also used the JavaScript copy, which is faster than
the Python engine:

| Engine's time per move | Games | Estimate on Stockfish's scale |
|---|---|---|
| 0.2 seconds | 144 | about 2100 (roughly 2000 to 2200) |
| 3 seconds | 43 | about 2660 (roughly 2500 to 2800) |

In the second row the engine had 15 times more time than its opponent, so that
number is generous. In the first, results did not fit one rating neatly: it scored
half the points at both 2100 and 2300, and overlooked some attacks on its own king.

## What this doesn't show

- The Elo figure compares two versions of this engine. Neither it nor the
  Stockfish estimate is a rating against people.
- Each network was trained once. A different random start would move the numbers a little.
- At longer thinking times, the balance between size and speed could change.
