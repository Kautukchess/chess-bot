# Results

Data: 3,215 of my chess.com blitz games (2020 to September 2025), 102,238 of my moves.
Latest blitz rating in the data: 1410.

## Move matching: does the bot play my move?

Scored on the 339 test games (10,916 moves) that were never used in training.
**Top-1** = the model's first choice is exactly the move I played.

| Phase | Moves | Original Maia2 | Trained on my games | Change |
|---|---|---|---|---|
| Opening (my first 12 moves) | 3,976 | 44.5% | **72.0%** | +27.5 |
| Middlegame | 2,538 | 51.3% | **53.9%** | +2.6 |
| Endgame (8 or fewer pieces besides kings and pawns) | 4,402 | 55.8% | **56.8%** | +0.9 |
| **All** | 10,916 | 50.7% | **61.6%** | +11.0 |

Top-3 (my move is among the model's three favourites): 76.7% → **86.7%**.

- The best of three epochs was epoch 2. Epoch 3 started to over-fit.
- Most of the gain is the opening repertoire, where I'm very consistent (1.d4 in 99% of White games).
  After the opening, the model plays like a ~1400 human with small personal adjustments.
- Shrinking the model for the browser (8-bit weights, 93 MB → 41 MB) costs 0.3 points (61.6% → 61.4%).

## Opening book

1,740 positions from my first 12 moves as each colour, moves played at least twice.

- As White: 1.d4 in 1,554 games.
- As Black against 1.e4: the French, 1...e6, in 1,007 games.
- As Black against 1.d4: 1...e6 (217) or 1...d5 (166).

## Blunder analysis

Stockfish 19 at depth 12. A blunder is a move that loses 2 pawns (200 centipawns) or more of evaluation.

| | |
|---|---|
| Blunders | 8,367 (8.2% of moves, about 2.6 per game) |
| Games with at least one blunder | 2,685 of 3,214 (84%) |
| By phase | opening 659 (8%), middlegame 3,635 (43%), endgame 4,073 (49%) |
| When already winning by 3+ pawns | 43% of blunders |
| Mate-related | 842 (10%), including 64 missed mates in one |

Caveats: depth 12 is shallow, time pressure isn't modelled, and a drop from +9 to +6 counts as a
blunder even though the game is still won.
