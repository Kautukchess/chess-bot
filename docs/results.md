# Results

Data: 3,251 of my chess.com blitz games (March 2020 to December 2026), 103,521 of my moves.
Rating in the data: about 1245 in 2020, about 1400 now (latest 1395). FIDE rating 1550 (label only).

Games per year: 2020: 1,261 · 2021: 678 · 2022: 421 · 2023: 149 · 2024: 133 · 2025: 540 · 2026: 36.

## Move matching: does the bot play my move?

Scored on the 321 test games (10,101 moves) that were never used in training.
**Top-1** = the model's first choice is exactly the move I played.
**Top-3** = the move I played is among the model's three favourites.

| Model | Top-1 | Top-3 |
|---|---|---|
| Original Maia2 (blitz) | 49.7% | 76.3% |
| **Current model** (browser, 8-bit) | **62.3%** | **86.8%** |

By phase and clock (current model):

| | Moves | Top-1 | Top-3 |
|---|---|---|---|
| Opening (first 12 moves each) | 3,739 | 72.2% | 92.4% |
| Middlegame | 2,485 | 55.6% | 82.8% |
| Endgame (8 or fewer pieces besides kings and pawns) | 3,877 | 57.1% | 84.0% |
| My clock under 20 s | 796 | 53.0% | 82.4% |
| 20 to 60 s | 871 | 57.6% | 84.6% |
| 1 to 2 min | 1,945 | 58.7% | 84.7% |
| Over 2 min | 6,489 | 65.2% | 88.3% |

Full numbers are in `results/eval.json` (rebuilt by `eval_model.py`).

### What was tried (December 2026, Apple M3 Pro GPU, ~70 s per epoch)

All runs: Maia2 blitz plus a clock input and the last move of each side, loss over legal moves only,
best epoch chosen by validation top-3. Test scores:

| Run | Change | Top-1 | Top-3 |
|---|---|---|---|
| A | clock, recent games weighted (half-life 1 year) | 60.7% | 86.2% |
| B | + last-move planes | 60.9% | 86.1% |
| C | all games weighted equally | 62.1% | 86.9% |
| D | lower learning rate (3e-5) | 60.5% | 85.7% |
| **E** | **equal weights, learning rate 1e-4, 2 epochs (shipped)** | **62.2%** | **87.0%** |
| F | + label smoothing 0.1 | 62.2% | 87.0% |
| G | C with another seed | 61.9% | 87.1% |
| C+E+G | average of three models | 62.0% | 87.0% |

- **Weighting recent games hurt.** Only 576 games are from 2025 and later, so weighting them cut the
  data to about a quarter of its effective size. The rating input already tells the model which era a
  game is from, and the app always passes my current rating.
- **The clock and last-move inputs changed little** (under 1 point), and averaging models added nothing.
  This approach levels off at about **87% top-3**. Reaching 90% would need much more data or a newer
  base model.
- **Correction:** the previous model scored 64.6% / 88.4% on these test games but only 61.6% / 86.7%
  on its own test games. It scored the same on every split, so it had very likely trained on most of
  today's test games: its game split did not match the one the scripts make now. The comparable
  starting point was about 61.6% / 86.7%.

## How the app picks moves

The bot draws a move with the model's probabilities, so it makes my kind of mistakes too. Moves under
1% are left out (`MIN_PROB` in `board-test/src/maia.ts`).

| Rule | Bot plays exactly my move | My move can never be played |
|---|---|---|
| Old: only moves with at least 25% of the favourite's probability | 60.4%* | 15.9%* |
| **New: any move with at least 1%** | 53.5% | **3.0%** |

\* measured on the old test split with the old model.

The new rule matches my exact move a little less often because it no longer cuts out my unusual
moves and mistakes: those are now played about as often as I play them.

## Opening book

1,750 positions from my first 12 moves as each colour, moves played at least twice (3,250 games).

- As White: 1.d4 in 1,568 games.
- As Black against 1.e4: the French, 1...e6, in 1,018 games.
- As Black against 1.d4: 1...e6 (220) or 1...d5 (167).

## Blunder analysis

From the earlier run (3,214 games to September 2025). Stockfish 19 at depth 12. A blunder is a move
that loses 2 pawns (200 centipawns) or more of evaluation.

| | |
|---|---|
| Blunders | 8,367 (8.2% of moves, about 2.6 per game) |
| Games with at least one blunder | 2,685 of 3,214 (84%) |
| By phase | opening 659 (8%), middlegame 3,635 (43%), endgame 4,073 (49%) |
| When already winning by 3+ pawns | 43% of blunders |
| Mate-related | 842 (10%), including 64 missed mates in one |

Caveats: depth 12 is shallow, time pressure isn't modelled, and a drop from +9 to +6 counts as a
blunder even though the game is still won.
