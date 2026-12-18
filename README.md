# Chess Lab: a chess bot that plays like me

A chess bot trained on my own chess.com blitz games. It opens like me, from an opening book built from
my games, and plays the rest of the game with a [Maia2](https://github.com/CSSLab/maia2) model
fine-tuned on my moves. The model runs entirely in the browser.

On games it never saw during training, the trained bot picks **exactly my move 61.6% of the time**,
up from 50.7% for the original Maia2. See [docs/results.md](docs/results.md).

## How the bot chooses a move

```
position
  │
  ├─ 1. In my opening book?  → play one of my moves, weighted by how often I played it
  ├─ 2. Otherwise            → trained Maia2 model in the browser (ONNX Runtime Web)
  │                            → keep legal moves, pick my likely move (sometimes a close second)
  └─ 3. Model can't load?    → Stockfish at my rating (local engine server)
```

The board also has a plain **Stockfish** opponent at a chosen strength (1320 to 2000).

## Project layout

| Path | What it is |
|---|---|
| `download-games.ts` | Downloads all games of one time control from chess.com into one PGN file |
| `chess-stats.ts` | Quick stats for recent games: results, openings, latest rating |
| `analyze.ts` | Blunder analysis: evaluates every one of my moves with Stockfish |
| `build-book.ts` | Builds the opening book (`board-test/public/book.json`) from my games |
| `build-dataset.ts` | Turns my games into training rows (`data/train/positions.csv`), split by game |
| `engine-server.ts` | Local HTTP server: Stockfish at a chosen rating (`POST /move`, port 8787) |
| `chess-bot/` | Training kit for Google Colab: `maia_finetune.py` and the notebook |
| `eval_model.py` | Compares original vs trained model by game phase, then shrinks the model for the browser |
| `board-test/` | The board app (Vite + React): play against the bot. See [board-test/README.md](board-test/README.md) |
| `docs/` | [Training guide](docs/training.md) and [results](docs/results.md) |

Not in git (rebuilt by the scripts or downloaded): `data/`, `results/`, `models/`, `stockfish/`,
`.venv/`, `node_modules/`. The small browser model `board-test/public/models/maia2_kautuk.int8.onnx`
(41 MB) **is** committed so the app runs from a fresh clone.

## Requirements

- Node.js 20 or newer
- Python 3.10 to 3.12, only for `eval_model.py` and local training runs
- Stockfish 19, only for `analyze.ts` and `engine-server.ts`:
  download `stockfish-windows-x86-64-universal.zip` from the
  [official releases](https://github.com/official-stockfish/Stockfish/releases) and unzip it so the
  engine is at `stockfish/stockfish/stockfish-windows-x86-64-universal.exe`
  (on macOS or Linux, change the `ENGINE` constant in both scripts)

## Play against the bot

```bash
cd board-test
npm install
npm run dev          # http://localhost:5173
```

The trained bot needs nothing else. For the Stockfish opponent, draw offers and the fallback,
also start the engine server from the project root:

```bash
npm install
npm run engine       # http://localhost:8787
```

## Rebuild everything from scratch

Run from the project root after `npm install`. The username is set in each script (`USER`).

| Step | Command | Output | Time |
|---|---|---|---|
| 1. Download games | `npm run download -- 1900_rated blitz` | `data/raw/blitz.pgn` | ~2 min |
| 2. Blunder analysis (optional) | `npm run analyze` (env `GAMES`, `DEPTH`) | `results/` | ~1.5 h engine time for 3,200 games |
| 3. Opening book | `npm run book` | `board-test/public/book.json` | ~3 min |
| 4. Training data | `npm run dataset` | `data/train/positions.csv` | ~2 min |
| 5. Fine-tune Maia2 | Google Colab, see [docs/training.md](docs/training.md) | `models/maia2_kautuk.{pt,onnx}` | ~30 min |
| 6. Evaluate and shrink | `.venv/Scripts/python eval_model.py` | `models/eval_by_phase.json`, browser model in `board-test/public/models/` | ~5 min |

Python setup for step 6:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # macOS/Linux: .venv/bin/python
```

## Known limits

- **First visit downloads about 56 MB** (41 MB model + 15 MB runtime). It's cached afterwards.
- **Stockfish needs the local engine server**, so the Stockfish opponent and draw offers only work
  on this machine. Publishing needs Stockfish in the browser (WebAssembly) instead.
- After the opening, the trained model is only slightly closer to my play than original Maia2
  (+2.6 points in middlegames, +0.9 in endgames). Most of the gain is my opening repertoire.

## Credits

- [Maia2](https://github.com/CSSLab/maia2) (MIT) by the University of Toronto CSSLab: the human-like
  chess model this bot is fine-tuned from
- [Stockfish](https://stockfishchess.org/) (GPL-3.0): analysis and the engine opponent, used as a separate program
- [chess.js](https://github.com/jhlywa/chess.js), [react-chessboard](https://github.com/Clariity/react-chessboard),
  [ONNX Runtime Web](https://onnxruntime.ai/)
- Game data: my own games via the [chess.com public API](https://www.chess.com/news/view/published-data-api)
