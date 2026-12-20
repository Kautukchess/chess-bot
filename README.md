# Chess Lab: a chess bot that plays like me

A chess bot trained on my own chess.com blitz games. It opens like me, from an opening book built from
my games, and plays the rest of the game with a [Maia2](https://github.com/CSSLab/maia2) model
fine-tuned on my moves, my clock and the last move of each side. Everything runs in the browser:
the model, and Stockfish for draw offers.

On games it never saw during training, the model's first choice is **exactly my move 62.3% of the
time** (original Maia2: 49.7%), and **my move is in its top 3 86.8% of the time** (original: 76.3%).
See [docs/results.md](docs/results.md).

## How the bot chooses a move

```
position
  │
  ├─ 1. In my opening book?  → play one of my moves, weighted by how often I played it
  ├─ 2. Otherwise            → trained Maia2 model on the server (Vercel Python function),
  │                            or in the browser if the server can't answer
  │                            → draw a legal move with my probabilities, mistakes included,
  │                              given the board, both clocks and the last move of each side
  └─ 3. Model can't load?    → Stockfish at my rating (WebAssembly, in the browser)
```

With a clock, the bot spends a share of its remaining time on each move, like a human in blitz.
Stockfish never plays as an opponent of its own: it only judges draw offers (full strength) and
steps in if the model can't load.

## Project layout

| Path | What it is |
|---|---|
| `download-games.ts` | Downloads all games of one time control from chess.com into one PGN file |
| `chess-stats.ts` | Quick stats for recent games: results, openings, latest rating |
| `analyze.ts` | Blunder analysis: evaluates every one of my moves with Stockfish |
| `build-book.ts` | Builds the opening book (`board-test/public/book.json`) from my games |
| `build-dataset.ts` | Turns my games into training rows (`data/train/positions.csv`): position, move, ratings, both clocks, time control, date, last moves; split by game |
| `engine-path.ts` | Finds the Stockfish program on Windows, macOS or Linux (or `STOCKFISH_PATH`) |
| `engine-server.ts` | Optional local HTTP server: Stockfish at a chosen rating (`POST /move`, 127.0.0.1:8787). The app no longer needs it |
| `chess-bot/` | Training: `maia_finetune.py` (Mac GPU, NVIDIA GPU or CPU), `sweep.sh` for several runs, and the Colab notebook |
| `eval_model.py` | Scores original Maia2, the previous and the new model on the test games, then shrinks the new one for the browser |
| `board-test/` | The board app (Vite + React): play against the bot. See [board-test/README.md](board-test/README.md) |
| `docs/` | [Training guide](docs/training.md) and [results](docs/results.md) |

Not in git (rebuilt by the scripts or downloaded): `data/`, `results/`, `models/`, `stockfish/`,
`.venv/`, `node_modules/`. The small browser model `board-test/public/models/maia2_kautuk.int8.onnx`
(39 MB) **is** committed, with `moves.json` and `model-info.json`, so the app runs from a fresh clone.

## Requirements

- Node.js 20 or newer
- Python 3.9 or newer, only for training and `eval_model.py`
- Stockfish 19, only for `analyze.ts` and `engine-server.ts` (the app uses its own WebAssembly copy).
  Either `brew install stockfish`, or unzip the
  [official release](https://github.com/official-stockfish/Stockfish/releases) into `stockfish/stockfish/`
  (`engine-path.ts` lists the expected file names), or set `STOCKFISH_PATH`.

## Play against the bot

```bash
cd board-test
npm install
npm run dev          # http://localhost:5173
```

Without the move server, the page runs the model in the browser instead. To use the server
locally, also run `../.venv/Scripts/python api/move.py` in `board-test/` (`npm run dev` proxies
`/api` to it). To publish on Vercel (site and `/api/move` in one project), see
[docs/deploy.md](docs/deploy.md).

## Rebuild everything from scratch

Run from the project root after `npm install`. The username is set in each script (`USER`).

| Step | Command | Output | Time |
|---|---|---|---|
| 1. Download games | `npm run download -- 1900_rated blitz` | `data/raw/blitz.pgn` | ~2 min |
| 2. Blunder analysis (optional) | `GAMES=0 DEPTH=12 npm run analyze` | `results/` | ~1.5 h engine time for 3,200 games |
| 3. Opening book | `npm run book` | `board-test/public/book.json` | ~3 min |
| 4. Training data | `npm run dataset` | `data/train/positions.csv` | ~2 min |
| 5. Fine-tune Maia2 | see below, or Colab ([docs/training.md](docs/training.md)) | `models/maia2_kautuk.pt` | ~3 min on an M3 Pro GPU |
| 6. Evaluate and shrink | `.venv/bin/python eval_model.py` | `results/eval.json`, browser model in `board-test/public/models/` | ~5 min |

Python setup and training on this computer (macOS/Linux; on Windows use `.venv/Scripts/python`):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python chess-bot/maia_finetune.py --data data/train/positions.csv --epochs 2 --lr 1e-4 \
  --out models/maia2_kautuk.pt --save-root models/maia2_original
```

## Known limits

- **The model runs on a Vercel function**, so visitors download about 1 MB. The first move after a
  quiet spell waits for the function to start (a cold start). If the server can't answer, the page
  downloads the model instead (about 36 MB compressed, with a progress bar, cached afterwards).
- **Top-3 levels off at about 87%.** Training tweaks, the clock and last-move inputs, and averaging
  several models all landed within a point of each other (see [docs/results.md](docs/results.md)).
- Recent games are few (36 in 2026), so the bot mostly reflects how I played over 2020 to 2025.
  Re-run steps 1, 3, 4, 5 and 6 after playing more games.

## Credits

- [Maia2](https://github.com/CSSLab/maia2) (MIT) by the University of Toronto CSSLab: the human-like
  chess model this bot is fine-tuned from
- [Stockfish](https://stockfishchess.org/) (GPL-3.0): analysis and the engine opponent. The browser
  copy is [stockfish.js](https://github.com/nmrugg/stockfish.js) (GPL-3.0), loaded as a separate file
- [chess.js](https://github.com/jhlywa/chess.js), [react-chessboard](https://github.com/Clariity/react-chessboard),
  [ONNX Runtime Web](https://onnxruntime.ai/)
- Game data: my own games via the [chess.com public API](https://www.chess.com/news/view/published-data-api)
