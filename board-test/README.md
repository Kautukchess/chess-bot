# Board app

Play chess against a bot that plays like me, trained on my games. Vite + React 19 + TypeScript,
with [react-chessboard](https://github.com/Clariity/react-chessboard) for the board,
[chess.js](https://github.com/jhlywa/chess.js) for the rules and
[ONNX Runtime Web](https://onnxruntime.ai/) to run the trained model in the browser.

## Run

```bash
npm install
npm run dev       # http://localhost:5173
npm run build     # production build in dist/
npm run lint
```

`predev` and `prebuild` run `scripts/copy-ort.mjs`, which copies the ONNX Runtime WebAssembly file
from `node_modules` into `public/ort/` so it always matches the installed version.

`scripts/copy-ort.mjs` also copies Stockfish 19 lite (single-threaded WebAssembly, from the
`stockfish` npm package) into `public/engine/`. Stockfish works behind the scenes only, for draw offers and
as a backup if the model can't load. It runs in the browser, so no engine server is needed.

## Features

- **Opponent:** one bot that plays like me (opening book → trained model → Stockfish backup)
- **Bot timing:** with a clock, the bot spends a share of its remaining time per move, faster from the book
- **Moves:** drag and drop or click-to-move with legal-move dots; promotion picker
- **Game:** optional 3 or 5 minute clocks, resign, draw offers, undo (takes back your move and the bot's reply)
- **Board:** flip, right-click square marks, last-move and check highlights, three colour themes,
  two piece sets, animation speed
- **Layout:** fits one screen with no scrolling. On phones every option is in a bottom menu (Menu
  button), and a phone held sideways puts the bars beside the board.
  Motion respects `prefers-reduced-motion`.

While the bot thinks, its avatar breathes and three dots rise in turn (no motion with reduced-motion settings).

## Files

| Path | Purpose |
|---|---|
| `src/App.tsx` | Game state, bot turn, clocks, board and panels |
| `src/maia.ts` | Talks to the model worker, builds the clock input, picks a human-like move |
| `src/maia.worker.ts` | Web Worker: downloads the model with progress, encodes positions like the Python training code, runs it |
| `src/stockfish.ts` | Stockfish in a Web Worker: a backup move, or a full-strength evaluation for draw offers |
| `src/App.css`, `src/index.css` | Styles |
| `public/book.json` | Opening book, built by `build-book.ts` |
| `public/models/maia2_kautuk.int8.onnx` | Trained model, 8-bit weights (39 MB) |
| `public/models/moves.json` | Model output index → move in UCI notation |
| `public/models/model-info.json` | Which inputs the model takes (22 planes, clock), written by `eval_model.py` |
| `scripts/copy-ort.mjs` | Copies the ONNX Runtime `.wasm` into `public/ort/` and Stockfish into `public/engine/` |

## How the model is called

`maiaMoves(game, eloSelf, eloOppo, clock)` in `src/maia.ts`, run in `src/maia.worker.ts`:

1. If Black is to move, mirror the position so the mover is always White (as Maia2 does).
2. Encode it as 22 planes of 8×8: 12 piece planes, side to move, 4 castling rights, en passant,
   then the from and to squares of the opponent's last move and of the bot's own last move.
3. Add the clock input: both clocks as a share of the base time, and a flag under 20 seconds.
   Without a clock, both sides count as having 60% of 3 minutes left.
4. Run the model with both ratings bucketed into Maia2's 11 rating groups.
5. Softmax over the legal moves only; mirror the moves back for Black.

`pickHumanMove` then draws a move with these probabilities, leaving out moves under 1% (`MIN_PROB`).
The bot so plays my likely move most of the time, and my unusual moves and mistakes about as often as
I do. See [../docs/results.md](../docs/results.md).
