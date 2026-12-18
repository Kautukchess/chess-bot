# Board app

Play chess against the bot trained on my games, or against Stockfish. Vite + React 19 + TypeScript,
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

For the Stockfish opponent, draw offers and the fallback, start the engine server from the project
root: `npm run engine`.

## Features

- **Opponents:** the trained bot (opening book → trained model → Stockfish fallback), or Stockfish at 1320 to 2000
- **Moves:** drag and drop or click-to-move with legal-move dots; promotion picker
- **Game:** optional 3 or 5 minute clocks, resign, draw offers, undo (takes back your move and the bot's reply)
- **Board:** flip, right-click square marks, last-move and check highlights, three colour themes,
  two piece sets, animation speed
- **Layout:** fits one screen on desktop; stacks and scrolls on phones and very short windows.
  Motion respects `prefers-reduced-motion`.

The bot's bar shows where its last move came from: opening book, trained model, or Stockfish.

## Files

| Path | Purpose |
|---|---|
| `src/App.tsx` | Game state, bot turn, clocks, board and panels |
| `src/maia.ts` | Loads the model, encodes positions like Maia2's Python code, picks a human-like move |
| `src/App.css`, `src/index.css` | Styles |
| `public/book.json` | Opening book, built by `build-book.ts` |
| `public/models/maia2_kautuk.int8.onnx` | Trained model, 8-bit weights (41 MB) |
| `public/models/moves.json` | Model output index → move in UCI notation |
| `scripts/copy-ort.mjs` | Copies the ONNX Runtime `.wasm` into `public/ort/` |

## How the model is called

`maiaMoves(game, eloSelf, eloOppo)` in `src/maia.ts`:

1. If Black is to move, mirror the position so the mover is always White (as Maia2 does).
2. Encode it as 18 planes of 8×8: 12 piece planes, side to move, 4 castling rights, en passant.
3. Run the model with both ratings bucketed into Maia2's 11 rating groups.
4. Softmax over the legal moves only; mirror the moves back for Black.

`pickHumanMove` then samples among moves with at least a quarter of the top move's probability,
so the bot varies its play but never picks moves it thinks I'd rarely play.
