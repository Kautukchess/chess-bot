# Deploying the board app to Vercel

One Vercel project serves both parts of `board-test/`:

- the **Vite site** (the board), as static files
- the **Python function** `api/move.py` at `/api/move`, which runs the trained model on the server

Visitors don't download the model: each bot move is a small request to `/api/move`. If the function
can't answer, the page downloads the same model once and runs it in the browser instead, so the bot
keeps working (see `src/maia.ts`).

## One-time setup

1. Push this repository to GitHub (it is `Kautukchess/chess-bot`).
2. Go to [vercel.com/new](https://vercel.com/new) and import the repository.
3. Set **Root Directory** to `board-test`. Vercel detects Vite for the site (build `npm run build`,
   output `dist`) and Python for `api/move.py` (packages from `board-test/requirements.txt`,
   Python version from `board-test/.python-version`).
4. Click **Deploy**.

After that, every push to `main` deploys again, and every other branch gets a preview URL.

## Served at /play on the portfolio

The app is built to live under `/play/` (`base` in `vite.config.ts`). The portfolio
(`Kautukchess/kautuk-portfolio`) forwards `/play` and `/play/*` to this project with a rewrite in
its `next.config.ts`, so visitors play at `https://kautuk-portfolio.vercel.app/play` and never leave
the portfolio's domain. On this project's own domain, the rewrite in `vercel.json` maps `/play/*`
back to the files and the function, so `https://chess-bot-alpha.vercel.app/` keeps working too.

Deploy this project first, then the portfolio: the portfolio's `/play` only works once this
project serves `/play/*`.

## Check the deployment

Replace the address with your deployment's URL:

```bash
curl https://<your-app>.vercel.app/api/move
# {"ok": true}

curl -X POST https://<your-app>.vercel.app/api/move -H "Content-Type: application/json" \
  -d '{"fen":"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1","eloSelf":1400,"eloOppo":1400,"clock":[0.6,0.8,0.6,0,0],"oppLast":"e2e4","myLast":""}'
# {"moves": [{"uci": "e7e6", "prob": 0.999...}, ...]}
```

Then open the site, play a few moves, and check in the browser's Network tab that the bot's moves
come from `/api/move` and no `.onnx` file is downloaded.

## How it fits Vercel's limits

| Limit | This function |
|---|---|
| Python bundle: 500 MB uncompressed | About 155 MB (Python packages about 115 MB, model 38 MB) |
| Files bundled | Everything reachable from `board-test/`, minus `excludeFiles` in `vercel.json` |
| Time per move | About 60 ms of CPU once warm |

The first request after a quiet spell starts a new function instance (a cold start: Python starts and
the model loads). The page sends a `GET /api/move` as soon as it opens, so the function is usually
awake by the time the opening book runs out. A request waits up to 12 seconds before the page
switches to the browser model.

## Running the server locally

```bash
cd board-test
../.venv/Scripts/python api/move.py   # macOS/Linux: ../.venv/bin/python api/move.py
npm run dev                           # in a second terminal; /api is proxied to the Python server
```

Without the Python server running, `npm run dev` still works: the page falls back to the browser model.

## If the bundle is ever too big

- Check the build log for the function size.
- Exclude more files in `vercel.json` (`excludeFiles`).
- Or move `api/move.py` to Google Cloud Run (it is a plain Python program) and point `SERVER_URL`
  in `src/maia.ts` at it.
