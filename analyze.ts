// analyze.ts - find your blunders in blitz games with Stockfish
// Usage (macOS/Linux): GAMES=20 DEPTH=12 npx tsx analyze.ts   (GAMES=0 means all)
// Usage (Windows PowerShell): $env:GAMES=20; $env:DEPTH=12; npx tsx analyze.ts
import { readFileSync, writeFileSync, appendFileSync, mkdirSync, existsSync, unlinkSync } from "node:fs";
import { spawn } from "node:child_process";
import { Chess } from "chess.js";
import { enginePath } from "./engine-path";

const USER = "1900_rated";
const ENGINE = enginePath();
const DEPTH = Number(process.env.DEPTH ?? 12);
const LIMIT = Number(process.env.GAMES ?? 0);
const BLUNDER_CP = 200; // a move that loses 2 pawns or more counts as a blunder
const OUT_DIR = "results";

mkdirSync(OUT_DIR, { recursive: true });
const OUT = `${OUT_DIR}/blunders.jsonl`;
if (existsSync(OUT)) unlinkSync(OUT);

// ---------- Stockfish over UCI ----------
const proc = spawn(ENGINE, [], { stdio: ["pipe", "pipe", "ignore"] });
proc.stdin.write("uci\nsetoption name Threads value 1\nsetoption name Hash value 256\nisready\n");

type EvalResult = { cp: number; best: string }; // cp is from WHITE's point of view
let pending: { fen: string; resolve: (r: EvalResult) => void } | null = null;
let lastCp = 0;
let buf = "";

proc.stdout.on("data", (chunk: Buffer) => {
  buf += chunk.toString();
  let nl: number;
  while ((nl = buf.indexOf("\n")) >= 0) {
    const line = buf.slice(0, nl).trim();
    buf = buf.slice(nl + 1);
    if (!pending) continue;
    if (line.startsWith("info ") && line.includes(" score ")) {
      const m = line.match(/ score (cp|mate) (-?\d+)/);
      if (m) {
        const n = Number(m[2]);
        // engine scores are from the side to move; convert to white's point of view
        const sideToMove = pending.fen.split(" ")[1];
        let v = m[1] === "cp" ? n : n > 0 ? 10000 - 10 * n : n < 0 ? -10000 - 10 * n : 0;
        lastCp = sideToMove === "w" ? v : -v;
      }
    } else if (line.startsWith("bestmove")) {
      const best = line.split(" ")[1];
      const p = pending;
      pending = null;
      p.resolve({ cp: lastCp, best });
    }
  }
});

function evalFen(fen: string): Promise<EvalResult> {
  return new Promise((resolve) => {
    lastCp = 0;
    pending = { fen, resolve };
    proc.stdin.write(`position fen ${fen}\ngo depth ${DEPTH}\n`);
  });
}

// ---------- helpers ----------
function uciToSan(fen: string, uci: string): string {
  if (!uci || uci === "(none)") return "";
  try {
    const mv = new Chess(fen).move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] as any });
    return mv.san;
  } catch {
    return uci;
  }
}

// endgame = 8 or fewer knights, bishops, rooks and queens left on the board
function isEndgame(fen: string): boolean {
  const board = fen.split(" ")[0];
  const pieces = (board.match(/[nbrqNBRQ]/g) ?? []).length;
  return pieces <= 8;
}

// ---------- main ----------
const text = readFileSync("data/raw/blitz.pgn", "utf8");
const gameTexts = text.split(/\r?\n\r?\n(?=\[Event )/).filter((g) => g.trim().length > 0);
const games = LIMIT > 0 ? gameTexts.slice(0, LIMIT) : gameTexts;

const started = Date.now();
let userMoves = 0;
let analysedGames = 0;
const byPhase: Record<string, number> = { opening: 0, middlegame: 0, endgame: 0 };
const byColor: Record<string, number> = { w: 0, b: 0 };
const worst: any[] = [];

for (let gi = 0; gi < games.length; gi++) {
  const loaded = new Chess();
  try {
    loaded.loadPgn(games[gi]);
  } catch {
    continue;
  }
  const headers = loaded.getHeaders();
  const userColor = headers.White === USER ? "w" : headers.Black === USER ? "b" : null;
  if (!userColor) continue;

  const hist = loaded.history({ verbose: true });
  const replay = new Chess();
  const fens: string[] = [replay.fen()];
  for (const m of hist) {
    replay.move(m.san);
    fens.push(replay.fen());
  }

  // evaluate every position once (white's point of view)
  const evals: number[] = [];
  const bests: string[] = [];
  for (const fen of fens) {
    const pos = new Chess(fen);
    if (pos.isGameOver()) {
      evals.push(pos.isCheckmate() ? (pos.turn() === "w" ? -10000 : 10000) : 0);
      bests.push("");
    } else {
      const r = await evalFen(fen);
      evals.push(r.cp);
      bests.push(r.best);
    }
  }

  analysedGames++;
  for (let i = 0; i < hist.length; i++) {
    const m = hist[i];
    if (m.color !== userColor) continue;
    userMoves++;
    const before = evals[i];
    const after = evals[i + 1];
    // how much the move lost, from YOUR point of view
    const loss = userColor === "w" ? before - after : after - before;
    if (loss < BLUNDER_CP) continue;

    const ply = i + 1;
    const phase = ply <= 20 ? "opening" : isEndgame(fens[i]) ? "endgame" : "middlegame";
    byPhase[phase]++;
    byColor[userColor]++;

    const entry = {
      game: gi + 1,
      moveNo: Math.ceil(ply / 2),
      color: userColor,
      played: m.san,
      best: uciToSan(fens[i], bests[i]),
      lossCp: Math.round(loss),
      phase,
      evalBeforeCp: Math.round(userColor === "w" ? before : -before),
      fenBefore: fens[i],
    };
    appendFileSync(OUT, JSON.stringify(entry) + "\n");
    worst.push(entry);
  }

  if (analysedGames % 100 === 0) {
    const mins = ((Date.now() - started) / 60000).toFixed(1);
    console.log(`${analysedGames} games analysed, ${worst.length} blunders so far, ${mins} min elapsed`);
  }
}

worst.sort((a, b) => b.lossCp - a.lossCp);
const summary = {
  gamesAnalysed: analysedGames,
  userMoves,
  blunders: worst.length,
  blunderRatePct: userMoves ? Number(((worst.length / userMoves) * 100).toFixed(2)) : 0,
  blundersByPhase: byPhase,
  blundersByColor: byColor,
  depth: DEPTH,
  blunderThresholdCp: BLUNDER_CP,
  top20: worst.slice(0, 20),
  minutes: Number(((Date.now() - started) / 60000).toFixed(1)),
};
writeFileSync(`${OUT_DIR}/summary.json`, JSON.stringify(summary, null, 2));
console.log(JSON.stringify({ ...summary, top20: undefined }, null, 2));

proc.kill();
