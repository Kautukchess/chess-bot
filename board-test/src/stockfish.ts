// stockfish.ts - Stockfish 19 (lite, single-threaded WebAssembly) running in a Web Worker.
// Used for the Stockfish opponent, draw offers, and as a backup if the trained model can't load.
// Free and runs in the player's browser: no engine server needed.
const ENGINE_URL = `${import.meta.env.BASE_URL}engine/stockfish-19-lite-single.js`;

let worker: Worker | null = null;
let listener: ((line: string) => void) | null = null;
let queue: Promise<unknown> = Promise.resolve();

function engine() {
  if (!worker) {
    worker = new Worker(ENGINE_URL);
    worker.onmessage = (e: MessageEvent<string>) => listener?.(String(e.data));
    worker.postMessage("uci");
  }
  return worker;
}

// Send commands, then collect output until a line matches `done`
function run(commands: string[], done: RegExp, timeoutMs: number): Promise<string[]> {
  const job = () =>
    new Promise<string[]>((resolve, reject) => {
      const lines: string[] = [];
      const timer = setTimeout(() => {
        listener = null;
        engine().postMessage("stop");
        reject(new Error("Stockfish took too long"));
      }, timeoutMs);
      listener = (line) => {
        lines.push(line);
        if (done.test(line)) {
          clearTimeout(timer);
          listener = null;
          resolve(lines);
        }
      };
      const w = engine();
      for (const c of commands) w.postMessage(c);
    });
  // one search at a time: each job waits for the previous one
  const next = queue.then(job, job);
  queue = next.catch(() => {});
  return next;
}

// Last score before "bestmove", from the side to move's point of view, in centipawns
function lastScore(lines: string[]) {
  let cp = 0;
  for (const l of lines) {
    const m = l.match(/ score (cp|mate) (-?\d+)/);
    if (m) {
      const n = Number(m[2]);
      cp = m[1] === "cp" ? n : n > 0 ? 10000 - 10 * n : -10000 - 10 * n;
    }
  }
  return cp;
}

// A move at a limited strength (UCI_Elo, Stockfish's own scale, 1320 and up)
export async function stockfishMove(fen: string, elo: number, movetimeMs = 800) {
  const lines = await run(
    [
      "setoption name UCI_LimitStrength value true",
      `setoption name UCI_Elo value ${Math.max(1320, Math.round(elo))}`,
      `position fen ${fen}`,
      `go movetime ${movetimeMs}`,
    ],
    /^bestmove /,
    movetimeMs + 10_000,
  );
  const best = lines[lines.length - 1].split(" ")[1];
  return { uci: best, cp: lastScore(lines) };
}

// Full-strength evaluation (used to decide draw offers), from the side to move's point of view
export async function stockfishEval(fen: string, depth = 12) {
  const lines = await run(
    ["setoption name UCI_LimitStrength value false", `position fen ${fen}`, `go depth ${depth}`],
    /^bestmove /,
    15_000,
  );
  return lastScore(lines);
}
