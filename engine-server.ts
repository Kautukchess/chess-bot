// engine-server.ts - local server that asks Stockfish for a move at a chosen strength
// Run: npx tsx engine-server.ts   (listens on http://localhost:8787)
import { createServer } from "node:http";
import { spawn } from "node:child_process";

const ENGINE = "stockfish/stockfish/stockfish-windows-x86-64-universal.exe";
const PORT = 8787;
const DEFAULT_ELO = 1550;
const MOVETIME_MS = 800;

// Ask Stockfish for one move and its evaluation (cp, from the side to move's view).
// Stockfish is limited to the given rating (UCI_Elo).
function bestMove(fen: string, elo: number): Promise<{ uci: string; cp: number }> {
  return new Promise((resolve, reject) => {
    const engine = spawn(ENGINE, [], { stdio: ["pipe", "pipe", "ignore"] });
    let out = "";
    engine.stdout.on("data", (chunk) => {
      out += chunk.toString();
      const m = out.match(/bestmove (\S+)/);
      if (m) {
        // the last score reported before the move is the evaluation
        const scores = [...out.matchAll(/ score (cp|mate) (-?\d+)/g)];
        let cp = 0;
        if (scores.length) {
          const [, kind, value] = scores[scores.length - 1];
          const n = Number(value);
          cp = kind === "cp" ? n : n > 0 ? 10000 - 10 * n : n < 0 ? -10000 - 10 * n : 0;
        }
        engine.stdin.write("quit\n");
        resolve({ uci: m[1], cp });
      }
    });
    engine.on("error", reject);
    engine.on("exit", () => {
      if (!/bestmove/.test(out)) reject(new Error("engine exited without a move"));
    });
    engine.stdin.write(
      [
        "uci",
        "setoption name UCI_LimitStrength value true",
        `setoption name UCI_Elo value ${elo}`,
        "setoption name Threads value 1",
        "setoption name Hash value 64",
        "isready",
        `position fen ${fen}`,
        `go movetime ${MOVETIME_MS}`,
      ].join("\n") + "\n",
    );
  });
}

createServer(async (req, res) => {
  // allow the Vite dev page (a different port) to call this server
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  if (req.method === "OPTIONS") return res.end();

  if (req.method !== "POST" || req.url !== "/move") {
    res.statusCode = 404;
    return res.end("Not found");
  }

  let body = "";
  for await (const chunk of req) body += chunk;

  try {
    const { fen, elo = DEFAULT_ELO } = JSON.parse(body);
    if (typeof fen !== "string" || fen.split(" ").length < 4) throw new Error("bad fen");
    const { uci, cp } = await bestMove(fen, Number(elo));
    res.setHeader("Content-Type", "application/json");
    res.end(JSON.stringify({ uci, cp, elo: Number(elo) }));
  } catch (err) {
    res.statusCode = 400;
    res.end(JSON.stringify({ error: String(err) }));
  }
}).listen(PORT, () => console.log(`Engine server on http://localhost:${PORT}`));
