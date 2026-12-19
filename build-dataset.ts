// build-dataset.ts - turn your blitz games into training rows for Maia2
// One row per move YOU played: the position before it, the move, both ratings, both clocks
// (as they stood when you had to move), the time control, the game date, the last move of each
// side, and which split the game belongs to (whole games go to one split, so test games stay unseen).
// Usage: npx tsx build-dataset.ts
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { Chess } from "chess.js";

const USER = "1900_rated";
const OUT_DIR = "data/train";
const OUT = `${OUT_DIR}/positions.csv`;

// Deterministic split from the game's link, so rebuilding gives the same split
function splitFor(id: string) {
  let h = 2166136261;
  for (let i = 0; i < id.length; i++) h = Math.imul(h ^ id.charCodeAt(i), 16777619) >>> 0;
  const r = h % 100;
  return r < 80 ? "train" : r < 90 ? "val" : "test";
}

function clockSeconds(comment: string | undefined): number | "" {
  const m = comment?.match(/%clk (\d+):(\d+):(\d+(?:\.\d+)?)/);
  return m ? Number(m[1]) * 3600 + Number(m[2]) * 60 + Number(m[3]) : "";
}

// "180" or "180+2" -> base seconds and increment
function timeControl(tc: string | undefined): { base: number | ""; inc: number | "" } {
  const m = tc?.match(/^(\d+)(?:\+(\d+))?$/);
  return m ? { base: Number(m[1]), inc: Number(m[2] ?? 0) } : { base: "", inc: "" };
}

const text = readFileSync("data/raw/blitz.pgn", "utf8");
const gameTexts = text.split(/\r?\n\r?\n(?=\[Event )/).filter((g) => g.trim().length > 0);

mkdirSync(OUT_DIR, { recursive: true });
const rows: string[] = [
  "game,split,board,move,active_elo,opponent_elo,ply,clock,opp_clock,base,inc,date,result,opp_last,my_last",
];
const counts = { train: 0, val: 0, test: 0 };
const gameCounts = { train: 0, val: 0, test: 0 };
let latest = { date: "", elo: 0 };

gameTexts.forEach((pgn, gi) => {
  const loaded = new Chess();
  try {
    loaded.loadPgn(pgn);
  } catch {
    return;
  }
  const h = loaded.getHeaders();
  const userColor = h.White === USER ? "w" : h.Black === USER ? "b" : null;
  if (!userColor) return;
  const userElo = Number(userColor === "w" ? h.WhiteElo : h.BlackElo);
  const oppElo = Number(userColor === "w" ? h.BlackElo : h.WhiteElo);
  if (!userElo || !oppElo) return;

  const day = (h.UTCDate ?? h.Date ?? "").replaceAll(".", "-");
  const stamp = `${day} ${h.UTCTime ?? ""}`;
  if (stamp > latest.date) latest = { date: stamp, elo: userElo };
  const { base, inc } = timeControl(h.TimeControl);

  // result from YOUR side: 1 win, 0 draw, -1 loss
  const res = h.Result === "1/2-1/2" ? 0 : (h.Result === "1-0") === (userColor === "w") ? 1 : -1;
  const split = splitFor(h.Link ?? h.Site + String(gi));
  gameCounts[split]++;

  // Clock comments are stored against the position AFTER each move. Before a move, the mover's
  // clock is the one shown after their own previous move (or the base time at the start), and the
  // opponent's clock is the one shown after the opponent's last move.
  const comments = new Map(loaded.getComments().map((c) => [c.fen, c.comment]));
  const replay = new Chess();
  const lastClock: Record<"w" | "b", number | ""> = { w: base, b: base };
  // The last move each side played (UCI), so the model knows what just happened on the board
  const lastMove: Record<"w" | "b", string> = { w: "", b: "" };
  loaded.history({ verbose: true }).forEach((m, ply) => {
    const before = replay.fen();
    const other = m.color === "w" ? "b" : "w";
    const mine = lastClock[m.color];
    const theirs = lastClock[other];
    const uci = m.from + m.to + (m.promotion ?? "");
    const oppLast = lastMove[other];
    const myLast = lastMove[m.color];
    replay.move(m.san);
    lastMove[m.color] = uci;
    const after = clockSeconds(comments.get(replay.fen()));
    if (after !== "") lastClock[m.color] = after;
    if (m.color !== userColor) return;
    rows.push([gi, split, before, uci, userElo, oppElo, ply, mine, theirs, base, inc, day, res, oppLast, myLast].join(","));
    counts[split]++;
  });
});

writeFileSync(OUT, rows.join("\n") + "\n");
console.log("games per split:", gameCounts);
console.log("moves per split:", counts);
console.log("your latest blitz rating in the data:", latest);
console.log(`written to ${OUT}`);
