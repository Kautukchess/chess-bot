// build-dataset.ts - turn your blitz games into training rows for Maia2
// One row per move YOU played: the position before it, the move, both ratings, your clock,
// and which split the game belongs to (whole games go to one split, so test games stay unseen).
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

function clockSeconds(comment: string | undefined) {
  const m = comment?.match(/%clk (\d+):(\d+):(\d+(?:\.\d+)?)/);
  return m ? Number(m[1]) * 3600 + Number(m[2]) * 60 + Number(m[3]) : "";
}

const text = readFileSync("data/raw/blitz.pgn", "utf8");
const gameTexts = text.split(/\r?\n\r?\n(?=\[Event )/).filter((g) => g.trim().length > 0);

mkdirSync(OUT_DIR, { recursive: true });
const rows: string[] = ["game,split,board,move,active_elo,opponent_elo,ply,clock,result"];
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

  const date = `${h.UTCDate ?? h.Date ?? ""} ${h.UTCTime ?? ""}`;
  if (date > latest.date) latest = { date, elo: userElo };

  // result from YOUR side: 1 win, 0 draw, -1 loss
  const res = h.Result === "1/2-1/2" ? 0 : (h.Result === "1-0") === (userColor === "w") ? 1 : -1;
  const split = splitFor(h.Link ?? h.Site + String(gi));
  gameCounts[split]++;

  // clock comments are stored against the position AFTER each move
  const comments = new Map(loaded.getComments().map((c) => [c.fen, c.comment]));
  const replay = new Chess();
  loaded.history({ verbose: true }).forEach((m, ply) => {
    const before = replay.fen();
    replay.move(m.san);
    if (m.color !== userColor) return;
    const uci = m.from + m.to + (m.promotion ?? "");
    rows.push([gi, split, before, uci, userElo, oppElo, ply, clockSeconds(comments.get(replay.fen())), res].join(","));
    counts[split]++;
  });
});

writeFileSync(OUT, rows.join("\n") + "\n");
console.log("games per split:", gameCounts);
console.log("moves per split:", counts);
console.log("your latest blitz rating in the data:", latest);
console.log(`written to ${OUT}`);
