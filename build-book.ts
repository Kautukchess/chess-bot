// build-book.ts - build an opening book from your own blitz games
// For each early position, count which move YOU played there.
// Usage: npx tsx build-book.ts
import { readFileSync, writeFileSync } from "node:fs";
import { Chess } from "chess.js";

const USER = "1900_rated";
const MAX_PLY = 24; // first 12 moves for each side
const MIN_MOVE_COUNT = 2; // drop moves you played only once (noise)
const OUT = "board-test/public/book.json";

// Same position = same pieces, side to move, castling and en passant (move counters ignored)
export function bookKey(fen: string) {
  return fen.split(" ").slice(0, 4).join(" ");
}

const text = readFileSync("data/raw/blitz.pgn", "utf8");
const gameTexts = text.split(/\r?\n\r?\n(?=\[Event )/).filter((g) => g.trim().length > 0);

// position -> (uci move -> count)
const counts = new Map<string, Map<string, number>>();
let used = 0;

for (const pgn of gameTexts) {
  const loaded = new Chess();
  try {
    loaded.loadPgn(pgn);
  } catch {
    continue;
  }
  const h = loaded.getHeaders();
  const userColor = h.White === USER ? "w" : h.Black === USER ? "b" : null;
  if (!userColor) continue;
  used++;

  const replay = new Chess();
  const moves = loaded.history({ verbose: true }).slice(0, MAX_PLY);
  for (const m of moves) {
    if (m.color === userColor) {
      const key = bookKey(replay.fen());
      const uci = m.from + m.to + (m.promotion ?? "");
      const row = counts.get(key) ?? new Map<string, number>();
      row.set(uci, (row.get(uci) ?? 0) + 1);
      counts.set(key, row);
    }
    replay.move(m.san);
  }
}

// Keep only moves played at least MIN_MOVE_COUNT times
const book: Record<string, Record<string, number>> = {};
let moveEntries = 0;
for (const [key, row] of counts) {
  const kept = [...row].filter(([, n]) => n >= MIN_MOVE_COUNT).sort((a, b) => b[1] - a[1]);
  if (kept.length === 0) continue;
  book[key] = Object.fromEntries(kept);
  moveEntries += kept.length;
}

writeFileSync(OUT, JSON.stringify(book));

// Show your favourite first moves as a check
const start = bookKey(new Chess().fen());
const afterE4 = new Chess();
afterE4.move("e4");
const afterD4 = new Chess();
afterD4.move("d4");
console.log(`games used: ${used}`);
console.log(`positions in book: ${Object.keys(book).length}, move entries: ${moveEntries}`);
console.log("as White, move 1:", book[start]);
console.log("as Black vs 1.e4:", book[bookKey(afterE4.fen())]);
console.log("as Black vs 1.d4:", book[bookKey(afterD4.fen())]);
console.log(`written to ${OUT}`);
