// download-games.ts - download all of a player's games of one time control from chess.com as one PGN file
// Usage: npx tsx download-games.ts <username> [time_class=blitz] [out=data/raw/<time_class>.pgn]
// Uses chess.com's public API (no key needed). Archives are fetched one month at a time.
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";

const USER = process.argv[2];
const TIME_CLASS = process.argv[3] ?? "blitz";
const OUT = process.argv[4] ?? `data/raw/${TIME_CLASS}.pgn`;
if (!USER) throw new Error("Usage: npx tsx download-games.ts <chess.com username> [time_class] [out]");

// chess.com asks API clients to identify themselves
const headers = { "User-Agent": "chess-lab-learning-script" };

type ArchiveGame = { time_class: string; pgn?: string };

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url, { headers });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${url}`);
  return (await res.json()) as T;
}

const { archives } = await getJson<{ archives: string[] }>(
  `https://api.chess.com/pub/player/${encodeURIComponent(USER)}/games/archives`,
);

const pgns: string[] = [];
for (const url of archives) {
  const { games } = await getJson<{ games: ArchiveGame[] }>(url);
  const kept = games.flatMap((g) => (g.time_class === TIME_CLASS && g.pgn ? [g.pgn.trim()] : []));
  pgns.push(...kept);
  console.log(`${url.slice(-7)}  ${kept.length} ${TIME_CLASS} games`);
}

mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, pgns.join("\n\n") + "\n");
console.log(`${pgns.length} games written to ${OUT}`);
