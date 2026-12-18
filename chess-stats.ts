// chess-stats.ts
const USER = process.argv[2];
if (!USER) throw new Error("Usage: npx tsx chess-stats.ts <chess.com username>");

const headers = { "User-Agent": "chess-lab-learning-script" };

// 1. List your monthly archives
const { archives } = await (
  await fetch(`https://api.chess.com/pub/player/${USER}/games/archives`, { headers })
).json();

// 2. Read the last 3 months, keeping only blitz games
const TIME_CLASS = process.argv[3] ?? "blitz";
const games: any[] = [];
for (const url of archives.slice(-3)) {
  const month = await (await fetch(url, { headers })).json();
  games.push(...month.games.filter((g: any) => g.time_class === TIME_CLASS));
}

// 3. Count results and openings from your side
const WIN = ["win"];
const DRAW = ["agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"];
let wins = 0, draws = 0, losses = 0;
const openings = new Map<string, number>();

for (const g of games) {
  const iAmWhite = g.white.username.toLowerCase() === USER.toLowerCase();
  const me = iAmWhite ? g.white : g.black;

  if (WIN.includes(me.result)) wins++;
  else if (DRAW.includes(me.result)) draws++;
  else losses++;

  const eco = g.pgn?.match(/\[ECOUrl "[^"]*\/openings\/([^"]+)"\]/)?.[1];
  const name = (eco ?? "unknown") + (iAmWhite ? " (White)" : " (Black)");
  openings.set(name, (openings.get(name) ?? 0) + 1);
}

const last = games[games.length - 1];
const lastMe = last ? (last.white.username.toLowerCase() === USER.toLowerCase() ? last.white : last.black) : null;
console.log(`Time control: ${TIME_CLASS}  Latest rating: ${lastMe?.rating ?? "n/a"}`);
console.log(`Games: ${games.length}  Wins: ${wins}  Draws: ${draws}  Losses: ${losses}`);
console.log("Most played openings:");
[...openings.entries()]
  .sort((a, b) => b[1] - a[1])
  .slice(0, 10)
  .forEach(([name, n]) => console.log(`  ${n}x  ${name}`));
