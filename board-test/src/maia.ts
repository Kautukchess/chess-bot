// maia.ts - run your trained Maia2 model in the browser with ONNX Runtime Web.
// It encodes the position exactly like Maia2's Python code (utils.board_to_tensor),
// asks the model for a score per move, keeps only legal moves, and picks one like a human would.
import * as ort from "onnxruntime-web/wasm";
import { Chess, type Color, type PieceSymbol } from "chess.js";

// The JS glue is already bundled with this import; only point it at the .wasm file in public/ort
ort.env.wasm.wasmPaths = { wasm: "/ort/ort-wasm-simd-threaded.wasm" };
ort.env.wasm.numThreads = 1; // threads need special server headers; one thread is fast enough here

const MODEL_URL = "/models/maia2_kautuk.int8.onnx";
const MOVES_URL = "/models/moves.json";

let loading: Promise<{ session: ort.InferenceSession; moves: string[]; index: Map<string, number> }> | null = null;

export function loadMaia() {
  loading ??= (async () => {
    const [session, moves] = await Promise.all([
      ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] }),
      fetch(MOVES_URL).then((r) => r.json() as Promise<string[]>),
    ]);
    return { session, moves, index: new Map(moves.map((m, i) => [m, i])) };
  })();
  return loading;
}

// Maia2's rating buckets: <1100, 1100-1199, ..., 1900-1999, >=2000  ->  0..10
export function eloBucket(elo: number) {
  if (elo < 1100) return 0;
  if (elo >= 2000) return 10;
  return Math.floor((elo - 1100) / 100) + 1;
}

const PIECE_ORDER: PieceSymbol[] = ["p", "n", "b", "r", "q", "k"];

// Flip ranks: Maia2 always sees the position from the side to move, as if it were White
function mirrorSquare(sq: string) {
  return sq[0] + String(9 - Number(sq[1]));
}
function mirrorUci(uci: string) {
  return mirrorSquare(uci.slice(0, 2)) + mirrorSquare(uci.slice(2, 4)) + uci.slice(4);
}
function mirrorFen(fen: string) {
  const [placement, turn, castling, ep] = fen.split(" ");
  const ranks = placement.split("/").reverse();
  const swapCase = (s: string) => s.replace(/[a-zA-Z]/g, (c) => (c === c.toUpperCase() ? c.toLowerCase() : c.toUpperCase()));
  const newCastling = castling === "-" ? "-" : swapCase(castling).split("").sort((a, b) => "KQkq".indexOf(a) - "KQkq".indexOf(b)).join("");
  const newEp = ep === "-" ? "-" : mirrorSquare(ep);
  return [swapCase(ranks.join("/")), turn === "w" ? "b" : "w", newCastling, newEp, "0", "1"].join(" ");
}

// 18 x 8 x 8 planes, index = channel*64 + rank*8 + file (rank 0 = rank 1), same as board_to_tensor
function encode(board: Chess) {
  const t = new Float32Array(18 * 64);
  board.board().forEach((row, r) =>
    row.forEach((p) => {
      if (!p) return;
      const rank = 7 - r; // board() starts at rank 8
      const file = p.square.charCodeAt(0) - 97;
      const ch = PIECE_ORDER.indexOf(p.type) + (p.color === "w" ? 0 : 6);
      t[ch * 64 + rank * 8 + file] = 1;
    }),
  );
  const fill = (ch: number) => t.fill(1, ch * 64, ch * 64 + 64);
  if (board.turn() === "w") fill(12);
  const castling = board.fen().split(" ")[2];
  ["K", "Q", "k", "q"].forEach((c, i) => castling.includes(c) && fill(13 + i));
  const ep = board.fen().split(" ")[3];
  if (ep !== "-") t[17 * 64 + (Number(ep[1]) - 1) * 8 + (ep.charCodeAt(0) - 97)] = 1;
  return t;
}

export type MaiaMove = { uci: string; prob: number };

// Probabilities for every legal move in this position, highest first
export async function maiaMoves(game: Chess, eloSelf: number, eloOppo: number): Promise<MaiaMove[]> {
  const { session, index } = await loadMaia();
  const black = game.turn() === "b";
  const seen = black ? new Chess(mirrorFen(game.fen())) : new Chess(game.fen());

  const feeds = {
    boards: new ort.Tensor("float32", encode(seen), [1, 18, 8, 8]),
    elo_self: new ort.Tensor("int64", BigInt64Array.from([BigInt(eloBucket(eloSelf))]), [1]),
    elo_oppo: new ort.Tensor("int64", BigInt64Array.from([BigInt(eloBucket(eloOppo))]), [1]),
  };
  const out = await session.run(feeds, ["logits_maia"]);
  const logits = out.logits_maia.data as Float32Array;

  // softmax over the legal moves only
  const legal = seen.moves({ verbose: true }).map((m) => m.from + m.to + (m.promotion ?? ""));
  const scored = legal.filter((u) => index.has(u)).map((u) => ({ u, l: logits[index.get(u)!] }));
  const max = Math.max(...scored.map((s) => s.l));
  const exp = scored.map((s) => ({ u: s.u, e: Math.exp(s.l - max) }));
  const total = exp.reduce((a, s) => a + s.e, 0);
  return exp
    .map((s) => ({ uci: black ? mirrorUci(s.u) : s.u, prob: s.e / total }))
    .sort((a, b) => b.prob - a.prob);
}

// Pick like a human: usually the favourite, sometimes a close second; never a move the model thinks is unlikely
export function pickHumanMove(options: MaiaMove[]): string {
  const top = options[0].prob;
  const pool = options.filter((o) => o.prob >= top * 0.25);
  const total = pool.reduce((a, o) => a + o.prob, 0);
  let r = Math.random() * total;
  for (const o of pool) {
    r -= o.prob;
    if (r < 0) return o.uci;
  }
  return pool[0].uci;
}

export type { Color };
