// maia.worker.ts - runs the trained Maia2 model in a Web Worker, so the board never freezes.
// It encodes the position exactly like Maia2's Python code (utils.board_to_tensor), adds the
// clock numbers, asks the model for a score per move, and returns probabilities for legal moves.
import * as ort from "onnxruntime-web/wasm";
import { Chess, type PieceSymbol } from "chess.js";

// The JS glue is bundled with this import; only point it at the .wasm file in public/ort
ort.env.wasm.wasmPaths = { wasm: `${import.meta.env.BASE_URL}ort/ort-wasm-simd-threaded.wasm` };
ort.env.wasm.numThreads = 1; // threads need special server headers; one thread is fast enough here

const MODEL_URL = `${import.meta.env.BASE_URL}models/maia2_kautuk.int8.onnx`;
const MOVES_URL = `${import.meta.env.BASE_URL}models/moves.json`;
const INFO_URL = `${import.meta.env.BASE_URL}models/model-info.json`; // which inputs this model takes (written by eval_model.py)

export type WorkerRequest =
  | { type: "load" }
  | { type: "predict"; id: number; fen: string; eloSelf: number; eloOppo: number; clock: number[]; oppLast: string; myLast: string };
export type WorkerReply =
  | { type: "progress"; loaded: number; total: number }
  | { type: "ready" }
  | { type: "error"; message: string; id?: number }
  | { type: "result"; id: number; moves: { uci: string; prob: number }[] };

let session: ort.InferenceSession | null = null;
let index = new Map<string, number>();
let planes = 18;
let loading: Promise<void> | null = null;
const post = (m: WorkerReply) => self.postMessage(m);

// Download the model while reporting progress
async function fetchWithProgress(url: string) {
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`${res.status} for ${url}`);
  const total = Number(res.headers.get("Content-Length")) || 0;
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    post({ type: "progress", loaded, total });
  }
  const out = new Uint8Array(loaded);
  let at = 0;
  for (const c of chunks) {
    out.set(c, at);
    at += c.length;
  }
  return out;
}

function load() {
  loading ??= (async () => {
    const [bytes, moves, info] = await Promise.all([
      fetchWithProgress(MODEL_URL),
      fetch(MOVES_URL).then((r) => r.json() as Promise<string[]>),
      fetch(INFO_URL)
        .then((r) => (r.ok ? (r.json() as Promise<{ planes: number }>) : { planes: 18 }))
        .catch(() => ({ planes: 18 })),
    ]);
    planes = info.planes;
    session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    index = new Map(moves.map((m, i) => [m, i]));
  })();
  return loading;
}

// Maia2's rating buckets: <1100, 1100-1199, ..., 1900-1999, >=2000  ->  0..10
function eloBucket(elo: number) {
  if (elo < 1100) return 0;
  if (elo >= 2000) return 10;
  return Math.floor((elo - 1100) / 100) + 1;
}

const PIECE_ORDER: PieceSymbol[] = ["p", "n", "b", "r", "q", "k"];

// Flip ranks: Maia2 always sees the position from the side to move, as if it were White
const mirrorSquare = (sq: string) => sq[0] + String(9 - Number(sq[1]));
const mirrorUci = (uci: string) => mirrorSquare(uci.slice(0, 2)) + mirrorSquare(uci.slice(2, 4)) + uci.slice(4);
function mirrorFen(fen: string) {
  const [placement, turn, castling, ep] = fen.split(" ");
  const swapCase = (s: string) => s.replace(/[a-zA-Z]/g, (c) => (c === c.toUpperCase() ? c.toLowerCase() : c.toUpperCase()));
  const newCastling = castling === "-" ? "-" : swapCase(castling).split("").sort((a, b) => "KQkq".indexOf(a) - "KQkq".indexOf(b)).join("");
  const newEp = ep === "-" ? "-" : mirrorSquare(ep);
  return [swapCase(placement.split("/").reverse().join("/")), turn === "w" ? "b" : "w", newCastling, newEp, "0", "1"].join(" ");
}

// 18 x 8 x 8 planes, index = channel*64 + rank*8 + file (rank 0 = rank 1), same as board_to_tensor.
// Models with 22 planes also get the from/to squares of the opponent's last move (18, 19) and of
// the mover's own last move (20, 21), as in maia_finetune.py.
function encode(board: Chess, oppLast: string, myLast: string) {
  const t = new Float32Array(planes * 64);
  board.board().forEach((row, r) =>
    row.forEach((p) => {
      if (!p) return;
      const rank = 7 - r; // board() starts at rank 8
      const file = p.square.charCodeAt(0) - 97;
      t[(PIECE_ORDER.indexOf(p.type) + (p.color === "w" ? 0 : 6)) * 64 + rank * 8 + file] = 1;
    }),
  );
  const fill = (ch: number) => t.fill(1, ch * 64, ch * 64 + 64);
  const [, turn, castling, ep] = board.fen().split(" ");
  if (turn === "w") fill(12);
  ["K", "Q", "k", "q"].forEach((c, i) => castling.includes(c) && fill(13 + i));
  if (ep !== "-") t[17 * 64 + (Number(ep[1]) - 1) * 8 + (ep.charCodeAt(0) - 97)] = 1;
  if (planes >= 22) {
    const mark = (plane: number, uci: string) => {
      if (!uci) return;
      for (const [k, sq] of [uci.slice(0, 2), uci.slice(2, 4)].entries())
        t[(plane + k) * 64 + (Number(sq[1]) - 1) * 8 + (sq.charCodeAt(0) - 97)] = 1;
    };
    mark(18, oppLast);
    mark(20, myLast);
  }
  return t;
}

async function predict(fen: string, eloSelf: number, eloOppo: number, clock: number[], oppLast: string, myLast: string) {
  await load();
  const s = session!;
  const game = new Chess(fen);
  const black = game.turn() === "b";
  const seen = black ? new Chess(mirrorFen(fen)) : game;
  const feeds: Record<string, ort.Tensor> = {
    boards: new ort.Tensor(
      "float32",
      encode(seen, black && oppLast ? mirrorUci(oppLast) : oppLast, black && myLast ? mirrorUci(myLast) : myLast),
      [1, planes, 8, 8],
    ),
    elo_self: new ort.Tensor("int64", BigInt64Array.from([BigInt(eloBucket(eloSelf))]), [1]),
    elo_oppo: new ort.Tensor("int64", BigInt64Array.from([BigInt(eloBucket(eloOppo))]), [1]),
  };
  if (s.inputNames.includes("clock")) feeds.clock = new ort.Tensor("float32", Float32Array.from(clock), [1, 5]);
  const out = await s.run(feeds, ["logits_maia"]);
  const logits = out.logits_maia.data as Float32Array;

  // softmax over the legal moves only
  const legal = seen.moves({ verbose: true }).map((m) => m.from + m.to + (m.promotion ?? ""));
  const scored = legal.filter((u) => index.has(u)).map((u) => ({ u, l: logits[index.get(u)!] }));
  const max = Math.max(...scored.map((x) => x.l));
  const exp = scored.map((x) => ({ u: x.u, e: Math.exp(x.l - max) }));
  const total = exp.reduce((a, x) => a + x.e, 0);
  return exp
    .map((x) => ({ uci: black ? mirrorUci(x.u) : x.u, prob: x.e / total }))
    .sort((a, b) => b.prob - a.prob);
}

self.onmessage = async (e: MessageEvent<WorkerRequest>) => {
  const msg = e.data;
  if (msg.type === "load") {
    try {
      await load();
      post({ type: "ready" });
    } catch (err) {
      loading = null; // allow a retry
      post({ type: "error", message: String(err) });
    }
    return;
  }
  try {
    post({ type: "result", id: msg.id, moves: await predict(msg.fen, msg.eloSelf, msg.eloOppo, msg.clock, msg.oppLast, msg.myLast) });
  } catch (err) {
    post({ type: "error", id: msg.id, message: String(err) });
  }
};
