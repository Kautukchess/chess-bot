// maia.ts - talk to the trained model running in maia.worker.ts, and pick moves like a human.
import type { Chess } from "chess.js";
import type { WorkerReply, WorkerRequest } from "./maia.worker";

export type MaiaMove = { uci: string; prob: number };
export type ClockInfo = { mine: number; theirs: number; base: number; inc: number }; // seconds

let worker: Worker | null = null;
let ready: Promise<void> | null = null;
let nextId = 1;
const pending = new Map<number, { resolve: (m: MaiaMove[]) => void; reject: (e: Error) => void }>();
const progressListeners = new Set<(loaded: number, total: number) => void>();

function getWorker() {
  if (!worker) {
    worker = new Worker(new URL("./maia.worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (e: MessageEvent<WorkerReply>) => {
      const m = e.data;
      if (m.type === "progress") progressListeners.forEach((f) => f(m.loaded, m.total));
      else if (m.type === "result") {
        pending.get(m.id)?.resolve(m.moves);
        pending.delete(m.id);
      } else if (m.type === "error" && m.id !== undefined) {
        pending.get(m.id)?.reject(new Error(m.message));
        pending.delete(m.id);
      }
    };
  }
  return worker;
}

const send = (m: WorkerRequest) => getWorker().postMessage(m);

// Start downloading the model (about 40 MB, cached by the browser afterwards).
export function loadMaia(onProgress?: (loaded: number, total: number) => void): Promise<void> {
  if (onProgress) progressListeners.add(onProgress);
  ready ??= new Promise<void>((resolve, reject) => {
    const w = getWorker();
    const onReady = (e: MessageEvent<WorkerReply>) => {
      if (e.data.type === "ready") {
        w.removeEventListener("message", onReady);
        resolve();
      } else if (e.data.type === "error" && e.data.id === undefined) {
        w.removeEventListener("message", onReady);
        ready = null; // allow a retry
        reject(new Error(e.data.message));
      }
    };
    w.addEventListener("message", onReady);
    send({ type: "load" });
  });
  return ready;
}

// The same 5 clock numbers the model was trained with (chess-bot/maia_finetune.py clock_features).
// Without a clock, the bot plays as if it had a comfortable amount of time left.
export function clockFeatures(c: ClockInfo | null): number[] {
  const base = c && c.base > 0 ? c.base : 180;
  const mine = c ? c.mine : 0.6 * base;
  const theirs = c ? c.theirs : 0.6 * base;
  const inc = c ? c.inc : 0;
  return [
    Math.min(mine / base, 1.5),
    Math.log1p(mine) / Math.log1p(600),
    Math.min(theirs / base, 1.5),
    mine < 20 ? 1 : 0,
    Math.min(inc / 10, 1),
  ];
}

// Probabilities for every legal move in this position, highest first
export async function maiaMoves(game: Chess, eloSelf: number, eloOppo: number, clock: ClockInfo | null): Promise<MaiaMove[]> {
  await loadMaia();
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    // the opponent's last move and the bot's own last move, as UCI ("" at the start of the game)
    const hist = game.history({ verbose: true });
    const uci = (m?: { from: string; to: string; promotion?: string }) => (m ? m.from + m.to + (m.promotion ?? "") : "");
    const oppLast = uci(hist[hist.length - 1]);
    const myLast = uci(hist[hist.length - 2]);
    send({ type: "predict", id, fen: game.fen(), eloSelf, eloOppo, clock: clockFeatures(clock), oppLast, myLast });
  });
}

// Pick like a human, mistakes included: draw a move with the model's own probabilities.
// The model was trained on your moves and your clock, so it already gets more random when you
// would. Only moves below MIN_PROB are left out, which you almost never play (see docs/results.md).
export const MIN_PROB = 0.01;
export function pickHumanMove(options: MaiaMove[]): string {
  const pool = options.filter((o) => o.prob >= MIN_PROB);
  const use = pool.length ? pool : options.slice(0, 1);
  const total = use.reduce((a, o) => a + o.prob, 0);
  let r = Math.random() * total;
  for (const o of use) {
    r -= o.prob;
    if (r < 0) return o.uci;
  }
  return use[0].uci;
}
