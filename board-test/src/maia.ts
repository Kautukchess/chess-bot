// maia.ts - get move probabilities from the trained model, and pick moves like a human.
// The model runs on the server first (api/move.py, nothing to download). If the server can't
// answer, the same model is downloaded once and run in the browser (maia.worker.ts) instead.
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

// ---------- server ----------
const SERVER_URL = `${import.meta.env.BASE_URL}api/move`;
// The first request after a quiet spell starts the function (a cold start), so allow some time
const SERVER_TIMEOUT_MS = 12_000;
// Once the server fails, the rest of the visit uses the browser model
let serverUp = true;

type MoveRequest = { fen: string; eloSelf: number; eloOppo: number; clock: number[]; oppLast: string; myLast: string };

async function fetchJson(url: string, init: RequestInit): Promise<unknown> {
  const res = await fetch(url, { ...init, signal: AbortSignal.timeout(SERVER_TIMEOUT_MS) });
  if (!res.ok) throw new Error(`${res.status} from ${url}`);
  return res.json();
}

function isMoveList(x: unknown): x is { moves: MaiaMove[] } {
  if (typeof x !== "object" || x === null || !("moves" in x) || !Array.isArray(x.moves)) return false;
  return x.moves.every(
    (m: unknown) =>
      typeof m === "object" && m !== null && "uci" in m && typeof m.uci === "string" && "prob" in m && typeof m.prob === "number",
  );
}

async function serverMoves(req: MoveRequest): Promise<MaiaMove[]> {
  const data = await fetchJson(SERVER_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  if (!isMoveList(data) || data.moves.length === 0) throw new Error("unexpected reply from the move server");
  return data.moves;
}

// Wake the server when the page opens (the opening book covers the first moves meanwhile).
// Resolves false if the server can't be reached, so the page can start the browser model early.
export async function wakeServer(): Promise<boolean> {
  try {
    await fetchJson(SERVER_URL, { method: "GET" });
    return true;
  } catch (e) {
    console.warn("Move server unavailable, using the browser model", e);
    serverUp = false;
    return false;
  }
}

// Download progress of the browser model, for the page's progress bar. Returns an unsubscribe.
export function onModelProgress(listener: (loaded: number, total: number) => void): () => void {
  progressListeners.add(listener);
  return () => progressListeners.delete(listener);
}

// ---------- browser model (backup) ----------
// Start downloading the model (about 40 MB, cached by the browser afterwards).
export function loadMaia(): Promise<void> {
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
  // the opponent's last move and the bot's own last move, as UCI ("" at the start of the game)
  const hist = game.history({ verbose: true });
  const uci = (m?: { from: string; to: string; promotion?: string }) => (m ? m.from + m.to + (m.promotion ?? "") : "");
  const req: MoveRequest = {
    fen: game.fen(),
    eloSelf,
    eloOppo,
    clock: clockFeatures(clock),
    oppLast: uci(hist[hist.length - 1]),
    myLast: uci(hist[hist.length - 2]),
  };
  if (serverUp) {
    try {
      return await serverMoves(req);
    } catch (e) {
      console.warn("Move server failed, switching to the browser model", e);
      serverUp = false;
    }
  }
  await loadMaia();
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    send({ type: "predict", id, ...req });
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
