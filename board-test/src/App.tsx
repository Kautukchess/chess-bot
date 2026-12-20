import { useEffect, useRef, useState, type CSSProperties } from "react";
import { Chessboard, type PieceRenderObject } from "react-chessboard";
import { Chess, type Color, type Move, type PieceSymbol, type Square } from "chess.js";
import "./App.css";
import { loadMaia, maiaMoves, onModelProgress, pickHumanMove, wakeServer, type ClockInfo } from "./maia";
import { stockfishEval, stockfishMove } from "./stockfish";

// The bot plays like me. `elo` is my chess.com blitz rating, the scale the model learned from.
// Stockfish works behind the scenes only: draw offers, and a backup if the model can't load.
const ME = { name: "Kautuk", elo: 1400 };
const PROMOTION_CHOICES: PieceSymbol[] = ["q", "r", "b", "n"];
const NAMES: Record<PieceSymbol, string> = { p: "Pawn", n: "Knight", b: "Bishop", r: "Rook", q: "Queen", k: "King" };

const SYMBOL: Record<Color, Record<PieceSymbol, string>> = {
  w: { p: "♙", n: "♘", b: "♗", r: "♖", q: "♕", k: "♔" },
  b: { p: "♟", n: "♞", b: "♝", r: "♜", q: "♛", k: "♚" },
};
const VALUE: Record<PieceSymbol, number> = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };

const BOARD_THEMES = {
  Classic: { light: "#f0d9b5", dark: "#b58863" },
  Green: { light: "#eeeed2", dark: "#769656" },
  Blue: { light: "#dee3e6", dark: "#8ca2ad" },
} as const;
type BoardTheme = keyof typeof BOARD_THEMES;

const ANIMATION = {
  Off: { on: false, ms: 0 },
  Fast: { on: true, ms: 150 },
  Normal: { on: true, ms: 300 },
  Slow: { on: true, ms: 600 },
} as const;
type AnimationSpeed = keyof typeof ANIMATION;

const TIME_CONTROLS: Record<string, number | null> = { "No clock": null, "3 min": 180_000, "5 min": 300_000 };

// The bot accepts a draw only if it thinks it is losing by at least 1.5 pawns
const DRAW_ACCEPT_BELOW_CP = -150;

// Custom piece set: Unicode chess symbols instead of the default images
const SYMBOL_PIECES: PieceRenderObject = Object.fromEntries(
  (["w", "b"] as Color[]).flatMap((c) =>
    (["p", "n", "b", "r", "q", "k"] as PieceSymbol[]).map((t) => [
      c + t.toUpperCase(),
      () => (
        <span style={{ fontSize: "2.6rem", lineHeight: 1, display: "block", textAlign: "center" }}>
          {SYMBOL[c][t]}
        </span>
      ),
    ]),
  ),
);

// Board squares arrive as plain strings from the board component; narrow them for chess.js
function isSquare(s: string): s is Square {
  return /^[a-h][1-8]$/.test(s);
}

// Copy a game including its move history (new Chess(fen) would lose the history)
function copyGame(g: Chess): Chess {
  const c = new Chess();
  c.loadPgn(g.pgn());
  return c;
}

function capturesBy(game: Chess) {
  const byWhite: PieceSymbol[] = [];
  const byBlack: PieceSymbol[] = [];
  for (const m of game.history({ verbose: true }) as Move[]) {
    if (m.captured) (m.color === "w" ? byWhite : byBlack).push(m.captured);
  }
  return { byWhite, byBlack };
}

// Captured pieces, shown as the symbols of the taken colour
function CapturedRow({ pieces, takenColor }: { pieces: PieceSymbol[]; takenColor: Color }) {
  const sorted = [...pieces].sort((a, b) => VALUE[b] - VALUE[a]);
  return (
    <span className="captured">
      {sorted.map((p, i) => (
        <span key={i}>{SYMBOL[takenColor][p]}</span>
      ))}
    </span>
  );
}

function sum(pieces: PieceSymbol[]) {
  return pieces.reduce((total, p) => total + VALUE[p], 0);
}

function formatClock(ms: number) {
  const total = Math.ceil(ms / 1000);
  const m = Math.floor(total / 60);
  const s = String(total % 60).padStart(2, "0");
  return `${m}:${s}`;
}

// How long the "me" bot thinks. With a clock it spends a share of its remaining time, like a
// human in blitz (more early on, less when short of time); without a clock, a short human pause.
function thinkMs(clock: ClockInfo | null, fromBook: boolean) {
  const jitter = 0.6 + Math.random() * 0.8;
  if (fromBook) return 400 * jitter;
  if (!clock) return 700 * jitter;
  return Math.min(Math.max(clock.mine * 1000 * 0.035 * jitter, 300), 6000);
}

const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));

// Opening book built from your own games by build-book.ts: position -> { uci move: times you played it }
type Book = Record<string, Record<string, number>>;
let bookPromise: Promise<Book> | null = null;
function loadBook(): Promise<Book> {
  bookPromise ??= fetch(`${import.meta.env.BASE_URL}book.json`)
    .then((r) => (r.ok ? r.json() : {}))
    .catch(() => ({}));
  return bookPromise;
}

// Same key as build-book.ts: pieces, side to move, castling, en passant
function bookKey(fen: string) {
  return fen.split(" ").slice(0, 4).join(" ");
}

// Pick one of your moves for this position, weighted by how often you played it
function pickBookMove(book: Book, game: Chess): string | null {
  const entry = book[bookKey(game.fen())];
  if (!entry) return null;
  const legal = new Set(game.moves({ verbose: true }).map((m) => m.from + m.to + (m.promotion ?? "")));
  const options = Object.entries(entry).filter(([uci]) => legal.has(uci));
  const total = options.reduce((t, [, n]) => t + n, 0);
  if (total === 0) return null;
  let r = Math.random() * total;
  for (const [uci, n] of options) {
    r -= n;
    if (r < 0) return uci;
  }
  return options[options.length - 1][0];
}

function App() {
  // The game in progress
  const [game, setGame] = useState(() => new Chess());
  const [player, setPlayer] = useState<Color>("w");
  const [clockOn, setClockOn] = useState(false);
  const [baseMs, setBaseMs] = useState(0);
  const [clockMs, setClockMs] = useState({ w: 0, b: 0 });
  // Latest clocks for the bot (read without restarting its move), and the clocks at each ply for Undo
  // Kept in sync after each render; declared before the effects below, so they read this render's clocks
  const clockRef = useRef(clockMs);
  useEffect(() => {
    clockRef.current = clockMs;
  }, [clockMs]);
  const clockAtPly = useRef<Record<number, { w: number; b: number }>>({ 0: { w: 0, b: 0 } });
  // How the game ended outside the rules of chess. A timeout is derived from the clocks, not stored.
  const [endedBy, setEndedBy] = useState<"resign" | "draw" | null>(null);
  const timeout = !clockOn ? null : clockMs.w === 0 ? "timeout-w" : clockMs.b === 0 ? "timeout-b" : null;
  const endReason = endedBy ?? timeout;

  // Choices for the next game
  const [setupColor, setSetupColor] = useState<Color>("w");
  const [setupTime, setSetupTime] = useState("No clock");

  // Display settings
  const [flipped, setFlipped] = useState(false);
  const [animSpeed, setAnimSpeed] = useState<AnimationSpeed>("Normal");
  const [boardTheme, setBoardTheme] = useState<BoardTheme>("Classic");
  const [pieceSet, setPieceSet] = useState<"Standard" | "Symbols">("Standard");

  // Interaction
  const [selected, setSelected] = useState<string | null>(null);
  const [marks, setMarks] = useState<Record<string, true>>({});
  const [pendingPromotion, setPendingPromotion] = useState<{ from: string; to: string } | null>(null);
  const [thinking, setThinking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [drawMessage, setDrawMessage] = useState<string | null>(null);
  // Browser model download progress (only when the move server can't be used); null = no download
  // Phones: the side panels live in a bottom sheet opened from the menu bar
  const [menuOpen, setMenuOpen] = useState(false);
  const menuBtnRef = useRef<HTMLButtonElement>(null);
  const sheetCloseRef = useRef<HTMLButtonElement>(null);
  const [downloadPct, setDownloadPct] = useState<number | null>(null);

  const orientation = (player === "w") !== flipped ? "white" : "black";
  const bot: Color = player === "w" ? "b" : "w";

  // The model runs on the server: wake it as the page opens. If the server can't be reached, start
  // downloading the browser copy of the model right away, and show its progress.
  useEffect(() => {
    const stopWatching = onModelProgress((loaded, total) =>
      setDownloadPct(total && loaded < total ? Math.round((100 * loaded) / total) : null),
    );
    wakeServer().then((ok) => {
      if (!ok) loadMaia().catch((e) => console.warn("Browser model failed to load, Stockfish will play", e));
    });
    return stopWatching;
  }, []);

  // Phone menu open: focus moves into the sheet and Escape closes it; on close, focus returns
  // to the menu button
  useEffect(() => {
    if (!menuOpen) return;
    sheetCloseRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(false);
    };
    window.addEventListener("keydown", onKey);
    const menuBtn = menuBtnRef.current;
    return () => {
      window.removeEventListener("keydown", onKey);
      menuBtn?.focus();
    };
  }, [menuOpen]);

  // Remember the clocks when each position is first reached, so Undo can put them back
  useEffect(() => {
    const ply = game.history().length;
    clockAtPly.current[ply] ??= { ...clockRef.current };
  }, [game]);

  // Bot's turn: my opening book, then my trained model (Stockfish only if the model fails)
  useEffect(() => {
    if (game.isGameOver() || endReason || game.turn() === player) return;
    const fen = game.fen();
    let cancelled = false;
    const clock: ClockInfo | null = clockOn
      ? { mine: clockRef.current[bot] / 1000, theirs: clockRef.current[player] / 1000, base: baseMs / 1000, inc: 0 }
      : null;
    (async () => {
      setThinking(true);
      setError(null);
      try {
        const started = Date.now();
        let uci = pickBookMove(await loadBook(), game);
        const fromBook = uci !== null;
        if (!uci) {
          try {
            uci = pickHumanMove(await maiaMoves(game, ME.elo, ME.elo, clock));
          } catch (e) {
            console.warn("Trained model failed, using Stockfish", e);
          }
        }
        const rest = thinkMs(clock, fromBook) - (Date.now() - started);
        if (rest > 0) await wait(rest);
        if (cancelled) return;
        uci ??= (await stockfishMove(fen, ME.elo)).uci;
        if (cancelled) return;
        const move = uci;
        setGame((prev) => {
          if (prev.fen() !== fen) return prev;
          const next = copyGame(prev);
          next.move({ from: move.slice(0, 2), to: move.slice(2, 4), promotion: move.slice(4) || undefined });
          return next;
        });
      } catch (e) {
        if (!cancelled) {
          console.error("Bot move failed", e);
          setError(`${ME.name} couldn't move.`);
        }
      } finally {
        if (!cancelled) setThinking(false);
      }
    })();
    return () => {
      // A cancelled move (new game, resign, undo, timeout) must not leave the board "thinking"
      cancelled = true;
      setThinking(false);
    };
  }, [game, player, bot, endReason, clockOn, baseMs]);

  // Clock: count down the side to move
  useEffect(() => {
    if (!clockOn || endReason || pendingPromotion || game.isGameOver()) return;
    const id = setInterval(() => {
      const side = game.turn();
      setClockMs((prev) => ({ ...prev, [side]: Math.max(0, prev[side] - 100) }));
    }, 100);
    return () => clearInterval(id);
  }, [clockOn, game, endReason, pendingPromotion]);

  function canPlay() {
    return !thinking && !pendingPromotion && !endReason && !game.isGameOver() && game.turn() === player;
  }

  function isPromotionMove(from: string, to: string) {
    if (!isSquare(from)) return false;
    return game.moves({ square: from, verbose: true }).some((m) => m.to === to && m.promotion);
  }

  function playMove(from: string, to: string, promotion?: PieceSymbol) {
    const next = copyGame(game);
    try {
      next.move({ from, to, promotion });
    } catch {
      return false;
    }
    setGame(next);
    setSelected(null);
    return true;
  }

  // Drag-and-drop (returns false to snap the piece back)
  function onPieceDrop({ sourceSquare, targetSquare }: { sourceSquare: string; targetSquare: string | null }) {
    if (!targetSquare || !canPlay()) return false;
    if (isPromotionMove(sourceSquare, targetSquare)) {
      setPendingPromotion({ from: sourceSquare, to: targetSquare });
      setSelected(null);
      return false;
    }
    return playMove(sourceSquare, targetSquare);
  }

  // Click-to-move: click a piece, then a highlighted square
  function legalTargets(square: string): string[] {
    if (!isSquare(square)) return [];
    return game.moves({ square, verbose: true }).map((m) => m.to);
  }

  function onSquareClick({ square }: { square: string }) {
    if (!canPlay()) return;
    if (selected && selected !== square && legalTargets(selected).includes(square)) {
      if (isPromotionMove(selected, square)) {
        setPendingPromotion({ from: selected, to: square });
        setSelected(null);
        return;
      }
      playMove(selected, square);
      return;
    }
    const piece = isSquare(square) ? game.get(square) : undefined;
    if (piece && piece.color === player) {
      setSelected(square === selected ? null : square);
      return;
    }
    setSelected(null);
  }

  // Right-click marks a square (click again to clear)
  function onSquareRightClick({ square }: { square: string }) {
    setMarks((prev) => {
      const next = { ...prev };
      if (next[square]) delete next[square];
      else next[square] = true;
      return next;
    });
  }

  function choosePromotion(piece: PieceSymbol) {
    if (!pendingPromotion) return;
    playMove(pendingPromotion.from, pendingPromotion.to, piece);
    setPendingPromotion(null);
  }

  // Take back your last move and the bot's reply, and put the clocks back to that moment
  function undo() {
    if (thinking || pendingPromotion || endReason || game.history().length === 0) return;
    setSelected(null);
    const next = copyGame(game);
    next.undo();
    if (next.turn() !== player) {
      if (next.history().length === 0) return;
      next.undo();
    }
    const ply = next.history().length;
    const saved = clockAtPly.current[ply];
    for (const k of Object.keys(clockAtPly.current)) if (Number(k) > ply) delete clockAtPly.current[Number(k)];
    if (saved && clockOn) setClockMs(saved);
    setGame(next);
  }

  function resign() {
    if (endReason || game.isGameOver()) return;
    setEndedBy("resign");
    setSelected(null);
  }

  // The bot accepts a draw only when a full-strength evaluation says it is clearly losing
  async function offerDraw() {
    if (!canPlay()) return;
    setDrawMessage(`${ME.name} is thinking about it...`);
    try {
      // the engine evaluates from the side to move (you); flip it to the bot's view
      const cp = await stockfishEval(game.fen());
      const botView = -cp;
      if (botView <= DRAW_ACCEPT_BELOW_CP) {
        setEndedBy("draw");
        setDrawMessage(null);
      } else {
        setDrawMessage(`${ME.name} declined the draw.`);
      }
    } catch (e) {
      console.error("Draw evaluation failed", e);
      setDrawMessage("Couldn't answer the draw offer. Try again.");
    }
  }

  function startNewGame() {
    setPlayer(setupColor);
    setThinking(false);
    setGame(new Chess());
    setEndedBy(null);
    setPendingPromotion(null);
    setSelected(null);
    setMarks({});
    setDrawMessage(null);
    setError(null);
    const tc = TIME_CONTROLS[setupTime];
    setClockOn(tc !== null);
    setBaseMs(tc ?? 0);
    setClockMs({ w: tc ?? 0, b: tc ?? 0 });
    clockAtPly.current = { 0: { w: tc ?? 0, b: tc ?? 0 } };
  }

  // Highlights: last move, selected piece, its legal moves, and right-click marks
  const squareStyles: Record<string, CSSProperties> = {};
  const hist = game.history({ verbose: true }) as Move[];
  const lastMove = hist[hist.length - 1];
  if (lastMove) {
    squareStyles[lastMove.from] = { background: "rgba(155, 199, 0, 0.41)" };
    squareStyles[lastMove.to] = { background: "rgba(155, 199, 0, 0.41)" };
  }
  if (selected) {
    squareStyles[selected] = { background: "rgba(255, 255, 0, 0.4)" };
    for (const t of legalTargets(selected)) {
      squareStyles[t] = { background: "radial-gradient(circle, rgba(0,0,0,0.25) 22%, transparent 24%)" };
    }
  }
  if (game.isCheck()) {
    const king = game.board().flat().find((p) => p && p.type === "k" && p.color === game.turn());
    if (king) squareStyles[king.square] = { background: "radial-gradient(circle, rgba(225,60,60,0.95) 0%, rgba(225,60,60,0.6) 45%, transparent 75%)" };
  }
  for (const sq of Object.keys(marks)) {
    squareStyles[sq] = { background: "rgba(235, 97, 80, 0.8)" };
  }

  const { byWhite, byBlack } = capturesBy(game);
  const takenByPlayer = player === "w" ? byWhite : byBlack;
  const takenByBot = player === "w" ? byBlack : byWhite;
  const materialDiff = sum(takenByPlayer) - sum(takenByBot);

  const endText = (() => {
    if (endReason === "resign") return `You resigned. ${ME.name} wins.`;
    if (endReason === "draw") return "Draw agreed.";
    if (endReason === "timeout-w" || endReason === "timeout-b") {
      const loser = endReason === "timeout-w" ? "w" : "b";
      return loser === player ? `You ran out of time. ${ME.name} wins.` : `${ME.name} ran out of time. You win.`;
    }
    if (game.isCheckmate()) return `Checkmate. ${game.turn() === player ? `${ME.name} wins` : "You win"}.`;
    if (game.isStalemate()) return "Stalemate. Draw.";
    if (game.isDraw()) return "Draw.";
    return null;
  })();

  const over = !!endText;
  const yourTurn = game.turn() === player && !over && !thinking && !pendingPromotion;

  const statusText =
    endText ??
    (pendingPromotion
      ? "Choose a piece to promote to."
      : thinking
        ? `${ME.name} is thinking`
        : yourTurn
          ? game.isCheck() ? "Your move. You are in check!" : "Your move"
          : `${ME.name} to move`);

  const statusClass = over
    ? "status over"
    : thinking
      ? "status thinking"
      : yourTurn && game.isCheck()
        ? "status check"
        : "status";

  // Move list as numbered rows: white move, then black move
  const movePairs: { no: number; white: string; black?: string }[] = [];
  game.history().forEach((san, i) => {
    if (i % 2 === 0) movePairs.push({ no: i / 2 + 1, white: san });
    else movePairs[movePairs.length - 1].black = san;
  });
  const lastIndex = game.history().length - 1;

  const botClockLow = clockOn && clockMs[bot] < 20_000;
  const playerClockLow = clockOn && clockMs[player] < 20_000;

  return (
    <div className="app">
      <header className="app-header">
        <h1 className="app-title">
          Play against {ME.name} <span>· a bot that plays like me</span>
        </h1>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <span className="chip">You play <strong>{player === "w" ? "White" : "Black"}</strong></span>
          {clockOn && <span className="chip"><strong>{setupTime}</strong> game</span>}
        </div>
      </header>

      <section className="board-col">
        <div className={`player-bar${!over && !yourTurn && !pendingPromotion ? " active" : ""}`}>
          <div className="player-info">
            <div className={`avatar${thinking ? " thinking" : ""}`} aria-hidden="true">♞</div>
            <div>
              <div className="player-name">{ME.name}</div>
              <div className="player-sub" aria-live="polite">
                {thinking ? (
                  <span className="thinking-dots">Thinking<span aria-hidden="true"><i /><i /><i /></span></span>
                ) : (
                  player === "w" ? "Black" : "White"
                )}
              </div>
              {downloadPct !== null && (
                <div className="model-load" role="status">
                  <span className="model-bar"><span style={{ width: `${downloadPct}%` }} /></span>
                  Getting ready {downloadPct}%
                </div>
              )}
            </div>
            <CapturedRow pieces={takenByBot} takenColor={player} />
            {materialDiff < 0 && <span className="adv">+{-materialDiff}</span>}
          </div>
          {clockOn && <div className={`clock${botClockLow ? " low" : ""}`}>{formatClock(clockMs[bot])}</div>}
        </div>

        <div className="board-fit">
        <div className="board-frame" onContextMenu={(e) => e.preventDefault()}>
          <Chessboard
            options={{
              position: game.fen(),
              onPieceDrop,
              onSquareClick,
              onSquareRightClick,
              boardOrientation: orientation,
              showAnimations: ANIMATION[animSpeed].on,
              animationDurationInMs: ANIMATION[animSpeed].ms,
              lightSquareStyle: { backgroundColor: BOARD_THEMES[boardTheme].light },
              darkSquareStyle: { backgroundColor: BOARD_THEMES[boardTheme].dark },
              squareStyles,
              pieces: pieceSet === "Symbols" ? SYMBOL_PIECES : undefined,
            }}
          />
          {pendingPromotion && (
            <div className="promo-overlay">
              <div className="promo-card">
                <h3>Promote to</h3>
                <div className="promo-choices">
                  {PROMOTION_CHOICES.map((p) => (
                    <button
                      key={p}
                      type="button"
                      className="promo-choice"
                      onClick={() => choosePromotion(p)}
                      title={NAMES[p]}
                      aria-label={NAMES[p]}
                    >
                      {SYMBOL[player][p]}
                    </button>
                  ))}
                </div>
                <button type="button" className="promo-cancel" onClick={() => setPendingPromotion(null)}>
                  Cancel
                </button>
              </div>
            </div>
          )}
        </div>
        </div>

        <div className={`player-bar${yourTurn ? " active" : ""}`}>
          <div className="player-info">
            <div className="avatar" aria-hidden="true">{player === "w" ? "♔" : "♚"}</div>
            <div>
              <div className="player-name">You</div>
              <div className="player-sub">{player === "w" ? "White" : "Black"}</div>
            </div>
            <CapturedRow pieces={takenByPlayer} takenColor={bot} />
            {materialDiff > 0 && <span className="adv">+{materialDiff}</span>}
          </div>
          {clockOn && <div className={`clock${playerClockLow ? " low" : ""}`}>{formatClock(clockMs[player])}</div>}
        </div>

        <div className="status-row">
          <div className={statusClass}>{statusText}</div>
          <button
            ref={menuBtnRef}
            type="button"
            className="menu-btn"
            aria-label="Open menu"
            aria-expanded={menuOpen}
            aria-controls="game-menu"
            onClick={() => setMenuOpen(true)}
          >
            <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true">
              <path d="M4 6h12M4 10h12M4 14h8" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
            </svg>
          </button>
        </div>
        {drawMessage && <div className="draw-msg">{drawMessage}</div>}
        {error && (
          <div className="error">
            {error}
            <button type="button" className="btn" onClick={() => setGame((g) => copyGame(g))}>Retry</button>
          </div>
        )}
        <div className="hint">Click or drag a piece to move</div>
      </section>

      {menuOpen && <div className="menu-backdrop" onClick={() => setMenuOpen(false)} aria-hidden="true" />}

      <aside id="game-menu" className={`side-col${menuOpen ? " open" : ""}`} aria-label="Game menu">
        <div className="sheet-head">
          <span className="sheet-handle" aria-hidden="true" />
          <h2 className="sheet-title">Menu</h2>
          <button ref={sheetCloseRef} type="button" className="sheet-close" aria-label="Close menu" onClick={() => setMenuOpen(false)}>
            <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
              <path d="M4.5 4.5l9 9M13.5 4.5l-9 9" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
            </svg>
          </button>
        </div>
        <div className="panel">
          <h2 className="panel-title">New game</h2>
          <div className="field">
            <label>Play as</label>
            <div className="seg">
              <button type="button" className={setupColor === "w" ? "on" : ""} onClick={() => setSetupColor("w")}>White</button>
              <button type="button" className={setupColor === "b" ? "on" : ""} onClick={() => setSetupColor("b")}>Black</button>
            </div>
          </div>
          <div className="field">
            <label htmlFor="clock">Clock</label>
            <select id="clock" value={setupTime} onChange={(e) => setSetupTime(e.target.value)}>
              {Object.keys(TIME_CONTROLS).map((k) => (
                <option key={k} value={k}>{k}</option>
              ))}
            </select>
          </div>
          <div style={{ marginTop: 10 }}>
            <button type="button" className="btn primary" onClick={() => { startNewGame(); setMenuOpen(false); }}>Start new game</button>
          </div>
        </div>

        <details className="panel settings">
          <summary className="panel-title">Board settings</summary>
          <div className="field">
            <label htmlFor="theme">Colours</label>
            <select id="theme" value={boardTheme} onChange={(e) => setBoardTheme(e.target.value as BoardTheme)}>
              {Object.keys(BOARD_THEMES).map((k) => <option key={k} value={k}>{k}</option>)}
            </select>
          </div>
          <div className="field">
            <label htmlFor="pieces">Pieces</label>
            <select id="pieces" value={pieceSet} onChange={(e) => setPieceSet(e.target.value as "Standard" | "Symbols")}>
              <option value="Standard">Standard</option>
              <option value="Symbols">Symbols</option>
            </select>
          </div>
          <div className="field">
            <label htmlFor="anim">Animation</label>
            <select id="anim" value={animSpeed} onChange={(e) => setAnimSpeed(e.target.value as AnimationSpeed)}>
              {Object.keys(ANIMATION).map((k) => <option key={k} value={k}>{k}</option>)}
            </select>
          </div>
        </details>

        <div className="panel moves-panel">
          <h2 className="panel-title">Moves</h2>
          <div className="moves">
            {movePairs.length === 0 && <div className="empty">No moves yet</div>}
            {movePairs.map((row) => (
              <div key={row.no} style={{ display: "contents" }}>
                <span className="num">{row.no}.</span>
                <span className={`ply${lastIndex === (row.no - 1) * 2 ? " current" : ""}`}>{row.white}</span>
                <span className={`ply${row.black && lastIndex === (row.no - 1) * 2 + 1 ? " current" : ""}`}>{row.black ?? ""}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="panel">
          <h2 className="panel-title">Actions</h2>
          <div className="controls-grid">
            <button type="button" className="btn" onClick={() => { undo(); setMenuOpen(false); }} disabled={thinking || history(game) === 0 || over}>Undo</button>
            <button type="button" className="btn" onClick={() => { setFlipped((f) => !f); setMenuOpen(false); }}>Flip board</button>
            <button type="button" className="btn" onClick={() => { void offerDraw(); setMenuOpen(false); }} disabled={!canPlay()}>Offer draw</button>
            <button type="button" className="btn" onClick={() => setMarks({})}>Clear marks</button>
            <button type="button" className="btn danger" onClick={() => { resign(); setMenuOpen(false); }} disabled={over}>Resign</button>
            <button type="button" className="btn" onClick={() => { startNewGame(); setMenuOpen(false); }}>New game</button>
          </div>
        </div>
      </aside>
    </div>
  );
}

function history(g: Chess) {
  return g.history().length;
}

export default App;
