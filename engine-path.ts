// engine-path.ts - where to find the Stockfish program, on Windows, macOS or Linux.
// Order: the STOCKFISH_PATH environment variable, then the official release unzipped into
// stockfish/stockfish/ (see README), then a `stockfish` on the PATH (for example `brew install stockfish`).
import { existsSync } from "node:fs";

const BUNDLED: Record<string, string> = {
  win32: "stockfish/stockfish/stockfish-windows-x86-64-universal.exe",
  darwin: "stockfish/stockfish/stockfish-macos-m1-apple-silicon",
  linux: "stockfish/stockfish/stockfish-ubuntu-x86-64-avx2",
};

export function enginePath() {
  if (process.env.STOCKFISH_PATH) return process.env.STOCKFISH_PATH;
  const bundled = BUNDLED[process.platform];
  return bundled && existsSync(bundled) ? bundled : "stockfish";
}
