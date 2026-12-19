// Copies runtime files from node_modules into public/, so the served files always match the
// installed package versions. Runs automatically before `npm run dev` and `npm run build`.
//  - ONNX Runtime Web's WebAssembly file -> public/ort/      (runs the trained model)
//  - Stockfish 19 lite, single-threaded  -> public/engine/   (Stockfish opponent and draw offers;
//    needs no special server headers, so it works on any static host)
import { copyFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const copies = [
  ["onnxruntime-web/dist", "ort", ["ort-wasm-simd-threaded.wasm"]],
  ["stockfish/bin", "engine", ["stockfish-19-lite-single.js", "stockfish-19-lite-single.wasm"]],
];

for (const [fromDir, toName, files] of copies) {
  const toDir = join(root, "public", toName);
  mkdirSync(toDir, { recursive: true });
  for (const file of files) {
    copyFileSync(join(root, "node_modules", fromDir, file), join(toDir, file));
    console.log(`copied ${file} to public/${toName}`);
  }
}
