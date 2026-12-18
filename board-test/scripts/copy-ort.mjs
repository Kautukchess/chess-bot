// Copies ONNX Runtime Web's WebAssembly file from node_modules into public/ort,
// so the served .wasm always matches the installed onnxruntime-web version.
// Runs automatically before `npm run dev` and `npm run build`.
import { copyFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const file = "ort-wasm-simd-threaded.wasm";
const from = join(root, "node_modules", "onnxruntime-web", "dist", file);
const toDir = join(root, "public", "ort");

mkdirSync(toDir, { recursive: true });
copyFileSync(from, join(toDir, file));
console.log(`copied ${file} to public/ort`);
