// Build for Vercel (and for local testing): `npm ci && npm run build` in web/.
// 1. Copies the onnxruntime-web files the app needs from node_modules into vendor/ort/ (used by the page and the spike locally).
// 2. Assembles dist/ with ONLY the files the app serves (an allow list), so the spike page, Python scripts and node_modules are
//    never published. Vercel publishes dist/ (vercel.json).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ORT_FILES = ["ort.wasm.min.js", "ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"];
export const PUBLISH = [
  "index.html", "app.js", "sw.js", "manifest.webmanifest",
  "lib/engine.js", "lib/models.js", "lib/asr-worker.js",
  "data/phrases-ky.json", "data/phrases-en.json",
  "icons/icon-192.png", "icons/icon-512.png", "icons/icon-maskable-512.png", "icons/apple-touch-icon.png", "icons/favicon-32.png",
  ...ORT_FILES.filter(f => f !== "ort.wasm.min.js").map(f => `vendor/ort/${f}`),
];

function copy(from, to) {
  fs.mkdirSync(path.dirname(to), { recursive: true });
  fs.copyFileSync(from, to);
}

export function build() {
  const ortDist = path.join(HERE, "node_modules", "onnxruntime-web", "dist");
  if (!fs.existsSync(ortDist)) throw new Error("onnxruntime-web is not installed: run `npm ci` in web/ first");
  const version = JSON.parse(fs.readFileSync(path.join(HERE, "node_modules", "onnxruntime-web", "package.json"), "utf8")).version;
  for (const f of ORT_FILES) copy(path.join(ortDist, f), path.join(HERE, "vendor", "ort", f));
  fs.writeFileSync(path.join(HERE, "vendor", "ort", "VERSION"), version + "\n");

  const dist = path.join(HERE, "dist");
  fs.rmSync(dist, { recursive: true, force: true });
  let bytes = 0;
  for (const f of PUBLISH) {
    copy(path.join(HERE, f), path.join(dist, f));
    bytes += fs.statSync(path.join(dist, f)).size;
  }
  console.log(`onnxruntime-web ${version}; dist/: ${PUBLISH.length} files, ${(bytes / 1e6).toFixed(1)} MB`);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) build();
