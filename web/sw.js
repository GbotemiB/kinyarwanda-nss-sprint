// Service worker: keeps the app's own files (page, scripts, phrase lists, onnxruntime, icons) so the app opens without internet.
// The speech models are NOT handled here: lib/asr-worker.js downloads them on request and keeps them in their own cache
// (speak-easy-models-*), which this worker never deletes.
// Strategy: network first (so updates arrive), the saved copy when offline or when the network takes longer than 4 s.
// When any file in SHELL changes in a way that matters offline, raise VERSION.
const VERSION = "speak-easy-shell-v1";
const SHELL_PREFIX = "speak-easy-shell-";
const SHELL = [
  "./",
  "index.html",
  "app.js",
  "lib/engine.js",
  "lib/models.js",
  "lib/asr-worker.js",
  "data/phrases-ky.json",
  "data/phrases-en.json",
  "manifest.webmanifest",
  "icons/icon-192.png",
  "icons/icon-512.png",
  "icons/icon-maskable-512.png",
  "icons/apple-touch-icon.png",
  "icons/favicon-32.png",
  "vendor/ort/ort.wasm.min.mjs",
  "vendor/ort/ort-wasm-simd-threaded.mjs",
  "vendor/ort/ort-wasm-simd-threaded.wasm",
];
const NETWORK_TIMEOUT_MS = 4000;

self.addEventListener("install", event => {
  event.waitUntil(caches.open(VERSION).then(cache => cache.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", event => {
  event.waitUntil(
    caches.keys()
      .then(keys => Promise.all(keys.filter(k => k.startsWith(SHELL_PREFIX) && k !== VERSION).map(k => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

function withTimeout(promise, ms) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("timeout")), ms);
    promise.then(v => { clearTimeout(timer); resolve(v); }, e => { clearTimeout(timer); reject(e); });
  });
}

async function networkFirst(request) {
  const cache = await caches.open(VERSION);
  try {
    const response = await withTimeout(fetch(request), NETWORK_TIMEOUT_MS);
    if (response.ok && response.type === "basic") cache.put(request, response.clone());
    return response;
  } catch (e) {
    const saved = await cache.match(request, { ignoreSearch: true });
    if (saved) return saved;
    if (request.mode === "navigate") return (await cache.match("index.html")) || Response.error();
    return Response.error();
  }
}

self.addEventListener("fetch", event => {
  const request = event.request;
  if (request.method !== "GET") return;
  if (new URL(request.url).origin !== self.location.origin) return;  // model downloads from Hugging Face: not ours
  event.respondWith(networkFirst(request));
});
