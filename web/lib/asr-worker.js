// Runs the speech model off the page's main thread, so the page stays responsive while the model downloads, prepares (about 15 s on a
// phone) and runs. Messages: {id, type, ...}; every reply carries the same id. Types:
//   status {language}            -> {saved}
//   download {language}          -> progress {fraction} ... then {saved: true}
//   prepare {language, threads}  -> {labels, prepareSeconds}   (from the saved copy; downloads first if not saved)
//   run {audio: Float32Array}    -> {logprobs, frames, vocab, runSeconds}
//   remove {language}            -> {saved: false}
// Errors come back as {id, type: "error", message}.
import * as ort from "../vendor/ort/ort.wasm.min.mjs";
import { CACHE_NAME, MODELS, fileUrl } from "./models.js";

ort.env.wasm.wasmPaths = new URL("../vendor/ort/", import.meta.url).href;

let session = null, sessionLanguage = null, threadsSet = false;

async function openCache() {
  try { return await caches.open(CACHE_NAME); } catch (e) { return null; }  // no Cache Storage (some private windows)
}

async function isSaved(language) {
  const cache = await openCache();
  if (!cache) return false;
  const m = MODELS[language];
  const [model, labels] = await Promise.all([cache.match(fileUrl(language, m.model)), cache.match(fileUrl(language, m.labels))]);
  return Boolean(model && labels);
}

async function download(language, onProgress) {
  const m = MODELS[language];
  const cache = await openCache();
  if (!cache) throw new Error("This browser cannot save files for offline use (private window?).");
  const labelsResponse = await fetch(fileUrl(language, m.labels));
  if (!labelsResponse.ok) throw new Error(`labels download failed (${labelsResponse.status})`);
  const labelsBytes = await labelsResponse.arrayBuffer();

  const response = await fetch(fileUrl(language, m.model));
  if (!response.ok) throw new Error(`model download failed (${response.status})`);
  const reader = response.body.getReader();
  const parts = [];
  let received = 0, lastReport = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    received += value.length;
    if (received - lastReport > 1e6) { onProgress(Math.min(1, received / m.bytes)); lastReport = received; }
  }
  if (received !== m.bytes) throw new Error(`the download was incomplete (${received} of ${m.bytes} bytes). Please try again.`);
  // Save both files only after the whole model arrived, so a broken download never looks saved.
  await cache.put(fileUrl(language, m.labels), new Response(labelsBytes, { headers: { "Content-Type": "application/json" } }));
  await cache.put(fileUrl(language, m.model), new Response(new Blob(parts), { headers: { "Content-Type": "application/octet-stream" } }));
  onProgress(1);
}

async function prepare(language, threads) {
  if (session && sessionLanguage === language) return { labels: session.labels, prepareSeconds: 0 };
  if (!threadsSet) { ort.env.wasm.numThreads = threads; threadsSet = true; }  // can only be set before the first model
  if (session) { await session.inner.release(); session = null; sessionLanguage = null; }  // one model in memory at a time
  const m = MODELS[language];
  const cache = await openCache();
  const modelResponse = cache && await cache.match(fileUrl(language, m.model));
  const labelsResponse = cache && await cache.match(fileUrl(language, m.labels));
  if (!modelResponse || !labelsResponse) throw new Error("not saved");
  const labels = await labelsResponse.json();
  const bytes = new Uint8Array(await modelResponse.arrayBuffer());
  const start = performance.now();
  const inner = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  session = { inner, labels };
  sessionLanguage = language;
  return { labels, prepareSeconds: (performance.now() - start) / 1000 };
}

async function run(audio) {
  if (!session) throw new Error("model not ready");
  const start = performance.now();
  const out = await session.inner.run({
    audio: new ort.Tensor("float32", audio, [1, audio.length]),
    length: new ort.Tensor("int64", BigInt64Array.from([BigInt(audio.length)]), [1]),
  });
  const lp = out[session.inner.outputNames[0]];
  const [, frames, vocab] = lp.dims;
  const logprobs = new Float32Array(lp.data);  // own copy: the output may be a view of onnxruntime's shared memory
  return { logprobs, frames, vocab, runSeconds: (performance.now() - start) / 1000 };
}

async function remove(language) {
  const cache = await openCache();
  if (!cache) return;
  const m = MODELS[language];
  await cache.delete(fileUrl(language, m.model));
  await cache.delete(fileUrl(language, m.labels));
}

self.onmessage = async ({ data }) => {
  const { id, type } = data;
  const reply = (payload, transfer = []) => self.postMessage({ id, type, ...payload }, transfer);
  try {
    if (type === "status") reply({ saved: await isSaved(data.language) });
    else if (type === "download") {
      await download(data.language, fraction => self.postMessage({ id, type: "progress", fraction }));
      reply({ saved: true });
    } else if (type === "prepare") reply(await prepare(data.language, data.threads));
    else if (type === "run") {
      const r = await run(data.audio);
      reply(r, [r.logprobs.buffer]);
    } else if (type === "remove") {
      if (sessionLanguage === data.language && session) { await session.inner.release(); session = null; sessionLanguage = null; }
      await remove(data.language);
      reply({ saved: false });
    } else throw new Error(`unknown message ${type}`);
  } catch (e) {
    self.postMessage({ id, type: "error", message: String(e && e.message || e) });
  }
};
