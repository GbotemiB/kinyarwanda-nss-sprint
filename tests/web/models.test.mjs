// web/lib/models.js and the web app's files: pinned model revisions, and nothing that needs the laptop server or private data.
import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";

import { CACHE_NAME, MODELS, fileUrl, sizeMB } from "../../web/lib/models.js";

const ROOT = new URL("../../", import.meta.url);
const read = p => fs.readFileSync(new URL(p, ROOT), "utf8");

test("every model is pinned to a full commit id, not a branch", () => {
  for (const [lang, m] of Object.entries(MODELS)) {
    assert.match(m.revision, /^[0-9a-f]{40}$/, lang);
    assert.equal(fileUrl(lang, m.model), `https://huggingface.co/${m.repo}/resolve/${m.revision}/${m.model}`);
    assert.ok(!fileUrl(lang, m.model).includes("/main/"));
  }
});

test("model sizes are known, so a cut-off download is caught", () => {
  for (const [lang, m] of Object.entries(MODELS)) {
    assert.ok(Number.isInteger(m.bytes) && m.bytes > 50e6, lang);
    assert.equal(sizeMB(lang), Math.round(m.bytes / 1e6));
  }
  assert.ok(CACHE_NAME.length > 0);
});

test("the app uses the int8 models of both languages", () => {
  assert.deepEqual(Object.keys(MODELS).sort(), ["en", "ky"]);
  for (const m of Object.values(MODELS)) assert.equal(m.model, "model.int8.onnx");
});

test("the web app needs no server API and ships no CDLI sentences", () => {
  for (const f of ["web/index.html", "web/app.js", "web/lib/asr-worker.js"]) {
    const src = read(f);
    assert.ok(!src.includes("/api/"), `${f} calls the laptop server`);
    assert.ok(!/cdli\.csv|data\/phrases\//.test(src), `${f} refers to the private CDLI phrase files`);
  }
  const files = fs.readdirSync(new URL("web/data/", ROOT));
  assert.deepEqual(files.sort(), ["phrases-en.json", "phrases-ky.json"]);
});
