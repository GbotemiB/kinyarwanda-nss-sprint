// The installable, offline parts of the web app: manifest, icons, and the service worker's file list.
import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";

import { CACHE_NAME } from "../../web/lib/models.js";

const WEB = new URL("../../web/", import.meta.url);
const read = p => fs.readFileSync(new URL(p, WEB), "utf8");
const exists = p => fs.existsSync(new URL(p, WEB));
const sw = read("sw.js");
const shell = JSON.parse(sw.match(/const SHELL = (\[[\s\S]*?\]);/)[1].replace(/,\s*\]/, "]"));

function pngSize(path) {
  const b = fs.readFileSync(new URL(path, WEB));
  assert.equal(b.toString("ascii", 1, 4), "PNG", path);
  return [b.readUInt32BE(16), b.readUInt32BE(20)];
}

test("manifest has the fields an installable app needs, and its icons exist at the stated sizes", () => {
  const m = JSON.parse(read("manifest.webmanifest"));
  for (const key of ["name", "short_name", "start_url", "scope", "display", "icons", "theme_color", "background_color"]) assert.ok(m[key], key);
  assert.equal(m.display, "standalone");
  const sizes = m.icons.map(i => i.sizes);
  assert.ok(sizes.includes("192x192") && sizes.includes("512x512"));
  assert.ok(m.icons.some(i => i.purpose === "maskable"));
  for (const icon of m.icons) assert.deepEqual(pngSize(icon.src), icon.sizes.split("x").map(Number), icon.src);
});

test("the page links the manifest and icons, and registers the service worker", () => {
  const html = read("index.html");
  assert.match(html, /rel="manifest" href="manifest.webmanifest"/);
  assert.match(html, /rel="apple-touch-icon" href="icons\/apple-touch-icon.png"/);
  assert.match(read("app.js"), /serviceWorker\.register\("sw.js"\)/);
});

test("every file the service worker keeps exists (onnxruntime files once `npm run build` has run in web/)", () => {
  assert.ok(shell.includes("index.html") && shell.includes("app.js") && shell.includes("lib/asr-worker.js"));
  for (const f of shell) {
    if (f === "./" || (f.startsWith("vendor/") && !exists("vendor/ort/"))) continue;
    assert.ok(exists(f), f);
  }
});

test("every file the app imports is kept for offline use", () => {
  const imported = new Set(["app.js", "lib/engine.js", "lib/models.js", "lib/asr-worker.js", "data/phrases-ky.json", "data/phrases-en.json",
    "vendor/ort/ort.wasm.min.mjs", "vendor/ort/ort-wasm-simd-threaded.mjs", "vendor/ort/ort-wasm-simd-threaded.wasm"]);
  for (const f of imported) assert.ok(shell.includes(f), f);
});

test("updating the app never deletes the downloaded models", () => {
  const prefix = sw.match(/const SHELL_PREFIX = "([^"]+)"/)[1];
  assert.ok(!CACHE_NAME.startsWith(prefix), "model cache must not share the shell prefix");
  assert.match(sw, /k\.startsWith\(SHELL_PREFIX\) && k !== VERSION/);
  assert.match(sw, /origin !== self\.location\.origin\) return/, "model downloads from Hugging Face are not intercepted");
});

test("free speech is the default start screen", () => {
  assert.match(read("app.js"), /const DEFAULTS = \{[^}]*start: "free"/);
  const html = read("index.html");
  assert.match(html, /data-tab="free" aria-selected="true"/);
  assert.match(html, /<section id="phrase" hidden>/);
  assert.match(html, /<section id="free">/);
});

test("an install banner sits at the top of the page, and catches the install event early", () => {
  const html = read("index.html");
  const main = html.indexOf("<main>");
  assert.ok(html.indexOf('id="install-banner"') > main && html.indexOf('id="install-banner"') < html.indexOf('id="model-panel"'), "banner first in main");
  assert.ok(html.indexOf("__installEvent = e") < html.indexOf('src="app.js"'), "early listener runs before the app script");
  const js = read("app.js");
  assert.match(js, /\$\("install-banner"\)\.hidden = standalone\(\) \|\| !help \|\| bannerPaused\(\)/, "never shown inside the installed app");
  assert.match(js, /if \(isIos\(\)\)[^\n]*Add to Home Screen/, "iPhone gets the Share steps");
  assert.match(js, /BANNER_PAUSE_DAYS = 3/);
  assert.ok(html.includes('id="install-btn"'), "Settings keeps its install section");
});

test("a language switch on the main screen does the same as Settings > Language", () => {
  const html = read("index.html");
  const main = html.indexOf("<main>");
  const sw = html.indexOf('class="lang-switch"');
  assert.ok(sw > main && sw < html.indexOf('id="model-panel"'), "switch sits at the top of the main screen");
  assert.match(html, /data-lang="ky"[^>]*>Kinyarwanda</);
  assert.match(html, /data-lang="en"[^>]*>English</);
  const js = read("app.js");
  assert.match(js, /bindSetting\("set-language", "language", v => v, "value", \(\) => switchLanguage\(settings\.language\)\)/);
  assert.match(js, /\$\("set-language"\)\.value = language;/, "the Settings dropdown follows the switch");
  assert.match(js, /if \(document\.querySelector\("\.rec\.recording"\)\) return;/, "no switch during a recording");
  assert.match(js, /b\.setAttribute\("aria-pressed", String\(b\.dataset\.lang === settings\.language\)\)/);
});
