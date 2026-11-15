// web/build.mjs and web/vercel.json: what Vercel publishes, and the headers the app needs.
import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";

import { PUBLISH } from "../../web/build.mjs";

const WEB = new URL("../../web/", import.meta.url);
const vercel = JSON.parse(fs.readFileSync(new URL("vercel.json", WEB), "utf8"));
const sw = fs.readFileSync(new URL("sw.js", WEB), "utf8");
const shell = JSON.parse(sw.match(/const SHELL = (\[[\s\S]*?\]);/)[1].replace(/,\s*\]/, "]"));

test("only app files are published: no Python, spike page, server or node_modules", () => {
  for (const f of PUBLISH) assert.ok(!/\.py$|^spike\/|^node_modules\/|serve|build\.mjs|package/.test(f), f);
});

test("everything the service worker keeps is published", () => {
  for (const f of shell) if (f !== "./") assert.ok(PUBLISH.includes(f), f);
});

test("vercel.json builds into dist and sends the headers for threads and the microphone", () => {
  assert.equal(vercel.outputDirectory, "dist");
  assert.equal(vercel.buildCommand, "npm run build");
  const all = vercel.headers.find(h => h.source === "/(.*)").headers;
  const get = k => (all.find(h => h.key === k) || {}).value;
  assert.equal(get("Cross-Origin-Opener-Policy"), "same-origin");
  assert.equal(get("Cross-Origin-Embedder-Policy"), "credentialless", "credentialless keeps the Hugging Face model download working");
  assert.equal(get("Permissions-Policy"), "microphone=(self)");
  const swHeaders = vercel.headers.find(h => h.source === "/sw.js").headers;
  assert.ok(swHeaders.some(h => h.key === "Cache-Control" && h.value === "no-cache"), "a new service worker must reach phones");
});

test("onnxruntime-web is pinned to an exact version", () => {
  const pkg = JSON.parse(fs.readFileSync(new URL("package.json", WEB), "utf8"));
  assert.match(pkg.devDependencies["onnxruntime-web"], /^\d+\.\d+\.\d+$/);
});
