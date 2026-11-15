// web/lib/engine.js against the Python outputs saved in tests/fixtures/web_engine_cases.json (tests/web/make_engine_fixtures.py).
// Run: node --test tests/web/
import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";

import * as engine from "../../web/lib/engine.js";

const ROOT = new URL("../../", import.meta.url);
const cases = JSON.parse(fs.readFileSync(new URL("tests/fixtures/web_engine_cases.json", ROOT), "utf8"));
const phraseRows = lang => JSON.parse(fs.readFileSync(new URL(`web/data/phrases-${lang}.json`, ROOT), "utf8"));

function dense(frames, vocab, low) {
  const m = new Float32Array(frames.length * vocab).fill(low);
  frames.forEach(([tok, value], t) => { m[t * vocab + tok] = value; });
  return m;
}

const near = (a, b) => Math.abs(a - b) <= 0.0011;  // Python round() and Math.round can differ in the third decimal

test("normalise matches Whisper BasicTextNormalizer", () => {
  for (const c of cases.text) assert.equal(engine.normalise(c.text), c.normalise, JSON.stringify(c.text));
});

test("words, fluent and fluentNorm match phrase_match", () => {
  for (const c of cases.text) {
    assert.deepEqual(engine.words(c.text), c.words, JSON.stringify(c.text));
    assert.equal(engine.fluent(c.text), c.fluent, JSON.stringify(c.text));
    assert.equal(engine.fluentNorm(c.text), c.fluent_norm, JSON.stringify(c.text));
  }
});

test("wordsWithConfidence matches app/engine.words_with_confidence", () => {
  for (const c of cases.decode) {
    const labels = cases.labels[c.language];
    const got = engine.wordsWithConfidence(dense(c.frames, labels.length, cases.low), c.frames.length, labels.length, labels);
    assert.deepEqual(got.map(w => w.word), c.words.map(w => w.word));
    got.forEach((w, i) => assert.ok(near(w.confidence, c.words[i].confidence), `${w.confidence} vs ${c.words[i].confidence}`));
    assert.equal(got.map(w => w.word).join(" "), c.greedy_text, "joined words equal the greedy text");
  }
});

test("phrase lists in web/data are the everyday CSVs", () => {
  for (const lang of ["ky", "en"]) {
    const rows = phraseRows(lang);
    assert.ok(rows.length > 100);
    assert.ok(rows.every(r => typeof r.phrase === "string" && typeof r.meaning === "string"));
  }
});

test("PhraseList.closest matches app/engine.PhraseList.closest, including tie order", () => {
  const lists = { ky: new engine.PhraseList(phraseRows("ky")), en: new engine.PhraseList(phraseRows("en")) };
  for (const c of cases.phrases) {
    const got = lists[c.language].closest(c.query, c.k);
    assert.deepEqual(got.map(p => p.phrase), c.closest.map(p => p.phrase), `${c.language} ${JSON.stringify(c.query)} k=${c.k}`);
    assert.deepEqual(got.map(p => p.meaning), c.closest.map(p => p.meaning));
    got.forEach((p, i) => assert.ok(near(p.similarity, c.closest[i].similarity)));
  }
});

test("levenshtein and similarity basics", () => {
  assert.equal(engine.levenshtein("", ""), 0);
  assert.equal(engine.levenshtein("abc", ""), 3);
  assert.equal(engine.levenshtein("kitten", "sitting"), 3);
  assert.equal(engine.similarity("", ""), 1);
  assert.equal(engine.similarity("abcd", "abcd"), 1);
  assert.equal(engine.levenshtein("\u{1F600}a", "a"), 1, "counts code points, not UTF-16 units");
});

test("recognise returns the same fields as the Python engine", () => {
  const labels = cases.labels.ky;
  const c = cases.decode.find(d => d.language === "ky" && d.words.length > 2);
  const r = engine.recognise(dense(c.frames, labels.length, cases.low), c.frames.length, labels.length, labels,
    new engine.PhraseList(phraseRows("ky")), 3);
  assert.deepEqual(Object.keys(r), ["verbatim", "fluent", "words", "phrases"]);
  assert.equal(r.verbatim, c.greedy_text);
  assert.equal(r.fluent, engine.fluent(c.greedy_text));
  assert.ok(r.phrases.length <= 3);
});
