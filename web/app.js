// Speak Easy in the browser: the same screens as the laptop app (app/static/index.html), but the speech model runs on this device
// (lib/asr-worker.js) and the text logic is lib/engine.js. Nothing is sent to a server; audio lives only in memory for one request.
import { PhraseList, recognise } from "./lib/engine.js";
import { MODELS, sizeMB } from "./lib/models.js";

const $ = id => document.getElementById(id);
const SR = 16000;
const MAX_SECONDS = 120;  // a safety limit only, far above a normal phrase
const THREADS = self.crossOriginIsolated ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 1)) : 1;

// ---------- settings (per-viewer conveniences only; the page works without storage) ----------
const DEFAULTS = { language: "ky", start: "free", threshold: 0.45, scale: 1, voice: true, fluent: true };
function loadSettings() {
  try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem("speak-easy-web-settings") || "{}") }; } catch (e) { return { ...DEFAULTS }; }
}
function saveSettings() { try { localStorage.setItem("speak-easy-web-settings", JSON.stringify(settings)); } catch (e) { /* storage blocked */ } }
const settings = loadSettings();
if (!MODELS[settings.language]) settings.language = DEFAULTS.language;

// ---------- the model worker ----------
const worker = new Worker(new URL("./lib/asr-worker.js", import.meta.url), { type: "module" });
let nextId = 1;
const pending = new Map();
worker.onmessage = ({ data }) => {
  const p = pending.get(data.id);
  if (!p) return;
  if (data.type === "progress") { if (p.onProgress) p.onProgress(data.fraction); return; }
  pending.delete(data.id);
  if (data.type === "error") p.reject(new Error(data.message)); else p.resolve(data);
};
worker.onerror = e => { for (const p of pending.values()) p.reject(new Error(e.message || "worker stopped")); pending.clear(); };
function call(type, payload = {}, onProgress = null, transfer = []) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, onProgress });
    worker.postMessage({ id, type, ...payload }, transfer);
  });
}

// ---------- model state for the chosen language ----------
// states: checking, missing, downloading, preparing, ready, problem
const model = { language: null, state: "checking", labels: null, phrases: null, progress: 0, message: "" };
const phraseLists = {};
async function phrasesFor(language) {
  if (!phraseLists[language]) {
    const r = await fetch(`data/phrases-${language}.json`);
    phraseLists[language] = new PhraseList(await r.json());
  }
  return phraseLists[language];
}

function setModel(state, extra = {}) {
  Object.assign(model, { state }, extra);
  renderModel();
}

function renderModel(progressOnly = false) {
  const name = MODELS[model.language].name, mb = sizeMB(model.language);
  const panel = $("model-panel"), text = $("model-text"), bar = $("model-progress"), btn = $("model-download");
  panel.hidden = model.state === "ready";
  bar.hidden = model.state !== "downloading";
  btn.hidden = !["missing", "problem"].includes(model.state);
  if (model.state === "checking") text.textContent = "Checking this device…";
  if (model.state === "missing") {
    text.textContent = `To use ${name}, download its speech model once (${mb} MB, Wi-Fi recommended). After that it works without internet.`;
    btn.textContent = `Download ${name} (${mb} MB)`;
  }
  if (model.state === "downloading") { text.textContent = `Downloading ${name}: ${Math.round(model.progress * 100)}%`; bar.value = model.progress; }
  if (model.state === "preparing") text.textContent = "Getting ready… this takes a few seconds.";
  if (model.state === "problem") { text.textContent = model.message; btn.textContent = "Try again"; }
  for (const b of document.querySelectorAll(".rec")) if (!b.classList.contains("recording")) b.disabled = model.state !== "ready";
  if (!progressOnly) renderModelsList();
}

async function useLanguage(language) {
  model.language = language;
  setModel("checking");
  try {
    const { saved } = await call("status", { language });
    if (model.language !== language) return;  // the person switched again meanwhile
    if (saved) await prepare(language); else setModel("missing");
  } catch (e) { setModel("problem", { message: "Something did not work while checking this device. Please try again." }); }
}

async function prepare(language) {
  setModel("preparing");
  try {
    const [r, phrases] = await Promise.all([call("prepare", { language, threads: THREADS }), phrasesFor(language)]);
    if (model.language !== language) return;
    setModel("ready", { labels: r.labels, phrases });
  } catch (e) {
    if (model.language !== language) return;
    if (e.message === "not saved") setModel("missing");
    else setModel("problem", { message: "The speech model could not start on this device. Please try again." });
  }
}

async function download(language) {
  setModel("downloading", { progress: 0 });
  try {
    await call("download", { language }, fraction => { if (model.language === language) { model.progress = fraction; renderModel(true); } });
    try { if (navigator.storage && navigator.storage.persist) await navigator.storage.persist(); } catch (e) { /* not supported */ }
    if (model.language === language) await prepare(language); else renderModelsList();
  } catch (e) {
    if (model.language === language) setModel("problem", { message: `The download did not finish (${e.message}). Check the internet connection and try again.` });
  }
}
$("model-download").addEventListener("click", () => download(model.language));

// ---------- settings screen: models on this device ----------
async function renderModelsList() {
  const list = $("models-list");
  const rows = await Promise.all(Object.keys(MODELS).map(async lang => [lang, (await call("status", { language: lang }).catch(() => ({ saved: false }))).saved]));
  list.innerHTML = "";
  for (const [lang, saved] of rows) {
    const line = document.createElement("div"); line.className = "model-line";
    const label = document.createElement("span");
    label.textContent = `${MODELS[lang].name}: ${saved ? "saved, works offline" : `not on this device (${sizeMB(lang)} MB)`}`;
    const b = document.createElement("button"); b.className = "btn";
    const busy = model.language === lang && ["downloading", "preparing"].includes(model.state);
    b.disabled = busy;
    if (saved) {
      b.textContent = "Remove";
      b.addEventListener("click", async () => { await call("remove", { language: lang }); if (model.language === lang) setModel("missing"); else renderModelsList(); });
    } else {
      b.textContent = busy ? "Downloading…" : "Download";
      b.addEventListener("click", () => { if (model.language === lang) download(lang); else downloadOther(lang); });
    }
    line.append(label, b);
    list.appendChild(line);
  }
  try {
    const est = await navigator.storage.estimate();
    $("storage-note").textContent = `Space used by this app: ${Math.round((est.usage || 0) / 1e6)} MB.`;
  } catch (e) { $("storage-note").textContent = ""; }
}
async function downloadOther(language) {
  try { await call("download", { language }); } catch (e) { voiceNote("That download did not finish. Please try again."); }
  renderModelsList();
}

// ---------- settings binding ----------
function applySettings() {
  document.documentElement.style.setProperty("--scale", settings.scale);
  document.documentElement.lang = settings.language === "ky" ? "rw" : "en";
  const canSpeak = settings.voice && hasVoice(settings.language);
  for (const b of document.querySelectorAll(".speak-btn")) b.hidden = !canSpeak;
  $("voice-availability").textContent = hasVoice(settings.language) ? "" : "This device has no voice for this language yet, so the text stays on the screen.";
  $("threshold-value").textContent = `${Math.round(settings.threshold * 100)}%`;
  for (const b of document.querySelectorAll(".lang-switch button")) b.setAttribute("aria-pressed", String(b.dataset.lang === settings.language));
}
function bindSetting(id, key, parse = v => v, prop = "value", after = null) {
  const el = $(id);
  el[prop] = settings[key];
  el.addEventListener("input", () => { settings[key] = parse(el[prop]); saveSettings(); applySettings(); if (after) after(); });
}
bindSetting("set-language", "language", v => v, "value", () => switchLanguage(settings.language));
// The switch at the top of the main screen: the same as Settings > Language, kept in sync both ways.
function switchLanguage(language) {
  if (!MODELS[language]) return;
  if (document.querySelector(".rec.recording")) return;  // never send a recording to the other language's model
  const changed = language !== model.language;
  settings.language = language; saveSettings();
  $("set-language").value = language;
  applySettings();
  if (!changed) return;
  clearResults();
  useLanguage(language);
}
for (const b of document.querySelectorAll(".lang-switch button")) b.addEventListener("click", () => switchLanguage(b.dataset.lang));
bindSetting("set-start", "start");
bindSetting("set-threshold", "threshold", Number);
bindSetting("set-scale", "scale", Number);
bindSetting("set-voice", "voice", Boolean, "checked");
bindSetting("set-fluent", "fluent", Boolean, "checked");

// ---------- tabs ----------
function showTab(name) {
  for (const t of document.querySelectorAll("[role=tab]")) t.setAttribute("aria-selected", t.dataset.tab === name);
  for (const s of document.querySelectorAll("main > section")) s.hidden = s.id !== name;
}
for (const t of document.querySelectorAll("[role=tab]")) t.addEventListener("click", () => showTab(t.dataset.tab));
showTab(settings.start);

// ---------- voice: the browser's own voices only (no Kinyarwanda voice on most devices yet) ----------
function voices() { return "speechSynthesis" in window ? speechSynthesis.getVoices() : []; }
function hasVoice(language) {
  const prefix = language === "ky" ? "rw" : "en";
  return voices().some(v => v.lang.toLowerCase().startsWith(prefix));
}
if ("speechSynthesis" in window) { speechSynthesis.getVoices(); speechSynthesis.onvoiceschanged = applySettings; }
function voiceNote(text) { $("voice-note").textContent = text; if (text) setTimeout(() => { $("voice-note").textContent = ""; }, 6000); }
function speak(text) {
  if (!text) return;
  const prefix = settings.language === "ky" ? "rw" : "en";
  const voice = voices().find(v => v.lang.toLowerCase().startsWith(prefix));
  if (!voice) { voiceNote("The voice could not play here. The text is on the screen."); return; }
  const u = new SpeechSynthesisUtterance(text); u.voice = voice; u.lang = voice.lang;
  speechSynthesis.cancel(); speechSynthesis.speak(u);
}
applySettings();

// ---------- recording: tap to start, tap to finish; never stops on silence ----------
function resample16k(samples, rate) {
  if (rate === SR) return samples;
  const ratio = rate / SR, n = Math.floor(samples.length / ratio), out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = Math.floor(i * ratio), b = Math.max(a + 1, Math.floor((i + 1) * ratio));
    let sum = 0; for (let j = a; j < b && j < samples.length; j++) sum += samples[j];
    out[i] = Math.max(-1, Math.min(1, sum / (b - a)));
  }
  return out;
}
class Recorder {
  async start() {
    this.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: true } });
    this.ctx = new AudioContext();
    await this.ctx.resume();
    const source = this.ctx.createMediaStreamSource(this.stream);
    this.node = this.ctx.createScriptProcessor(4096, 1, 1);
    this.chunks = [];
    this.node.onaudioprocess = e => this.chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    source.connect(this.node); this.node.connect(this.ctx.destination);
  }
  async stop() {
    this.node.disconnect(); this.stream.getTracks().forEach(t => t.stop());
    const rate = this.ctx.sampleRate; await this.ctx.close();
    const all = new Float32Array(this.chunks.reduce((n, c) => n + c.length, 0));
    let o = 0; for (const c of this.chunks) { all.set(c, o); o += c.length; }
    return resample16k(all, rate);
  }
}

async function recogniseAudio(audio, k) {
  if (model.state !== "ready") throw new Error("model not ready");
  const r = await call("run", { audio }, null, [audio.buffer]);
  return recognise(r.logprobs, r.frames, r.vocab, model.labels, model.phrases, k);
}

function recordButton(button, hint, onResult, k) {
  let rec = null, timer = null, started = 0;
  const idle = () => { button.textContent = "Tap to speak"; button.classList.remove("recording"); };
  async function finish() {
    clearInterval(timer);
    const audio = await rec.stop(); rec = null; idle();
    button.disabled = true; hint.textContent = "Listening back…";
    try {
      if (audio.length < SR * 0.2) hint.textContent = "That was very short. Please try again.";
      else await onResult(await recogniseAudio(audio, k));
    } catch (e) { hint.textContent = "Something did not work. Please try again."; }
    button.disabled = model.state !== "ready";
  }
  button.addEventListener("click", async () => {
    if (rec) return finish();
    try { rec = new Recorder(); await rec.start(); }
    catch (e) { rec = null; hint.textContent = "The microphone is not available. Please allow it in the browser."; return; }
    started = Date.now(); button.textContent = "Tap when done"; button.classList.add("recording");
    hint.textContent = "Listening. Take your time.";
    timer = setInterval(() => {
      const s = Math.floor((Date.now() - started) / 1000);
      hint.textContent = `Listening. Take your time. (${s} s)`;
      if (s >= MAX_SECONDS) finish();
    }, 500);
  });
}

// ---------- phrase mode ----------
function showPhrases(out) {
  const cards = $("phrase-cards"); cards.innerHTML = ""; $("phrase-chosen").hidden = true;
  const good = (out.phrases || []).filter(p => p.similarity >= settings.threshold);
  if (!good.length) { $("phrase-hint").textContent = "Not sure which phrase that was. Try again, or use Free speech."; return; }
  $("phrase-hint").textContent = "Which one did you mean?";
  const canSpeak = settings.voice && hasVoice(settings.language);
  for (const p of good) {
    const card = document.createElement("div"); card.className = "card";
    const b = document.createElement("button"); b.className = "pick";
    b.textContent = p.phrase;
    if (p.meaning) { const m = document.createElement("small"); m.textContent = p.meaning; b.appendChild(m); }
    b.addEventListener("click", () => choose(p));
    card.appendChild(b);
    if (canSpeak) {
      const h = document.createElement("button"); h.className = "hear"; h.textContent = "Hear it";
      h.setAttribute("aria-label", `Hear: ${p.phrase}`);
      h.addEventListener("click", () => speak(p.phrase));
      card.appendChild(h);
    }
    cards.appendChild(card);
  }
}
recordButton($("phrase-rec"), $("phrase-hint"), showPhrases, 3);
function choose(p) {
  $("phrase-cards").innerHTML = ""; $("phrase-hint").textContent = "";
  $("chosen-text").textContent = p.phrase; $("chosen-meaning").textContent = p.meaning || "";
  $("phrase-chosen").hidden = false;
}
$("chosen-speak").addEventListener("click", () => speak($("chosen-text").textContent));
$("chosen-again").addEventListener("click", () => { $("phrase-chosen").hidden = true; $("phrase-hint").textContent = "Take your time. Tap again when you are done."; });

// ---------- free mode ----------
let lastFree = null, showEvery = false;
function showFree(out) {
  lastFree = out; showEvery = !settings.fluent;
  $("free-hint").textContent = lastFree.verbatim ? "Lighter words are ones the app is less sure of." : "Nothing came through. Please try again.";
  renderFree();
}
recordButton($("free-rec"), $("free-hint"), showFree, 1);
function renderFree() {
  const box = $("free-text"); box.innerHTML = ""; $("free-edit").hidden = true; box.hidden = false;
  $("free-result").hidden = !lastFree || !lastFree.verbatim;
  if (!lastFree) return;
  const fluentWords = lastFree.fluent.split(" ");
  const words = showEvery ? lastFree.words : alignFluent(lastFree.words, fluentWords);
  for (const w of words) {
    const s = document.createElement("span"); s.textContent = w.word + " ";
    if (w.confidence < 0.5) s.className = "unsure";
    box.appendChild(s);
  }
  $("free-verbatim").textContent = showEvery ? "Hide repeated words" : "Show every word";
}
function alignFluent(words, fluentWords) {
  // The fluent text keeps the last of each repeated run, so walk from the end and keep matching words.
  const out = []; let j = fluentWords.length - 1;
  for (let i = words.length - 1; i >= 0 && j >= 0; i--) if (words[i].word === fluentWords[j]) { out.unshift(words[i]); j--; }
  return out.length === fluentWords.length ? out : fluentWords.map(w => ({ word: w, confidence: 1 }));
}
$("free-verbatim").addEventListener("click", () => { showEvery = !showEvery; renderFree(); });
function clearResults() {  // results of the other language make no sense after switching
  $("phrase-cards").innerHTML = ""; $("phrase-chosen").hidden = true;
  $("phrase-hint").textContent = "Take your time. Tap again when you are done.";
  lastFree = null; renderFree(); $("free-hint").textContent = "Take your time. Tap again when you are done.";
}
$("free-edit-btn").addEventListener("click", () => {
  const ed = $("free-edit");
  if (ed.hidden) { ed.value = $("free-text").textContent.trim(); ed.hidden = false; $("free-text").hidden = true; ed.focus(); $("free-edit-btn").textContent = "Done"; }
  else { $("free-text").textContent = ed.value; ed.hidden = true; $("free-text").hidden = false; $("free-edit-btn").textContent = "Edit"; }
});
$("free-speak").addEventListener("click", () => speak($("free-edit").hidden ? $("free-text").textContent.trim() : $("free-edit").value.trim()));

// ---------- start ----------
useLanguage(settings.language);

// ---------- offline app (service worker) and install ----------
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("sw.js").catch(() => { /* the app still works online without it */ });
}
let installEvent = window.__installEvent || null;  // caught by the small script in index.html if it fired early
const BANNER_KEY = "speak-easy-install-later", BANNER_PAUSE_DAYS = 3;
const standalone = () => matchMedia("(display-mode: standalone)").matches || navigator.standalone === true;
const isIos = () => /iphone|ipad|ipod/i.test(navigator.userAgent) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
const isAndroid = () => /android/i.test(navigator.userAgent);
function bannerPaused() {
  try { return Date.now() - Number(localStorage.getItem(BANNER_KEY) || 0) < BANNER_PAUSE_DAYS * 864e5; } catch (e) { return false; }
}
function installHelp() {
  if (isIos()) return { text: "In Safari, tap the Share button, then \"Add to Home Screen\".", button: false };  // iOS has no install button
  if (installEvent) return { text: "It opens like an app and works without internet.", button: true };
  if (isAndroid()) return { text: "In the browser menu (\u22ee), choose \"Install app\" or \"Add to Home screen\".", button: false };
  return null;  // a computer without an install option: no banner
}
function renderInstall() {
  const help = installHelp();
  // the banner at the top
  $("install-banner").hidden = standalone() || !help || bannerPaused();
  if (help) {
    $("install-banner-text").textContent = help.text;
    $("install-banner-btn").hidden = !help.button;
    $("install-banner-later").textContent = help.button ? "Not now" : "Got it";
  }
  // the section in Settings
  $("install-btn").hidden = !installEvent;
  if (standalone()) $("install-text").textContent = "Speak Easy is installed on this device.";
  else if (help) $("install-text").textContent = help.button ? "Add Speak Easy to the home screen to open it like an app, also without internet." : help.text;
  else $("install-text").textContent = "In the browser menu, look for \"Install\" or \"Add to Home screen\".";
}
async function promptInstall() {
  if (!installEvent) return;
  installEvent.prompt();
  try { await installEvent.userChoice; } catch (e) { /* dismissed */ }
  installEvent = null; renderInstall();
}
window.addEventListener("beforeinstallprompt", e => { e.preventDefault(); installEvent = e; renderInstall(); });
window.addEventListener("appinstalled", () => { installEvent = null; renderInstall(); });
$("install-btn").addEventListener("click", promptInstall);
$("install-banner-btn").addEventListener("click", promptInstall);
$("install-banner-later").addEventListener("click", () => {
  try { localStorage.setItem(BANNER_KEY, String(Date.now())); } catch (e) { /* storage blocked: hide for this visit only */ }
  $("install-banner").hidden = true;
});
renderInstall();

// For the automatic browser check (tests/web/check_app.mjs). Not used by the page itself.
window.speakEasy = {
  model,
  download: () => download(model.language),
  recogniseUrl: async (url, k = 3) => {
    const buf = await (await fetch(url)).arrayBuffer();
    const decoded = await new OfflineAudioContext(1, 1, SR).decodeAudioData(buf);
    return recogniseAudio(new Float32Array(decoded.getChannelData(0)), k);
  },
  showPhrases, showFree,
};
