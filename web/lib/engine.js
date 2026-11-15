// The app's recognition logic for the browser, ported from Python so the web app needs no server:
//   normalise      = Whisper's BasicTextNormalizer as used in src/scoring.normalise
//   words / fluent = src/phrase_match._words / fluent (written stutter repetitions removed, with the stoplist of short real words)
//   wordsWithConfidence = app/engine.words_with_confidence (greedy CTC, lowest token probability per word)
//   PhraseList.closest  = app/engine.PhraseList.closest (normalised Levenshtein similarity, same tie order as Python)
// tests/web/engine.test.mjs checks every function against outputs saved from the Python code (tests/fixtures/web_engine_cases.json).

export const WORD_MARK = "▁";  // sentencepiece mark for the start of a word
export const UNK_LABELS = new Set(["<unk>", "[UNK]", "<UNK>"]);
export const STOP = new Set(["mu", "i", "ku", "ni", "na", "u", "a", "ya", "ka", "ba", "ha", "kwa", "nk", "no"]);

// ---------- text normalisation ----------
const SYMBOLS = /[\p{M}\p{S}\p{P}]/gu;  // Unicode categories M (marks), S (symbols), P (punctuation): replaced by a space

/** Whisper BasicTextNormalizer (no diacritic removal), then trimmed: same as src/scoring.normalise. */
export function normalise(text) {
  let s = String(text).toLowerCase();
  s = s.replace(/[<[][^>\]]*[>\]]/g, "");  // words between brackets
  s = s.replace(/\(([^)]+?)\)/g, "");      // words between parentheses
  s = s.normalize("NFKC").replace(SYMBOLS, " ").toLowerCase();
  return s.replace(/\s+/g, " ").trim();
}

/** Lower-case words, keeping letters, digits, underscore and the apostrophe (Python's [^\w' ] rule). */
export function words(text) {
  return String(text).toLowerCase().replace(/[^\p{L}\p{N}_' ]/gu, " ").split(/\s+/).filter(Boolean);
}

function isRep(a, b) {
  return a === b || (!STOP.has(a) && a.length < b.length && b.startsWith(a));
}

/** Remove written stutter repetitions: "mu mu mu gihe" -> "mu gihe", "nyo nyohereza" -> "nyohereza". */
export function fluent(text) {
  const w = words(text);
  return w.filter((x, i) => !(i + 1 < w.length && isRep(x, w[i + 1]))).join(" ");
}

export function fluentNorm(text) {
  return normalise(fluent(text));
}

// ---------- greedy CTC decoding with a confidence per word ----------
/**
 * logprobs: flat Float32Array of frames x vocab log probabilities. Returns [{word, confidence}], where confidence is the lowest
 * probability (0 to 1, rounded to 3 decimals) of the tokens that make the word. Blank is the empty label.
 */
export function wordsWithConfidence(logprobs, frames, vocab, labels) {
  const blank = labels.indexOf("");
  const out = [["", 1.0]];
  let prev = -1;
  for (let t = 0; t < frames; t++) {
    const row = t * vocab;
    let best = 0, bestValue = -Infinity;
    for (let v = 0; v < vocab; v++) if (logprobs[row + v] > bestValue) { bestValue = logprobs[row + v]; best = v; }
    const repeat = t > 0 && best === prev;
    prev = best;
    if (best === blank || repeat || UNK_LABELS.has(labels[best])) continue;
    const prob = Math.exp(bestValue);
    const parts = labels[best].split(WORD_MARK).join(" ").split(" ");
    parts.forEach((part, j) => {
      if (j > 0) out.push(["", 1.0]);
      if (part) {
        const last = out[out.length - 1];
        last[0] += part;
        last[1] = Math.min(last[1], prob);
      }
    });
  }
  return out.filter(([w]) => w).map(([word, c]) => ({ word, confidence: Math.round(c * 1000) / 1000 }));
}

// ---------- phrase matching ----------
/** Levenshtein distance over Unicode code points. */
export function levenshtein(a, b) {
  const x = Array.from(a), y = Array.from(b);
  if (!x.length) return y.length;
  if (!y.length) return x.length;
  let prevRow = Array.from({ length: y.length + 1 }, (_, j) => j);
  for (let i = 1; i <= x.length; i++) {
    const row = [i];
    for (let j = 1; j <= y.length; j++) {
      row[j] = Math.min(prevRow[j] + 1, row[j - 1] + 1, prevRow[j - 1] + (x[i - 1] === y[j - 1] ? 0 : 1));
    }
    prevRow = row;
  }
  return prevRow[y.length];
}

/** rapidfuzz Levenshtein.normalized_similarity: 1 - distance / longer length (1 for two empty strings). */
export function similarity(a, b) {
  const longest = Math.max(Array.from(a).length, Array.from(b).length);
  return longest === 0 ? 1 : 1 - levenshtein(a, b) / longest;
}

function round3(x) {
  return Math.round(x * 1000) / 1000;
}

export class PhraseList {
  /** rows: [{phrase, meaning}] */
  constructor(rows) {
    this.phrases = rows.map(r => r.phrase ?? "");
    this.meanings = rows.map(r => r.meaning ?? "");
    this.norm = this.phrases.map(fluentNorm);
  }

  /** The k closest phrases to a transcript (repetitions removed first). Ties: the later phrase first, as in Python's sorted(reverse=True). */
  closest(text, k = 3) {
    const query = fluentNorm(text);
    if (!query || !this.phrases.length) return [];
    const scored = this.norm.map((n, i) => [similarity(query, n), i]);
    scored.sort((p, q) => (q[0] - p[0]) || (q[1] - p[1]));
    return scored.slice(0, k).map(([s, i]) => ({ phrase: this.phrases[i], meaning: this.meanings[i], similarity: round3(s) }));
  }
}

/** Everything the page shows for one recording, same fields as app/engine.Engine.recognise. */
export function recognise(logprobs, frames, vocab, labels, phraseList, k = 3) {
  const w = wordsWithConfidence(logprobs, frames, vocab, labels);
  const verbatim = w.map(x => x.word).join(" ");
  return { verbatim, fluent: fluent(verbatim), words: w, phrases: phraseList ? phraseList.closest(verbatim, k) : [] };
}
