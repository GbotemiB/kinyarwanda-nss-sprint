// The recognition model per language: public Hugging Face repos, pinned to one revision so a new upload cannot change the app
// silently. To update a model: change `revision` (the cache key changes with it, so phones download the new one once).
export const MODELS = {
  ky: {
    name: "Ikinyarwanda",
    repo: "oluwagbotty/nemo-ctc-ky-ft-10ep-noise-onnx",
    revision: "1499e6e60ffab4fe375058df367a9f4ef18178d1",
    model: "model.int8.onnx",
    labels: "labels.json",
    bytes: 196215335,
  },
  en: {
    name: "English",
    repo: "oluwagbotty/fastconformer-ctc-en-ft-10ep-noise-onnx",
    revision: "5de8501f9d604cf1758347e046df4fb7d663f85b",
    model: "model.int8.onnx",
    labels: "labels.json",
    bytes: 184465502,
  },
};

export const CACHE_NAME = "speak-easy-models-v1";

export function fileUrl(language, file) {
  const m = MODELS[language];
  return `https://huggingface.co/${m.repo}/resolve/${m.revision}/${file}`;
}

export function sizeMB(language) {
  return Math.round(MODELS[language].bytes / 1e6);
}
