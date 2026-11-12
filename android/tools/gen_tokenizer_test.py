# Writes app/src/test/java/app/speakeasy/MmsTokenizerTest.kt from the official Hugging Face tokenizer's ids, so the Kotlin
# tokenizer can be checked without Python. Needs transformers and the exported tools vocab (models/tts-kin/vocab.json).
import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
CASES = ["Muraho, murakoze cyane.", "N'abantu 12 Z-é ?!", "e ?!", "Ni meza  murakoze", "  Amakuru?  ", "Ndi ā ū ē"]

tok = AutoTokenizer.from_pretrained("facebook/mms-tts-kin")
vocab = json.dumps((ROOT / "models" / "tts-kin" / "vocab.json").read_text(encoding="utf-8").strip())
lines = []
for text in CASES:
    ids = ", ".join(str(i) for i in tok(text)["input_ids"])
    lines.append("        check(%s, longArrayOf(%s))" % (json.dumps(text, ensure_ascii=True), ids))
body = "\n".join(lines)
kotlin = """package app.speakeasy

import app.speakeasy.audio.MmsTokenizer
import org.junit.Assert.assertArrayEquals
import org.junit.Test

/** Expected ids come from the official Hugging Face VitsTokenizer of facebook/mms-tts-kin (made by tools/gen_tokenizer_test.py). */
class MmsTokenizerTest {
    private val vocab = VOCAB
    private val tokenizer = MmsTokenizer(vocab)

    private fun check(text: String, expected: LongArray) = assertArrayEquals(text, expected, tokenizer.tokenize(text))

    @Test fun sameIdsAsTheOfficialTokenizer() {
BODY
    }
}
""".replace("VOCAB", vocab.replace("$", "${'$'}")).replace("BODY", body)
(ROOT / "app" / "src" / "test" / "java" / "app" / "speakeasy" / "MmsTokenizerTest.kt").write_text(kotlin, encoding="utf-8")
print("cases:", len(CASES))
