package app.speakeasy.audio

import org.json.JSONObject

/**
 * The Hugging Face VitsTokenizer of facebook/mms-tts-kin, in plain Kotlin: lower case, keep only characters of the
 * voice's character list, trim the ends, and put the blank (pad) id between all characters and at both ends.
 */
class MmsTokenizer(vocabJson: String) {
    private val vocab: Map<Char, Long>
    private val blank: Long

    init {
        val json = JSONObject(vocabJson)
        vocab = buildMap { for (key in json.keys()) if (key.length == 1) put(key[0], json.getLong(key)) }
        blank = json.getLong("|")
    }

    fun tokenize(text: String): LongArray {
        val ids = text.lowercase().filter { it in vocab }.trim().map { vocab.getValue(it) }
        val out = LongArray(ids.size * 2 + 1) { blank }
        ids.forEachIndexed { i, id -> out[2 * i + 1] = id }
        return out
    }
}
