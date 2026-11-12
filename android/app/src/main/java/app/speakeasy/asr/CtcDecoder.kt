package app.speakeasy.asr

import kotlin.math.exp

/** Log probabilities from the model: [frames] rows of [vocab] values, row after row. */
class LogProbs(val data: FloatArray, val frames: Int, val vocab: Int)

data class Word(val word: String, val confidence: Float)

/**
 * Greedy CTC decoding (connectionist temporal classification), ported from app/engine.py words_with_confidence.
 * Each word also gets its lowest token probability (0 to 1): a low value marks a word the model was unsure of.
 */
object CtcDecoder {
    private const val WORD_MARK = "▁"
    private val UNKNOWN = setOf("<unk>", "[UNK]", "<UNK>")

    fun wordsWithConfidence(lp: LogProbs, labels: List<String>): List<Word> {
        val blank = labels.indexOf("")
        require(blank >= 0 && labels.size == lp.vocab) { "labels do not match the model output" }
        val best = IntArray(lp.frames) { f ->
            var arg = 0
            val base = f * lp.vocab
            for (v in 1 until lp.vocab) if (lp.data[base + v] > lp.data[base + arg]) arg = v
            arg
        }
        val texts = arrayListOf(StringBuilder())
        val lowest = arrayListOf(1f)
        for (i in 0 until lp.frames) {
            val t = best[i]
            if (t == blank || (i > 0 && t == best[i - 1]) || labels[t] in UNKNOWN) continue
            val prob = exp(lp.data[i * lp.vocab + t])
            labels[t].replace(WORD_MARK, " ").split(" ").forEachIndexed { j, part ->
                if (j > 0) { texts.add(StringBuilder()); lowest.add(1f) }
                if (part.isNotEmpty()) {
                    texts.last().append(part)
                    lowest[lowest.lastIndex] = minOf(lowest.last(), prob)
                }
            }
        }
        return texts.indices.filter { texts[it].isNotEmpty() }
            .map { Word(texts[it].toString(), Math.round(lowest[it] * 1000f) / 1000f) }
    }
}
