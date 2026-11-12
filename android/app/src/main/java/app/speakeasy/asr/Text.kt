package app.speakeasy.asr

import java.text.Normalizer

/**
 * Text clean-up, ported from src/scoring.py (Whisper BasicTextNormalizer) and src/phrase_match.py (fluent text).
 * The Python code is the reference: keep the two in step.
 */
object Text {
    /** Short real words that are not counted as stutter repetitions ("mu muhanda" stays as it is). */
    private val STOP = setOf("mu", "i", "ku", "ni", "na", "u", "a", "ya", "ka", "ba", "ha", "kwa", "nk", "no")
    private val BRACKETS = Regex("[<\\[][^>\\]]*[>\\]]")
    private val PARENS = Regex("\\(([^)]+?)\\)")
    private val SPACES = Regex("\\s+")
    private val NOT_WORD = Regex("[^\\p{L}\\p{N}_' ]")

    private fun isMarkSymbolOrPunctuation(c: Char): Boolean = when (Character.getType(c).toByte()) {
        Character.NON_SPACING_MARK, Character.COMBINING_SPACING_MARK, Character.ENCLOSING_MARK,
        Character.MATH_SYMBOL, Character.CURRENCY_SYMBOL, Character.MODIFIER_SYMBOL, Character.OTHER_SYMBOL,
        Character.CONNECTOR_PUNCTUATION, Character.DASH_PUNCTUATION, Character.START_PUNCTUATION,
        Character.END_PUNCTUATION, Character.INITIAL_QUOTE_PUNCTUATION, Character.FINAL_QUOTE_PUNCTUATION,
        Character.OTHER_PUNCTUATION -> true
        else -> false
    }

    /** Whisper's BasicTextNormalizer: lower case, drop bracketed notes, turn marks, symbols and punctuation into spaces. */
    fun normalise(text: String): String {
        var s = text.lowercase()
        s = BRACKETS.replace(s, "")
        s = PARENS.replace(s, "")
        val sb = StringBuilder()
        for (c in Normalizer.normalize(s, Normalizer.Form.NFKC)) sb.append(if (isMarkSymbolOrPunctuation(c)) ' ' else c)
        return SPACES.replace(sb.toString().lowercase(), " ").trim()
    }

    private fun words(text: String): List<String> =
        NOT_WORD.replace(text.lowercase(), " ").split(' ').filter { it.isNotEmpty() }

    private fun isRepetition(a: String, b: String) = a == b || (a !in STOP && a.length < b.length && b.startsWith(a))

    /** Removes written stutter repetitions: "mu mu mu gihe" -> "mu gihe", "nyo nyohereza" -> "nyohereza". */
    fun fluent(text: String): String {
        val w = words(text)
        return w.filterIndexed { i, x -> !(i + 1 < w.size && isRepetition(x, w[i + 1])) }.joinToString(" ")
    }

    fun fluentNorm(text: String): String = normalise(fluent(text))

    /** Levenshtein similarity from 0 to 1 (1 minus the edit distance over the longer length), as in rapidfuzz. */
    fun similarity(a: String, b: String): Double {
        if (a.isEmpty() && b.isEmpty()) return 1.0
        var prev = IntArray(b.length + 1) { it }
        var cur = IntArray(b.length + 1)
        for (i in 1..a.length) {
            cur[0] = i
            for (j in 1..b.length) {
                val cost = if (a[i - 1] == b[j - 1]) 0 else 1
                cur[j] = minOf(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            }
            val t = prev; prev = cur; cur = t
        }
        return 1.0 - prev[b.length].toDouble() / maxOf(a.length, b.length)
    }
}
