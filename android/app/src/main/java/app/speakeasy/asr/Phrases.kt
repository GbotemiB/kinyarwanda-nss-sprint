package app.speakeasy.asr

data class Phrase(val phrase: String, val meaning: String)
data class PhraseMatch(val phrase: Phrase, val similarity: Double)

/** The phrases of one language, normalised once like the queries (stutter repetitions removed first). */
class PhraseList(val phrases: List<Phrase>) {
    private val norm = phrases.map { Text.fluentNorm(it.phrase) }

    fun closest(text: String, k: Int = 3): List<PhraseMatch> {
        val query = Text.fluentNorm(text)
        if (query.isEmpty() || phrases.isEmpty()) return emptyList()
        return phrases.indices
            .map { PhraseMatch(phrases[it], Text.similarity(query, norm[it])) }
            .sortedByDescending { it.similarity }
            .take(k)
    }

    companion object {
        /** Reads a csv with a header row that has phrase and meaning columns. Quoted fields may hold commas. */
        fun fromCsv(csv: String): PhraseList {
            val rows = parseCsv(csv.removePrefix("﻿"))
            if (rows.isEmpty()) return PhraseList(emptyList())
            val header = rows[0].map { it.trim().lowercase() }
            val p = header.indexOf("phrase").takeIf { it >= 0 } ?: 0
            val m = header.indexOf("meaning").takeIf { it >= 0 } ?: 1
            return PhraseList(rows.drop(1).mapNotNull { r ->
                val phrase = r.getOrNull(p)?.trim().orEmpty()
                if (phrase.isEmpty()) null else Phrase(phrase, r.getOrNull(m)?.trim().orEmpty())
            })
        }

        internal fun parseCsv(text: String): List<List<String>> {
            val rows = arrayListOf<List<String>>()
            var row = arrayListOf<String>()
            val field = StringBuilder()
            var quoted = false
            var i = 0
            fun endField() { row.add(field.toString()); field.clear() }
            fun endRow() { endField(); if (row.any { it.isNotEmpty() }) rows.add(row); row = arrayListOf() }
            while (i < text.length) {
                val c = text[i]
                when {
                    quoted && c == '"' && text.getOrNull(i + 1) == '"' -> { field.append('"'); i++ }
                    c == '"' -> quoted = !quoted
                    !quoted && c == ',' -> endField()
                    !quoted && c == '\n' -> endRow()
                    !quoted && c == '\r' -> {}
                    else -> field.append(c)
                }
                i++
            }
            if (field.isNotEmpty() || row.isNotEmpty()) endRow()
            return rows
        }
    }
}
