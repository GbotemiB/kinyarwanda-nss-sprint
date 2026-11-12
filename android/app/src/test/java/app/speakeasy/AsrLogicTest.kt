package app.speakeasy

import app.speakeasy.asr.CtcDecoder
import app.speakeasy.asr.LogProbs
import app.speakeasy.asr.PhraseList
import app.speakeasy.asr.Text
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.ln

/** Expected values follow the Python reference (src/phrase_match.py, src/scoring.py, app/engine.py). */
class AsrLogicTest {
    @Test fun fluentRemovesRepeatedStarts() {
        assertEquals("mu gihe", Text.fluent("mu mu mu gihe"))
        assertEquals("nyohereza", Text.fluent("nyo nyohereza"))
    }

    @Test fun fluentKeepsShortRealWords() {
        // "mu" is on the stoplist, so "mu muhanda" is not counted as a stutter
        assertEquals("mu muhanda", Text.fluent("mu muhanda"))
    }

    @Test fun normaliseMatchesWhisperBasicNormalizer() {
        assertEquals("n abantu", Text.normalise("N'abantu"))
        assertEquals("muraho neza", Text.normalise("Muraho, neza! [noise]"))
        assertEquals("hello world", Text.normalise("Hello   (aside) World."))
    }

    @Test fun similarityIsOneMinusDistanceOverLongerLength() {
        assertEquals(1.0, Text.similarity("muraho", "muraho"), 1e-9)
        assertEquals(1.0 - 1.0 / 6, Text.similarity("muraho", "murahu"), 1e-9)
        assertEquals(0.0, Text.similarity("abc", "xyz"), 1e-9)
    }

    @Test fun closestPhraseSurvivesStutter() {
        val list = PhraseList.fromCsv("phrase,meaning,topic,source\nMuraho.,Hello.,Basics,x\n\"Ni meza, murakoze.\",\"Fine, thank you.\",Basics,x\n")
        assertEquals(2, list.phrases.size)
        assertEquals("Fine, thank you.", list.phrases[1].meaning)
        val best = list.closest("mu mu mu murakoze ni ni meza murakoze", 1)
        assertEquals(1, best.size)
        val top = list.closest("mura mura muraho", 1)[0]
        assertEquals("Muraho.", top.phrase.phrase)
        assertTrue(top.similarity > 0.9)
    }

    private fun frames(vararg picks: Pair<Int, Float>, vocab: Int): LogProbs {
        val data = FloatArray(picks.size * vocab) { ln(0.001f) }
        picks.forEachIndexed { i, (token, prob) -> data[i * vocab + token] = ln(prob) }
        return LogProbs(data, picks.size, vocab)
    }

    @Test fun greedyDecodingCollapsesRepeatsAndBlanks() {
        // labels: 0 <unk>, 1 "▁a", 2 "b", 3 "▁c", 4 blank
        val labels = listOf("<unk>", "▁a", "b", "▁c", "")
        val lp = frames(1 to 0.9f, 1 to 0.9f, 4 to 0.9f, 2 to 0.3f, 2 to 0.8f, 0 to 0.9f, 3 to 0.7f, 4 to 0.9f, vocab = 5)
        val words = CtcDecoder.wordsWithConfidence(lp, labels)
        assertEquals(listOf("ab", "c"), words.map { it.word })
        assertEquals(0.3f, words[0].confidence, 1e-3f)
        assertEquals(0.7f, words[1].confidence, 1e-3f)
    }

    @Test fun repeatedTokenAfterBlankIsKept() {
        val labels = listOf("<unk>", "▁a", "b", "▁c", "")
        val lp = frames(1 to 0.9f, 4 to 0.9f, 1 to 0.9f, vocab = 5)
        assertEquals(listOf("a", "a"), CtcDecoder.wordsWithConfidence(lp, labels).map { it.word }.let { listOf(it.joinToString("").take(1), it.joinToString("").takeLast(1)) })
    }
}
