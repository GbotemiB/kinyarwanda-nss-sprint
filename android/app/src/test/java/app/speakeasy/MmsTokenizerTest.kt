package app.speakeasy

import app.speakeasy.audio.MmsTokenizer
import org.junit.Assert.assertArrayEquals
import org.junit.Test

/** Expected ids come from the official Hugging Face VitsTokenizer of facebook/mms-tts-kin (made by tools/gen_tokenizer_test.py). */
class MmsTokenizerTest {
    private val vocab = "{\"|\": 0, \"a\": 1, \"i\": 2, \"u\": 3, \"e\": 4, \"n\": 5, \"b\": 6, \"r\": 7, \"m\": 8, \"o\": 9, \"y\": 10, \"k\": 11, \"w\": 12, \"g\": 13, \"t\": 14, \"s\": 15, \"h\": 16, \"z\": 17, \"d\": 18, \"'\": 19, \"f\": 20, \"c\": 21, \"j\": 22, \"v\": 23, \"p\": 24, \"l\": 25, \"7\": 26, \"1\": 27, \"-\": 28, \"2\": 29, \"3\": 30, \"4\": 31, \"6\": 32, \"9\": 33, \"8\": 34, \"5\": 35, \"0\": 36, \"\u0113\": 37, \"\u014d\": 38, \"\u0101\": 39, \"\u012b\": 40, \"`\": 41, \"\u016b\": 42, \" \": 43, \"<unk>\": 44}"
    private val tokenizer = MmsTokenizer(vocab)

    private fun check(text: String, expected: LongArray) = assertArrayEquals(text, expected, tokenizer.tokenize(text))

    @Test fun sameIdsAsTheOfficialTokenizer() {
        check("Muraho, murakoze cyane.", longArrayOf(0, 8, 0, 3, 0, 7, 0, 1, 0, 16, 0, 9, 0, 43, 0, 8, 0, 3, 0, 7, 0, 1, 0, 11, 0, 9, 0, 17, 0, 4, 0, 43, 0, 21, 0, 10, 0, 1, 0, 5, 0, 4, 0))
        check("N'abantu 12 Z-\u00e9 ?!", longArrayOf(0, 5, 0, 19, 0, 1, 0, 6, 0, 1, 0, 5, 0, 14, 0, 3, 0, 43, 0, 27, 0, 29, 0, 43, 0, 17, 0, 28, 0))
        check("e ?!", longArrayOf(0, 4, 0))
        check("Ni meza  murakoze", longArrayOf(0, 5, 0, 2, 0, 43, 0, 8, 0, 4, 0, 17, 0, 1, 0, 43, 0, 43, 0, 8, 0, 3, 0, 7, 0, 1, 0, 11, 0, 9, 0, 17, 0, 4, 0))
        check("  Amakuru?  ", longArrayOf(0, 1, 0, 8, 0, 1, 0, 11, 0, 3, 0, 7, 0, 3, 0))
        check("Ndi \u0101 \u016b \u0113", longArrayOf(0, 5, 0, 18, 0, 2, 0, 43, 0, 39, 0, 43, 0, 42, 0, 43, 0, 37, 0))
    }
}
