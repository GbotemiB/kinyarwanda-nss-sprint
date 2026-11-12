package app.speakeasy

import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import app.speakeasy.asr.ModelStore
import app.speakeasy.asr.OnnxCtcModel
import app.speakeasy.asr.Text
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Runs the real int8 models on a phone or emulator and checks the text against the Python reference
 * (android/tools/reference_decode.py) for the same WAV. A synthetic English sentence, not dataset audio.
 */
class ParityTest {
    private fun wav(): FloatArray {
        val bytes = InstrumentationRegistry.getInstrumentation().context.assets.open("hello_en.wav").readBytes()
        val pcm = ByteBuffer.wrap(bytes, 44, bytes.size - 44).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        return FloatArray(pcm.remaining()) { pcm.get() / 32768f }
    }

    private fun verbatim(language: String): String {
        val target = InstrumentationRegistry.getInstrumentation().targetContext
        val store = ModelStore(target)
        val (model, labels) = store.prepare(language)
        OnnxCtcModel(model, labels, threads = 4).use { m ->
            m.recognise(wav(), store.phrases(language)).let {
                Log.i("ParityTest", "$language: '${it.verbatim}' ${it.seconds}s audio, ${it.decodeMillis} ms")
                return it.verbatim
            }
        }
    }

    @Test fun englishMatchesPython() =
        assertEquals("hello how are you today i would like some water please", verbatim("en"))

    // English speech is out of domain for the Kinyarwanda model (word confidences about 0.3 to 0.5), and the int8 matrix
    // multiplication differs slightly between CPUs (the emulator gives "wajre wewake warise", Python "wajre wewake wase").
    // So this checks for a close match, not an identical string.
    @Test fun kinyarwandaIsCloseToPython() =
        assertTrue(Text.similarity("wajre wewake wase", verbatim("ky")) > 0.8)
}
