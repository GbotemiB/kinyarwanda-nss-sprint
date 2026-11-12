package app.speakeasy

import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import app.speakeasy.asr.ModelStore
import app.speakeasy.audio.KinyarwandaVoice
import org.junit.Assert.assertTrue
import org.junit.Test

/** The Kinyarwanda voice runs on the device and makes a sound of a sensible length and loudness. */
class VoiceTest {
    @Test fun makesSpeechOfTheRightLength() {
        val store = ModelStore(InstrumentationRegistry.getInstrumentation().targetContext)
        assertTrue("this build has no voice", store.hasKinyarwandaVoice())
        val (model, vocab) = store.prepareVoice()
        KinyarwandaVoice(model, vocab, threads = 4).use { voice ->
            val start = System.nanoTime()
            val samples = voice.synthesize("Ni meza, murakoze.")
            val millis = (System.nanoTime() - start) / 1_000_000
            val seconds = samples.size / KinyarwandaVoice.SAMPLE_RATE.toFloat()
            Log.i("VoiceTest", "'Ni meza, murakoze.' -> $seconds s of sound in $millis ms")
            assertTrue("length $seconds s", seconds in 1.0f..3.5f)  // about 1.8 s on the laptop
            assertTrue("too quiet", samples.maxOf { kotlin.math.abs(it) } > 0.05f)
        }
    }
}
