package app.speakeasy.audio

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.speech.tts.TextToSpeech
import app.speakeasy.asr.ModelStore
import java.util.Locale
import java.util.concurrent.Executors

/**
 * Read aloud, only when the person taps. English uses the phone's own voice. Kinyarwanda uses the voice that ships inside the
 * app ([KinyarwandaVoice]) because Android has no Kinyarwanda voice on most phones; if that voice is not in this build, the
 * phone's engine is tried, and the buttons are hidden when there is no voice at all.
 */
class Speaker(private val context: Context) {
    private var ready = false
    private var tts: TextToSpeech? = null
    private val store = ModelStore(context)
    private val worker = Executors.newSingleThreadExecutor()
    private var voice: KinyarwandaVoice? = null
    private var track: AudioTrack? = null
    private val ownVoice = store.hasKinyarwandaVoice()
    var onReady: () -> Unit = {}

    init {
        tts = TextToSpeech(context.applicationContext) { status ->
            ready = status == TextToSpeech.SUCCESS
            onReady()
        }
    }

    private fun locales(language: String): List<Locale> = when (language) {
        "ky" -> listOf(Locale("rw", "RW"), Locale("rw"), Locale("kin"))
        else -> listOf(Locale.UK, Locale.US, Locale.ENGLISH)
    }

    private fun usable(language: String): Locale? {
        val engine = tts?.takeIf { ready } ?: return null
        return locales(language).firstOrNull {
            val r = engine.isLanguageAvailable(it)
            r == TextToSpeech.LANG_AVAILABLE || r == TextToSpeech.LANG_COUNTRY_AVAILABLE || r == TextToSpeech.LANG_COUNTRY_VAR_AVAILABLE
        }
    }

    fun canSpeak(language: String): Boolean = (language == "ky" && ownVoice) || usable(language) != null

    /** [onBusy] is called with true while the voice is being prepared or the first sound is made, and false when sound starts or it fails. */
    fun speak(text: String, language: String, onBusy: (Boolean) -> Unit = {}) {
        if (language == "ky" && ownVoice) {
            onBusy(true)
            worker.execute {
                try {
                    val samples = loadVoice().synthesize(text)
                    if (samples.isNotEmpty()) play(samples)
                } catch (e: Throwable) {
                    // no sound this time; the text stays on the screen
                } finally {
                    onBusy(false)
                }
            }
            return
        }
        val locale = usable(language) ?: return
        tts?.language = locale
        tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "speak")
    }

    private fun loadVoice(): KinyarwandaVoice = voice ?: run {
        val (model, vocab) = store.prepareVoice()
        KinyarwandaVoice(model, vocab, Runtime.getRuntime().availableProcessors().coerceIn(2, 4)).also { voice = it }
    }

    private fun play(samples: FloatArray) {
        track?.release()
        val t = AudioTrack.Builder()
            .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
            .setAudioFormat(AudioFormat.Builder().setEncoding(AudioFormat.ENCODING_PCM_FLOAT).setSampleRate(KinyarwandaVoice.SAMPLE_RATE).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
            .setBufferSizeInBytes(samples.size * 4)
            .setTransferMode(AudioTrack.MODE_STATIC)
            .build()
        t.write(samples, 0, samples.size, AudioTrack.WRITE_BLOCKING)
        t.play()
        track = t
    }

    fun shutdown() {
        tts?.shutdown(); tts = null
        track?.release(); track = null
        worker.execute { voice?.close(); voice = null }
        worker.shutdown()
    }
}
