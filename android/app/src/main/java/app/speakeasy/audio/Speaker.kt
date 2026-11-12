package app.speakeasy.audio

import android.content.Context
import android.speech.tts.TextToSpeech
import java.util.Locale

/**
 * Read aloud with the phone's own text-to-speech engine, only when the person taps. Android has no Kinyarwanda voice on
 * most phones, so [canSpeak] is checked per language and the buttons are hidden when there is no voice.
 */
class Speaker(context: Context) {
    private var ready = false
    private var tts: TextToSpeech? = null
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

    fun canSpeak(language: String): Boolean = usable(language) != null

    fun speak(text: String, language: String) {
        val locale = usable(language) ?: return
        tts?.language = locale
        tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "speak")
    }

    fun shutdown() { tts?.shutdown(); tts = null }
}
