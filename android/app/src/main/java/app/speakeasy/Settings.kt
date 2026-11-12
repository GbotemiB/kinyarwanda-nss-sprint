package app.speakeasy

import android.content.Context

data class Settings(
    val language: String = "ky",
    val start: String = "phrase",
    val threshold: Float = 0.45f,
    val textScale: Float = 1f,
    val voice: Boolean = true,
    val hideRepeats: Boolean = true,
)

/** Settings are small per-device conveniences, kept in SharedPreferences. Nothing about what a person says is stored. */
class SettingsStore(context: Context) {
    private val prefs = context.getSharedPreferences("settings", Context.MODE_PRIVATE)

    fun load(): Settings {
        val d = Settings()
        return Settings(
            language = prefs.getString("language", d.language) ?: d.language,
            start = prefs.getString("start", d.start) ?: d.start,
            threshold = prefs.getFloat("threshold", d.threshold),
            textScale = prefs.getFloat("textScale", d.textScale),
            voice = prefs.getBoolean("voice", d.voice),
            hideRepeats = prefs.getBoolean("hideRepeats", d.hideRepeats),
        )
    }

    fun save(s: Settings) {
        prefs.edit()
            .putString("language", s.language).putString("start", s.start)
            .putFloat("threshold", s.threshold).putFloat("textScale", s.textScale)
            .putBoolean("voice", s.voice).putBoolean("hideRepeats", s.hideRepeats)
            .apply()
    }
}
