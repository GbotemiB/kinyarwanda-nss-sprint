package app.speakeasy.asr

import android.content.Context
import java.io.File

/**
 * The models ship inside the APK (assets/ky, assets/en, assets/tts-kin). onnxruntime needs a real file, so each set is copied once
 * to the app's private folder the first time it is used. Nothing is downloaded: the app works with no network.
 * A marker file records a finished copy, so a copy cut short (phone switched off) is simply done again.
 */
class ModelStore(private val context: Context) {
    private fun dir(name: String) = File(context.filesDir, "models/$name")

    private fun marker(name: String) = File(dir(name), "complete")

    private fun version(): String = context.packageManager.getPackageInfo(context.packageName, 0).let {
        "${it.lastUpdateTime}"  // a new install of the app copies the models again, so a changed model is picked up
    }

    private fun isReady(name: String, files: List<String>): Boolean =
        marker(name).let { it.exists() && it.readText() == version() } && files.all { File(dir(name), it).length() > 0 }

    private fun ensure(name: String, files: List<String>, progress: (Float) -> Unit): File {
        val target = dir(name).also { it.mkdirs() }
        if (!isReady(name, files)) {
            marker(name).delete()
            val total = context.assets.openFd("$name/${files[0]}").use { it.length }.toFloat()  // the first file is the uncompressed .onnx
            var done = 0L
            for (file in files) {
                context.assets.open("$name/$file").use { input ->
                    File(target, file).outputStream().use { output ->
                        val buffer = ByteArray(1 shl 20)
                        while (true) {
                            val n = input.read(buffer)
                            if (n < 0) break
                            output.write(buffer, 0, n)
                            done += n
                            progress((done / total).coerceAtMost(1f))
                        }
                    }
                }
            }
            marker(name).writeText(version())
        }
        return target
    }

    fun isReady(language: String): Boolean = isReady(language, ASR_FILES)

    /** The speech recognition model and its labels for a language. [progress] gets 0 to 1. Call off the main thread. */
    fun prepare(language: String, progress: (Float) -> Unit = {}): Pair<File, File> {
        val target = ensure(language, ASR_FILES, progress)
        return File(target, ASR_FILES[0]) to File(target, ASR_FILES[1])
    }

    /** True when this build of the app contains the Kinyarwanda read-aloud voice. */
    fun hasKinyarwandaVoice(): Boolean = runCatching { context.assets.list(VOICE)?.contains(VOICE_FILES[0]) == true }.getOrDefault(false)

    /** The voice model and its character list. Call off the main thread. */
    fun prepareVoice(progress: (Float) -> Unit = {}): Pair<File, File> {
        val target = ensure(VOICE, VOICE_FILES, progress)
        return File(target, VOICE_FILES[0]) to File(target, VOICE_FILES[1])
    }

    fun phrases(language: String): PhraseList =
        PhraseList.fromCsv(context.assets.open("${language}_everyday.csv").bufferedReader(Charsets.UTF_8).use { it.readText() })

    private companion object {
        val ASR_FILES = listOf("model.int8.onnx", "labels.json")
        const val VOICE = "tts-kin"
        val VOICE_FILES = listOf("model.onnx", "vocab.json")
    }
}
