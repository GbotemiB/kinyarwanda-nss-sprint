package app.speakeasy.asr

import android.content.Context
import java.io.File

/**
 * The models ship inside the APK (assets/ky and assets/en). onnxruntime needs a real file, so each language is copied once
 * to the app's private folder the first time it is used. Nothing is downloaded: the app works with no network.
 * A marker file records a finished copy, so a copy cut short (phone switched off) is simply done again.
 */
class ModelStore(private val context: Context) {
    private fun dir(language: String) = File(context.filesDir, "models/$language")

    private fun marker(language: String) = File(dir(language), "complete")

    private fun version(): String = context.packageManager.getPackageInfo(context.packageName, 0).let {
        "${it.lastUpdateTime}"  // a new install of the app copies the models again, so a changed model is picked up
    }

    fun isReady(language: String): Boolean =
        marker(language).let { it.exists() && it.readText() == version() } && FILES.all { File(dir(language), it).length() > 0 }

    /** Copies the model files if they are not there yet. [progress] gets a number from 0 to 1. Call off the main thread. */
    fun prepare(language: String, progress: (Float) -> Unit = {}): Pair<File, File> {
        val target = dir(language).also { it.mkdirs() }
        if (!isReady(language)) {
            marker(language).delete()
            val total = context.assets.openFd("$language/${FILES[0]}").use { it.length }.toFloat()  // the .onnx file is stored uncompressed
            var done = 0L
            for (name in FILES) {
                context.assets.open("$language/$name").use { input ->
                    File(target, name).outputStream().use { output ->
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
            marker(language).writeText(version())
        }
        return File(target, FILES[0]) to File(target, FILES[1])
    }

    fun phrases(language: String): PhraseList =
        PhraseList.fromCsv(context.assets.open("${language}_everyday.csv").bufferedReader(Charsets.UTF_8).use { it.readText() })

    private companion object {
        val FILES = listOf("model.int8.onnx", "labels.json")
    }
}
