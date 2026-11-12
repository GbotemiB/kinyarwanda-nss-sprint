package app.speakeasy.asr

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import org.json.JSONArray
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer

/** What the app shows after one recording. */
data class Recognition(
    val verbatim: String,
    val fluent: String,
    val words: List<Word>,
    val phrases: List<PhraseMatch>,
    val seconds: Float,
    val decodeMillis: Long,
)

/**
 * One int8 ONNX CTC model. The graph takes raw 16 kHz mono audio and returns log probabilities, so no other
 * feature code is needed on the phone (see src/export_nemo_onnx.py).
 */
class OnnxCtcModel(modelFile: File, labelsFile: File, threads: Int) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    val labels: List<String>

    init {
        val json = JSONArray(labelsFile.readText(Charsets.UTF_8))
        labels = List(json.length()) { json.getString(it) }
        val options = OrtSession.SessionOptions().apply { setIntraOpNumThreads(threads) }
        session = env.createSession(modelFile.absolutePath, options)
    }

    fun logProbs(audio: FloatArray): LogProbs {
        OnnxTensor.createTensor(env, FloatBuffer.wrap(audio), longArrayOf(1, audio.size.toLong())).use { input ->
            OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(audio.size.toLong())), longArrayOf(1)).use { length ->
                session.run(mapOf("audio" to input, "length" to length)).use { out ->
                    val tensor = out.get("log_probs").get() as OnnxTensor
                    val shape = tensor.info.shape  // [1, frames, vocab]
                    val buffer = tensor.floatBuffer
                    val data = FloatArray(buffer.remaining()).also { buffer.get(it) }
                    return LogProbs(data, shape[1].toInt(), shape[2].toInt())
                }
            }
        }
    }

    fun recognise(audio: FloatArray, phrases: PhraseList, k: Int = 3): Recognition {
        val start = System.nanoTime()
        val words = CtcDecoder.wordsWithConfidence(logProbs(audio), labels)
        val millis = (System.nanoTime() - start) / 1_000_000
        val verbatim = words.joinToString(" ") { it.word }
        return Recognition(verbatim, Text.fluent(verbatim), words, phrases.closest(verbatim, k), audio.size / SAMPLE_RATE.toFloat(), millis)
    }

    override fun close() = session.close()

    companion object {
        const val SAMPLE_RATE = 16000
    }
}
