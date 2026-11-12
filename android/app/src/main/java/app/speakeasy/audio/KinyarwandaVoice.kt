package app.speakeasy.audio

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.LongBuffer

/**
 * Kinyarwanda read-aloud on the phone: Meta's MMS text-to-speech voice (facebook/mms-tts-kin, VITS) as one ONNX file,
 * made by tools/export_mms_tts.py. Licence CC BY-NC 4.0: non-commercial, for test use only. It must be replaced before any product.
 */
class KinyarwandaVoice(modelFile: File, vocabFile: File, threads: Int = 4) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession =
        env.createSession(modelFile.absolutePath, OrtSession.SessionOptions().apply { setIntraOpNumThreads(threads) })
    private val tokenizer = MmsTokenizer(vocabFile.readText(Charsets.UTF_8))

    fun tokenize(text: String): LongArray = tokenizer.tokenize(text)

    /** 16 kHz mono samples between -1 and 1. Empty when the text holds no known characters. */
    fun synthesize(text: String): FloatArray {
        val ids = tokenize(text)
        if (ids.size <= 1) return FloatArray(0)
        OnnxTensor.createTensor(env, LongBuffer.wrap(ids), longArrayOf(1, ids.size.toLong())).use { input ->
            session.run(mapOf("input_ids" to input)).use { out ->
                val buffer = (out.get(0) as OnnxTensor).floatBuffer
                return FloatArray(buffer.remaining()).also { buffer.get(it) }
            }
        }
    }

    override fun close() = session.close()

    companion object {
        const val SAMPLE_RATE = 16000
    }
}
