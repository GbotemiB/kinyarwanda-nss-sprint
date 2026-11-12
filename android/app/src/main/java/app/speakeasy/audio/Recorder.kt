package app.speakeasy.audio

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import kotlin.math.sqrt

/**
 * Records 16 kHz mono audio, which is what the model expects, so no resampling is needed.
 * Tap to start, tap to finish: it never stops on silence. [maxSeconds] is only a safety limit.
 */
class Recorder(private val maxSeconds: Int = 120) {
    @Volatile private var stopRequested = false

    fun stop() { stopRequested = true }

    /** Blocks until [stop] is called or the limit is reached. Call off the main thread. [onLevel] gets 0 to 1 about 10 times a second. */
    @SuppressLint("MissingPermission")
    fun record(onLevel: (Float) -> Unit, onSecond: (Int) -> Unit): FloatArray {
        val rate = 16000
        val minBuffer = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val recorder = AudioRecord(
            MediaRecorder.AudioSource.MIC, rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT,
            maxOf(minBuffer, rate),
        )
        check(recorder.state == AudioRecord.STATE_INITIALIZED) { "microphone not available" }
        var samples = ShortArray(rate * 20)
        var count = 0
        val chunk = ShortArray(rate / 10)
        var lastSecond = -1
        try {
            recorder.startRecording()
            while (!stopRequested && count < rate * maxSeconds) {
                val n = recorder.read(chunk, 0, chunk.size)
                if (n <= 0) continue
                if (count + n > samples.size) samples = samples.copyOf(samples.size * 2)
                chunk.copyInto(samples, count, 0, n)
                count += n
                var sum = 0.0
                for (i in 0 until n) sum += chunk[i].toDouble() * chunk[i]
                onLevel((sqrt(sum / n) / 32768.0 * 6.0).coerceIn(0.0, 1.0).toFloat())
                if (count / rate != lastSecond) { lastSecond = count / rate; onSecond(lastSecond) }
            }
        } finally {
            runCatching { recorder.stop() }
            recorder.release()
        }
        return FloatArray(count) { samples[it] / 32768f }
    }
}
