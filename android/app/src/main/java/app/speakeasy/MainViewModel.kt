package app.speakeasy

import android.app.Application
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import app.speakeasy.asr.ModelStore
import app.speakeasy.asr.OnnxCtcModel
import app.speakeasy.asr.Phrase
import app.speakeasy.asr.PhraseList
import app.speakeasy.asr.Recognition
import app.speakeasy.audio.Recorder
import app.speakeasy.audio.Speaker
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

enum class Mode { PHRASE, FREE }

class MainViewModel(app: Application) : AndroidViewModel(app) {
    private val store = ModelStore(app)
    private val settingsStore = SettingsStore(app)
    val speaker = Speaker(app)

    var settings by mutableStateOf(settingsStore.load()); private set
    var tab by mutableStateOf(settings.start); private set

    /** Which mode is recording right now, or null. */
    var listening by mutableStateOf<Mode?>(null); private set
    var seconds by mutableIntStateOf(0); private set
    var level by mutableFloatStateOf(0f); private set
    var working by mutableStateOf(false); private set
    var preparing by mutableStateOf<Float?>(null); private set  // first-time model copy, 0 to 1
    var message by mutableStateOf<String?>(null); private set

    var phraseResult by mutableStateOf<Recognition?>(null); private set
    var chosen by mutableStateOf<Phrase?>(null); private set
    var freeResult by mutableStateOf<Recognition?>(null); private set
    var showEvery by mutableStateOf(false)
    var voiceTick by mutableIntStateOf(0); private set  // changes when the text-to-speech engine becomes ready

    private var recorder: Recorder? = null
    private var recording: Job? = null
    private val lock = Mutex()
    private var model: Pair<String, OnnxCtcModel>? = null
    private val phraseLists = HashMap<String, PhraseList>()

    init { speaker.onReady = { voiceTick++ } }

    fun update(change: (Settings) -> Settings) {
        val old = settings
        settings = change(old).also { settingsStore.save(it) }
        if (old.language != settings.language) { clearResults(); warmUp() }
    }

    fun show(name: String) { tab = name }

    private fun clearResults() { phraseResult = null; chosen = null; freeResult = null; message = null }

    fun clearMessage() { message = null }
    fun needsPermission() { message = "Please allow the microphone so the app can hear you. Audio stays on this phone." }

    /** Loads the current language's model in the background so the first recording does not wait. */
    fun warmUp() {
        viewModelScope.launch(Dispatchers.Default) { runCatching { loadModel(settings.language) } }
    }

    private suspend fun loadModel(language: String): OnnxCtcModel = lock.withLock {
        model?.takeIf { it.first == language }?.let { return it.second }
        model?.second?.close(); model = null
        if (!store.isReady(language)) {
            preparing = 0f
            try { store.prepare(language) { preparing = it } } finally { preparing = null }
        }
        val (modelFile, labelsFile) = store.prepare(language)
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
        val loaded = OnnxCtcModel(modelFile, labelsFile, threads)
        model = language to loaded
        phraseLists.getOrPut(language) { store.phrases(language) }
        loaded
    }

    fun toggleRecording(mode: Mode) {
        if (working) return
        val active = listening
        if (active != null) { if (active == mode) recorder?.stop(); return }
        message = null
        val rec = Recorder().also { recorder = it }
        listening = mode; seconds = 0; level = 0f
        val language = settings.language
        recording = viewModelScope.launch(Dispatchers.Default) {
            val audio = try {
                rec.record({ level = it }, { seconds = it })
            } catch (e: Exception) {
                listening = null
                message = "The microphone is not available right now. Please try again."
                return@launch
            }
            listening = null; level = 0f; working = true
            try {
                if (audio.size < 16000 * 0.2) { message = "That was very short. Please try again."; return@launch }
                val engine = loadModel(language)
                val list = phraseLists.getOrPut(language) { store.phrases(language) }
                val result = withContext(Dispatchers.Default) { engine.recognise(audio, list, if (mode == Mode.PHRASE) 3 else 1) }
                // Timing only, never the words: lets a tester read the real speed with adb logcat -s SpeakEasy
                android.util.Log.i("SpeakEasy", "$language ${mode.name}: ${"%.1f".format(result.seconds)} s of audio, ${result.decodeMillis} ms to recognise, ${result.words.size} words")
                when (mode) {
                    Mode.PHRASE -> { phraseResult = result; chosen = null }
                    Mode.FREE -> { freeResult = result; showEvery = !settings.hideRepeats }
                }
            } catch (e: Throwable) {
                message = "Something did not work. Please try again."
            } finally {
                working = false
            }
        }
    }

    fun choose(phrase: Phrase?) { chosen = phrase }
    fun sayAnother() { chosen = null; phraseResult = null }

    fun canSpeak(): Boolean { voiceTick; return settings.voice && speaker.canSpeak(settings.language) }
    var voiceBusy by mutableStateOf(false); private set

    fun speak(text: String) {
        if (text.isBlank() || voiceBusy) return
        speaker.speak(text, settings.language) { voiceBusy = it }
    }

    override fun onCleared() {
        recorder?.stop()
        speaker.shutdown()
        model?.second?.close()
    }
}
