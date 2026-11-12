package app.speakeasy.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import app.speakeasy.MainViewModel
import app.speakeasy.Mode
import app.speakeasy.asr.Word

private fun listeningHint(seconds: Int) = "Listening. Take your time." + if (seconds > 0) "  ($seconds s)" else ""

@Composable
private fun RecordArea(vm: MainViewModel, mode: Mode, idleHint: String, onTap: () -> Unit) {
    val listeningHere = vm.listening == mode
    Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally) {
        MicButton(
            listening = listeningHere,
            busy = vm.working || (vm.listening != null && !listeningHere),
            level = vm.level,
            onClick = onTap,
        )
        Text(
            when {
                listeningHere -> "Tap when you are done"
                vm.working -> "Listening back…"
                else -> "Tap to speak"
            },
            style = MaterialTheme.typography.titleLarge,
        )
        Spacer(Modifier.height(6.dp))
        Hint(
            vm.message ?: when {
                listeningHere -> listeningHint(vm.seconds)
                vm.working -> "One moment."
                else -> idleHint
            }
        )
        vm.preparing?.let {
            Spacer(Modifier.height(10.dp))
            Text("Getting ready for the first time. This only happens once.", color = LocalPalette.current.muted, style = MaterialTheme.typography.bodyMedium, textAlign = TextAlign.Center)
            Spacer(Modifier.height(8.dp))
            LinearProgressIndicator(progress = { it }, Modifier.fillMaxWidth(0.7f), color = LocalPalette.current.accent, trackColor = LocalPalette.current.line)
        }
    }
}

@Composable
fun PhraseScreen(vm: MainViewModel, onTap: () -> Unit) {
    val p = LocalPalette.current
    val result = vm.phraseResult
    val chosen = vm.chosen
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(16.dp)) {
        if (chosen != null) {
            SoftCard {
                Column(Modifier.fillMaxWidth().padding(28.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                    Text(chosen.phrase, style = MaterialTheme.typography.headlineLarge, textAlign = TextAlign.Center)
                    if (chosen.meaning.isNotEmpty()) {
                        Spacer(Modifier.height(8.dp))
                        Text(chosen.meaning, color = p.muted, style = MaterialTheme.typography.titleMedium, textAlign = TextAlign.Center)
                    }
                    Spacer(Modifier.height(22.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        if (vm.canSpeak()) PrimaryButton(if (vm.voiceBusy) "Preparing voice…" else "Speak it", { vm.speak(chosen.phrase) })
                        QuietButton("Say another", { vm.sayAnother() })
                    }
                }
            }
        } else {
            RecordArea(vm, Mode.PHRASE, if (result == null) "Say a phrase. The closest ones will appear here." else "", onTap)
            if (result != null) {
                val good = result.phrases.filter { it.similarity >= vm.settings.threshold }
                if (good.isEmpty() && !vm.working && vm.listening == null) {
                    Hint("Not sure which phrase that was. You can try again, or use Free speech.")
                } else if (good.isNotEmpty()) {
                    Text("Which one did you mean?", style = MaterialTheme.typography.titleMedium, color = p.muted)
                    for (m in good) {
                        SoftCard(onClick = { vm.choose(m.phrase) }) {
                            Row(Modifier.fillMaxWidth().padding(start = 20.dp, top = 16.dp, bottom = 16.dp, end = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                                Column(Modifier.weight(1f)) {
                                    Text(m.phrase.phrase, style = MaterialTheme.typography.titleLarge)
                                    if (m.phrase.meaning.isNotEmpty()) Text(m.phrase.meaning, color = p.muted, style = MaterialTheme.typography.bodyMedium)
                                }
                                if (vm.canSpeak()) QuietButton(if (vm.voiceBusy) "Preparing…" else "Hear it", { vm.speak(m.phrase.phrase) }, Modifier.padding(start = 8.dp))
                            }
                        }
                    }
                }
            }
        }
    }
}

/** Fluent words keep the last of each repeated run, so walk from the end and keep matching words (same as the web prototype). */
private fun alignFluent(words: List<Word>, fluent: List<String>): List<Word> {
    val out = ArrayDeque<Word>()
    var j = fluent.lastIndex
    var i = words.lastIndex
    while (i >= 0 && j >= 0) {
        if (words[i].word == fluent[j]) { out.addFirst(words[i]); j-- }
        i--
    }
    return if (out.size == fluent.size) out.toList() else fluent.map { Word(it, 1f) }
}

@Composable
fun FreeScreen(vm: MainViewModel, onTap: () -> Unit) {
    val p = LocalPalette.current
    val result = vm.freeResult
    var editing by remember { mutableStateOf(false) }
    var draft by remember { mutableStateOf("") }
    val clipboard = LocalClipboardManager.current
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(16.dp)) {
        RecordArea(vm, Mode.FREE, "Speak freely. Your words will appear below.", onTap)
        if (result != null && result.verbatim.isNotEmpty()) {
            val shown = if (vm.showEvery) result.words else alignFluent(result.words, result.fluent.split(" ").filter { it.isNotEmpty() })
            val plain = shown.joinToString(" ") { it.word }
            SoftCard {
                Column(Modifier.fillMaxWidth().padding(22.dp)) {
                    if (editing) {
                        BasicTextField(
                            value = draft, onValueChange = { draft = it }, modifier = Modifier.fillMaxWidth(),
                            textStyle = TextStyle(color = p.ink, fontSize = 26.sp, lineHeight = 36.sp),
                            cursorBrush = SolidColor(p.accent),
                            keyboardOptions = KeyboardOptions.Default,
                        )
                    } else {
                        Text(
                            buildAnnotatedString {
                                for (w in shown) {
                                    if (w.confidence < 0.5f) {
                                        withStyle(SpanStyle(color = p.unsure, textDecoration = TextDecoration.Underline)) { append(w.word) }
                                    } else append(w.word)
                                    append(" ")
                                }
                            },
                            style = TextStyle(fontSize = 26.sp, lineHeight = 36.sp, color = p.ink),
                        )
                    }
                }
            }
            Hint("Lighter words are ones the app is less sure of.")
            val text = if (editing) draft.trim() else plain
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                if (vm.canSpeak()) PrimaryButton(if (vm.voiceBusy) "Preparing voice…" else "Speak it", { vm.speak(text) }, Modifier.weight(1f))
                QuietButton(if (editing) "Done" else "Edit", {
                    if (editing) editing = false else { draft = plain; editing = true }
                }, Modifier.weight(1f))
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                QuietButton(if (vm.showEvery) "Hide repeated words" else "Show every word", { vm.showEvery = !vm.showEvery; editing = false }, Modifier.weight(1f))
                QuietButton("Copy", { clipboard.setText(AnnotatedString(text)) }, Modifier.weight(1f))
            }
        } else if (result != null && !vm.working && vm.listening == null) {
            Hint("Nothing came through. Please try again.")
        }
    }
}

@Composable
private fun SettingRow(title: String, note: String? = null, content: @Composable () -> Unit) {
    val p = LocalPalette.current
    Column(Modifier.fillMaxWidth().padding(vertical = 10.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(title, style = MaterialTheme.typography.titleMedium)
        if (note != null) Text(note, color = p.muted, style = MaterialTheme.typography.bodyMedium)
        content()
    }
}

@Composable
private fun SwitchRow(title: String, note: String?, checked: Boolean, onChange: (Boolean) -> Unit) {
    val p = LocalPalette.current
    Row(Modifier.fillMaxWidth().padding(vertical = 10.dp), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.titleMedium)
            if (note != null) Text(note, color = p.muted, style = MaterialTheme.typography.bodyMedium)
        }
        Switch(checked, onChange, colors = SwitchDefaults.colors(checkedTrackColor = p.accent, checkedThumbColor = p.onAccent))
    }
}

@Composable
fun SettingsScreen(vm: MainViewModel) {
    val p = LocalPalette.current
    val s = vm.settings
    val sliderColors = SliderDefaults.colors(thumbColor = p.accent, activeTrackColor = p.accent, inactiveTrackColor = p.line)
    SoftCard {
        Column(Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 10.dp)) {
            SettingRow("Language") {
                Choice(listOf("ky" to "Ikinyarwanda", "en" to "English"), s.language) { l -> vm.update { it.copy(language = l) } }
            }
            SettingRow("Start screen") {
                Choice(listOf("phrase" to "Phrases", "free" to "Free speech"), s.start) { v -> vm.update { it.copy(start = v) } }
            }
            SettingRow("How close a match must be", "Lower shows suggestions more often. Higher shows only close matches. Now ${Math.round(s.threshold * 100)}%.") {
                Slider(s.threshold, { v -> vm.update { it.copy(threshold = v) } }, valueRange = 0.2f..0.9f, colors = sliderColors)
            }
            SettingRow("Text size") {
                Slider(s.textScale, { v -> vm.update { it.copy(textScale = v) } }, valueRange = 0.9f..1.5f, colors = sliderColors)
            }
            SwitchRow(
                "Read text aloud", if (vm.speaker.canSpeak(s.language)) "Shows the Speak it buttons." else "This phone has no voice for this language, so the buttons stay hidden.",
                s.voice,
            ) { v -> vm.update { it.copy(voice = v) } }
            SwitchRow("Free speech: hide repeated words", "Shows the cleaned-up text first. You can always show every word.", s.hideRepeats) { v ->
                vm.update { it.copy(hideRepeats = v) }
            }
        }
    }
    Spacer(Modifier.height(16.dp))
    Text(
        "Works fully offline: the app has no internet access and nothing you say is saved or sent anywhere.\n\n" +
            "This app turns speech into text so you can communicate. It does not assess or diagnose any speech condition.\n\n" +
            "Models trained on the CDLI Non-Standard Speech Dataset (Centre for Digital Language Inclusion, UCL, 2025), funded by UK International Development " +
            "through the AT2030 Programme with support from Google.org. Everyday phrases: Wikivoyage Kinyarwanda phrasebook (CC BY-SA). " +
            "Prototype for testing; the Kinyarwanda phrases have not yet been checked by a Kinyarwanda speaker.",
        color = p.muted, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.padding(horizontal = 4.dp),
    )
}
