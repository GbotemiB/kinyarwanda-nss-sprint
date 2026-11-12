package app.speakeasy

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import app.speakeasy.ui.Choice
import app.speakeasy.ui.FreeScreen
import app.speakeasy.ui.LocalPalette
import app.speakeasy.ui.PhraseScreen
import app.speakeasy.ui.SettingsScreen
import app.speakeasy.ui.SpeakEasyTheme
import app.speakeasy.ui.TabPills

class MainActivity : ComponentActivity() {
    private val vm: MainViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        vm.warmUp()
        setContent {
            SpeakEasyTheme(vm.settings.textScale) { AppRoot(vm) }
        }
    }
}

@Composable
private fun AppRoot(vm: MainViewModel) {
    val p = LocalPalette.current
    val context = androidx.compose.ui.platform.LocalContext.current
    var pending by remember { mutableStateOf<Mode?>(null) }
    val ask = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        val mode = pending
        pending = null
        if (granted && mode != null) vm.toggleRecording(mode) else vm.needsPermission()
    }
    fun tap(mode: Mode) {
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) vm.toggleRecording(mode)
        else { pending = mode; ask.launch(Manifest.permission.RECORD_AUDIO) }
    }

    Column(Modifier.fillMaxSize().background(p.paper).safeDrawingPadding()) {
        Column(Modifier.padding(horizontal = 20.dp).padding(top = 10.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Text("Speak Easy", style = MaterialTheme.typography.headlineMedium, color = p.ink, modifier = Modifier.weight(1f))
                Choice(
                    listOf("ky" to "RW", "en" to "EN"), vm.settings.language, Modifier.width(120.dp),
                ) { l -> vm.update { it.copy(language = l) } }
            }
            TabPills(vm.tab) { vm.show(it) }
        }
        Column(
            Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 20.dp, vertical = 18.dp),
        ) {
            when (vm.tab) {
                "phrase" -> PhraseScreen(vm) { tap(Mode.PHRASE) }
                "free" -> FreeScreen(vm) { tap(Mode.FREE) }
                else -> SettingsScreen(vm)
            }
            Spacer(Modifier.height(24.dp))
        }
    }
}
