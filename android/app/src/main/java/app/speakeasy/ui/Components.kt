package app.speakeasy.ui

import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.material3.MaterialTheme

/** Large round record button. Tap to start, tap to finish. Rings follow the voice level while listening. */
@Composable
fun MicButton(listening: Boolean, busy: Boolean, level: Float, onClick: () -> Unit, modifier: Modifier = Modifier) {
    val p = LocalPalette.current
    val breathe = rememberInfiniteTransition(label = "breathe")
    val pulse by breathe.animateFloat(0f, 1f, infiniteRepeatable(tween(1600), RepeatMode.Reverse), label = "pulse")
    val fill = if (listening) p.listening else p.accent
    Box(modifier.size(220.dp), contentAlignment = Alignment.Center) {
        Canvas(Modifier.size(220.dp)) {
            if (listening) {
                val grow = 0.15f + 0.55f * level + 0.1f * pulse
                drawCircle(fill.copy(alpha = 0.12f), radius = size.minDimension / 2 * (0.62f + grow * 0.6f))
                drawCircle(fill.copy(alpha = 0.18f), radius = size.minDimension / 2 * (0.62f + grow * 0.3f))
            } else if (!busy) {
                drawCircle(fill.copy(alpha = 0.10f + 0.06f * pulse), radius = size.minDimension / 2 * (0.78f + 0.06f * pulse))
            }
        }
        Box(
            Modifier.size(136.dp).clip(CircleShape).background(if (busy) p.line else fill)
                .clickable(enabled = !busy, onClick = onClick)
                .semantics { role = Role.Button; contentDescription = if (listening) "Stop recording" else "Start recording" },
            contentAlignment = Alignment.Center,
        ) {
            Canvas(Modifier.size(56.dp)) { if (listening) drawStop(p.onAccent) else drawMic(if (busy) p.muted else p.onAccent) }
        }
    }
}

private fun DrawScope.drawStop(color: Color) {
    val s = size.minDimension * 0.62f
    drawRoundRect(color, Offset((size.width - s) / 2, (size.height - s) / 2), Size(s, s), androidx.compose.ui.geometry.CornerRadius(s * 0.2f))
}

private fun DrawScope.drawMic(color: Color) {
    val w = size.width
    val h = size.height
    val bodyW = w * 0.34f
    drawRoundRect(color, Offset((w - bodyW) / 2, h * 0.02f), Size(bodyW, h * 0.55f), androidx.compose.ui.geometry.CornerRadius(bodyW / 2))
    val stroke = Stroke(width = w * 0.075f, cap = StrokeCap.Round)
    drawArc(color, 0f, 180f, false, Offset(w * 0.2f, h * 0.2f), Size(w * 0.6f, h * 0.5f), style = stroke)
    drawLine(color, Offset(w / 2, h * 0.7f), Offset(w / 2, h * 0.93f), strokeWidth = w * 0.075f, cap = StrokeCap.Round)
    drawLine(color, Offset(w * 0.34f, h * 0.95f), Offset(w * 0.66f, h * 0.95f), strokeWidth = w * 0.075f, cap = StrokeCap.Round)
}

/** A rounded white card with a soft outline. */
@Composable
fun SoftCard(modifier: Modifier = Modifier, selected: Boolean = false, onClick: (() -> Unit)? = null, content: @Composable () -> Unit) {
    val p = LocalPalette.current
    val shape = RoundedCornerShape(22.dp)
    val base = modifier.fillMaxWidth().clip(shape).background(p.card)
        .then(if (onClick != null) Modifier.clickable(role = Role.Button, onClick = onClick) else Modifier)
    Box(base.border(BorderStroke(1.5.dp, if (selected) p.accent else p.line), shape)) { content() }
}

@Composable
fun PrimaryButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true) {
    val p = LocalPalette.current
    Button(
        onClick = onClick, enabled = enabled, modifier = modifier.height(54.dp),
        shape = RoundedCornerShape(18.dp),
        colors = ButtonDefaults.buttonColors(containerColor = p.accent, contentColor = p.onAccent),
        contentPadding = PaddingValues(horizontal = 22.dp),
    ) { Text(text, style = MaterialTheme.typography.labelLarge) }
}

@Composable
fun QuietButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier) {
    val p = LocalPalette.current
    OutlinedButton(
        onClick = onClick, modifier = modifier.height(54.dp), shape = RoundedCornerShape(18.dp),
        border = BorderStroke(1.5.dp, p.line),
        colors = ButtonDefaults.outlinedButtonColors(contentColor = p.ink),
        contentPadding = PaddingValues(horizontal = 20.dp),
    ) { Text(text, style = MaterialTheme.typography.labelLarge) }
}

/** The tab pills at the top: Phrases, Free speech, Settings. */
@Composable
fun TabPills(selected: String, onSelect: (String) -> Unit) {
    val p = LocalPalette.current
    val tabs = listOf("phrase" to "Phrases", "free" to "Free speech", "settings" to "Settings")
    Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(22.dp)).background(p.soft).padding(5.dp), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        for ((key, label) in tabs) {
            val on = key == selected
            Box(
                Modifier.weight(1f).height(48.dp).clip(RoundedCornerShape(18.dp))
                    .background(if (on) p.accent else Color.Transparent)
                    .clickable(role = Role.Tab) { onSelect(key) },
                contentAlignment = Alignment.Center,
            ) {
                Text(label, color = if (on) p.onAccent else p.ink, style = MaterialTheme.typography.labelLarge, textAlign = TextAlign.Center)
            }
        }
    }
}

/** A two or three way choice shown as pills. */
@Composable
fun Choice(options: List<Pair<String, String>>, selected: String, modifier: Modifier = Modifier.fillMaxWidth(), onSelect: (String) -> Unit) {
    val p = LocalPalette.current
    Row(modifier.clip(RoundedCornerShape(18.dp)).background(p.soft).padding(4.dp), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
        for ((key, label) in options) {
            val on = key == selected
            Box(
                Modifier.weight(1f).height(46.dp).clip(RoundedCornerShape(14.dp)).background(if (on) p.accent else Color.Transparent)
                    .clickable(role = Role.RadioButton) { onSelect(key) },
                contentAlignment = Alignment.Center,
            ) { Text(label, color = if (on) p.onAccent else p.ink, style = MaterialTheme.typography.labelLarge) }
        }
    }
}

@Composable
fun Hint(text: String, modifier: Modifier = Modifier) {
    Text(text, modifier.fillMaxWidth(), color = LocalPalette.current.muted, style = MaterialTheme.typography.bodyMedium, textAlign = TextAlign.Center)
}
