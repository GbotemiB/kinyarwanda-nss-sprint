package app.speakeasy.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/** Calm colours and no red, following the design rules of CLAUDE.md section 8 (discreet, no "error" look). */
@Immutable
class Palette(
    val paper: Color, val card: Color, val ink: Color, val muted: Color, val line: Color,
    val accent: Color, val onAccent: Color, val soft: Color, val unsure: Color, val listening: Color,
)

private val LightPalette = Palette(
    paper = Color(0xFFF7F5F0), card = Color(0xFFFFFFFF), ink = Color(0xFF1F2A2E), muted = Color(0xFF5D6B70),
    line = Color(0xFFDCD8CF), accent = Color(0xFF2F6F62), onAccent = Color(0xFFFFFFFF), soft = Color(0xFFE6EFE9),
    unsure = Color(0xFF9AA5A8), listening = Color(0xFFB5651D),
)
private val DarkPalette = Palette(
    paper = Color(0xFF161B1D), card = Color(0xFF20272A), ink = Color(0xFFEEF2F1), muted = Color(0xFFA5B1B4),
    line = Color(0xFF34403F), accent = Color(0xFF5FB3A0), onAccent = Color(0xFF0F1A17), soft = Color(0xFF24342F),
    unsure = Color(0xFF6C7A7D), listening = Color(0xFFE0A060),
)

val LocalPalette = staticCompositionLocalOf { LightPalette }

private val Sans = FontFamily.SansSerif
private val AppTypography = Typography(
    headlineLarge = TextStyle(fontFamily = Sans, fontWeight = FontWeight.Bold, fontSize = 34.sp, lineHeight = 42.sp),
    headlineMedium = TextStyle(fontFamily = Sans, fontWeight = FontWeight.SemiBold, fontSize = 26.sp, lineHeight = 34.sp),
    titleLarge = TextStyle(fontFamily = Sans, fontWeight = FontWeight.SemiBold, fontSize = 22.sp, lineHeight = 30.sp),
    titleMedium = TextStyle(fontFamily = Sans, fontWeight = FontWeight.Medium, fontSize = 18.sp, lineHeight = 26.sp),
    bodyLarge = TextStyle(fontFamily = Sans, fontSize = 18.sp, lineHeight = 27.sp),
    bodyMedium = TextStyle(fontFamily = Sans, fontSize = 16.sp, lineHeight = 24.sp),
    labelLarge = TextStyle(fontFamily = Sans, fontWeight = FontWeight.Medium, fontSize = 16.sp),
)

@Composable
fun SpeakEasyTheme(textScale: Float, content: @Composable () -> Unit) {
    val p = if (isSystemInDarkTheme()) DarkPalette else LightPalette
    val scheme = if (isSystemInDarkTheme()) {
        darkColorScheme(primary = p.accent, onPrimary = p.onAccent, background = p.paper, onBackground = p.ink,
            surface = p.card, onSurface = p.ink, surfaceVariant = p.soft, onSurfaceVariant = p.muted, outline = p.line)
    } else {
        lightColorScheme(primary = p.accent, onPrimary = p.onAccent, background = p.paper, onBackground = p.ink,
            surface = p.card, onSurface = p.ink, surfaceVariant = p.soft, onSurfaceVariant = p.muted, outline = p.line)
    }
    val density = LocalDensity.current
    CompositionLocalProvider(
        LocalPalette provides p,
        LocalContentColor provides p.ink,  // text without its own colour (outside a Surface) would otherwise stay black in dark mode
        LocalDensity provides Density(density.density, density.fontScale * textScale),
    ) {
        MaterialTheme(
            colorScheme = scheme,
            typography = AppTypography,
            shapes = Shapes(small = RoundedCornerShape(12.dp), medium = RoundedCornerShape(18.dp), large = RoundedCornerShape(26.dp)),
            content = content,
        )
    }
}
