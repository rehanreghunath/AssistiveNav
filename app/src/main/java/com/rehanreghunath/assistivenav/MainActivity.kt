package com.rehanreghunath.assistivenav

import android.Manifest
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.media.AudioManager
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import android.speech.tts.TextToSpeech
import android.view.View
import android.view.WindowManager
import android.widget.Toast
import androidx.annotation.StringRes
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.google.ar.core.ArCoreApk
import com.rehanreghunath.assistivenav.databinding.ActivityMainBinding
import java.util.Locale

class MainActivity : AppCompatActivity(), ArDepthSource.Listener {

    private lateinit var binding: ActivityMainBinding
    private lateinit var source: ArDepthSource
    private lateinit var vibrator: Vibrator
    private var tts: TextToSpeech? = null

    @Volatile private var ttsReady      = false
    @Volatile private var isRunning     = false
    @Volatile private var lastStatus    = STATUS_NONE
    @Volatile private var hasTracked    = false
    @Volatile private var lastSpeakMs   = 0L
    @Volatile private var lastVibrateMs = 0L
    private var installRequested = false
    private var hudFrameCount    = 0

    companion object {
        private const val REQUEST_CAMERA     = 100
        private const val HUD_UPDATE_EVERY   = 10
        private const val STATUS_NONE        = -1
        private const val SPEAK_MIN_GAP_MS   = 2000L
        private const val HAPTIC_RANGE_M     = 1.0f
        private const val HAPTIC_INTERVAL_MS = 400L
        private const val HAPTIC_DURATION_MS = 60L
    }

    //  Lifecycle

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        @Suppress("DEPRECATION")
        vibrator = getSystemService(VIBRATOR_SERVICE) as Vibrator

        tts = TextToSpeech(this) { status ->
            ttsReady = status == TextToSpeech.SUCCESS
            if (ttsReady) tts?.language = Locale.getDefault()
        }

        source = ArDepthSource(this, this)
        source.debugEnabled = (applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0

        binding.glSurface.apply {
            setEGLContextClientVersion(2)
            preserveEGLContextOnPause = true
            setRenderer(source)
            renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
            onPause()
        }

        binding.start.setOnClickListener { onToggle() }
    }

    override fun onPause() {
        super.onPause()
        stopNavigation()
    }

    override fun onDestroy() {
        super.onDestroy()
        source.release()
        tts?.shutdown()
    }

    //  Pipeline control

    private fun onToggle() {
        if (isRunning) stopNavigation()
        else if (hasCameraPermission()) startNavigation()
        else requestCameraPermission()
    }

    private fun ensureArCore(): Boolean = try {
        when (ArCoreApk.getInstance().requestInstall(this, !installRequested)) {
            ArCoreApk.InstallStatus.INSTALLED -> true
            ArCoreApk.InstallStatus.INSTALL_REQUESTED -> {
                installRequested = true
                false
            }
        }
    } catch (e: Exception) {
        fail(e.message)
        false
    }

    private fun startNavigation() {
        if (!ensureArCore()) return
        try {
            source.start()
        } catch (e: Exception) {
            fail(e.message)
            return
        }

        lastStatus = STATUS_NONE
        hasTracked = false
        isRunning = true
        binding.start.setText(R.string.stop)
        binding.debugText.text = "Starting..."

        val audioManager = getSystemService(AUDIO_SERVICE) as AudioManager
        @Suppress("DEPRECATION")
        audioManager.requestAudioFocus(null, AudioManager.STREAM_MUSIC, AudioManager.AUDIOFOCUS_GAIN)

        binding.glSurface.onResume()
        speak(R.string.speak_started)
    }

    private fun stopNavigation() {
        if (!isRunning) return
        isRunning = false

        binding.glSurface.queueEvent { source.shutdownNative() }
        binding.glSurface.onPause()
        source.stop()

        binding.start.setText(R.string.start)
        binding.debugText.setText(R.string.waiting)
        binding.flowView.visibility = View.INVISIBLE
        speak(R.string.speak_stopped)
    }

    private fun fail(detail: String?) {
        Toast.makeText(this, getString(R.string.arcore_failed) + (detail?.let { ": $it" } ?: ""),
            Toast.LENGTH_LONG).show()
        speak(R.string.arcore_failed)
    }

    private fun speak(@StringRes resId: Int) {
        if (!ttsReady) return
        lastSpeakMs = SystemClock.elapsedRealtime()
        tts?.speak(getString(resId), TextToSpeech.QUEUE_FLUSH, null, "status")
    }

    //  ArDepthSource.Listener (GL thread)

    override fun onStats(stats: FloatArray) {
        if (!isRunning) return
        val now = SystemClock.elapsedRealtime()

        val status = stats[FlowBridge.STAT_STATUS].toInt()
        if (status != FlowBridge.STATUS_LOST) hasTracked = true

        if (status != lastStatus && now - lastSpeakMs > SPEAK_MIN_GAP_MS) {
            lastStatus = status
            speak(
                when (status) {
                    FlowBridge.STATUS_LOST ->
                        if (hasTracked) R.string.speak_tracking_lost else R.string.speak_initializing
                    FlowBridge.STATUS_SPARSE -> R.string.speak_depth_sparse
                    else -> R.string.speak_ready
                }
            )
        }

        val corridor = stats[FlowBridge.STAT_CORRIDOR]
        if (corridor > 0f && corridor < HAPTIC_RANGE_M && now - lastVibrateMs > HAPTIC_INTERVAL_MS) {
            lastVibrateMs = now
            vibrator.vibrate(
                VibrationEffect.createOneShot(HAPTIC_DURATION_MS, VibrationEffect.DEFAULT_AMPLITUDE)
            )
        }

        if (++hudFrameCount >= HUD_UPDATE_EVERY) {
            hudFrameCount = 0
            val hud = "Depth valid: %d%%  Floor: %.2f m\nHazards: %d  Corridor: %s".format(
                (stats[FlowBridge.STAT_VALID] * 100f).toInt(),
                stats[FlowBridge.STAT_FLOOR],
                stats[FlowBridge.STAT_HAZARDS].toInt(),
                if (corridor > 0f) "%.1f m".format(corridor) else "--"
            )
            runOnUiThread { if (isRunning) binding.debugText.text = hud }
        }
    }

    override fun onDebugFrame(bitmap: Bitmap) {
        runOnUiThread {
            if (isRunning) {
                binding.flowView.setImageBitmap(bitmap)
                binding.flowView.visibility = View.VISIBLE
            }
        }
    }

    //  Permissions

    private fun hasCameraPermission() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED

    private fun requestCameraPermission() =
        ActivityCompat.requestPermissions(
            this, arrayOf(Manifest.permission.CAMERA), REQUEST_CAMERA
        )

    override fun onRequestPermissionsResult(
        requestCode: Int, permissions: Array<out String>, grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQUEST_CAMERA) {
            if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED)
                startNavigation()
            else {
                binding.start.setText(R.string.start)
                binding.debugText.setText(R.string.waiting)
                Toast.makeText(this, "Camera permission required", Toast.LENGTH_LONG).show()
            }
        }
    }
}
