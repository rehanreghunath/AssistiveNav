package com.rehanreghunath.assistivenav

import android.app.Activity
import android.graphics.Bitmap
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.Image
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.util.Log
import android.view.Surface
import androidx.core.graphics.createBitmap
import com.google.ar.core.Camera
import com.google.ar.core.Config
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.NotYetAvailableException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

class ArDepthSource(
    private val activity: Activity,
    private val listener: Listener
) : GLSurfaceView.Renderer {

    interface Listener {
        /** GL thread. The array is reused every frame; read it, do not keep it. */
        fun onStats(stats: FloatArray)
        /** GL thread. */
        fun onDebugFrame(bitmap: Bitmap)
    }

    companion object {
        private const val TAG = "ArDepthSource"
        private const val DEBUG_EVERY = 3
        private const val ROTATION_CHECK_EVERY = 30
    }

    @Volatile var debugEnabled = false

    private var session: Session? = null
    private var boundSession: Session? = null
    private var textureId = 0
    private var viewW = 1
    private var viewH = 1
    private var nativeReady = false

    private val cam   = FloatArray(FlowBridge.CAM_FLOATS)
    private val stats = FloatArray(FlowBridge.STAT_FLOATS)
    private var intrinsicsReady = false
    private var frameCount = 0

    private var sensorOrientation = 90
    private var displayRotation = Surface.ROTATION_0
    private var debugRotation = 0

    private var depthScratch: ByteBuffer? = null
    private var confScratch: ByteBuffer? = null
    private var debugBitmap: Bitmap? = null
    private var debugBuffer: ByteBuffer? = null

    //  Session lifecycle (main thread)

    fun start() {
        val existing = session
        if (existing != null) {
            existing.resume()
            return
        }
        val created = Session(activity)
        if (!created.isDepthModeSupported(Config.DepthMode.RAW_DEPTH_ONLY)) {
            created.close()
            throw IllegalStateException("ARCore raw depth is not supported on this device")
        }
        val config = Config(created).apply {
            depthMode = Config.DepthMode.RAW_DEPTH_ONLY
            updateMode = Config.UpdateMode.BLOCKING
            planeFindingMode = Config.PlaneFindingMode.DISABLED
            lightEstimationMode = Config.LightEstimationMode.DISABLED
        }
        created.configure(config)
        sensorOrientation = readSensorOrientation(created)
        intrinsicsReady = false
        session = created
        created.resume()
    }

    fun stop() {
        session?.pause()
    }

    fun release() {
        session?.close()
        session = null
        boundSession = null
    }

    /** GL thread only. */
    fun shutdownNative() {
        nativeReady = false
        FlowBridge.nativeDestroy()
    }

    private fun readSensorOrientation(s: Session): Int = try {
        val cm = activity.getSystemService(Activity.CAMERA_SERVICE) as CameraManager
        cm.getCameraCharacteristics(s.cameraConfig.cameraId)
            .get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
    } catch (e: Exception) {
        Log.w(TAG, "Sensor orientation unavailable: ${e.message}")
        90
    }

    //  GLSurfaceView.Renderer (GL thread)

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0f, 0f, 0f, 1f)
        val tex = IntArray(1)
        GLES20.glGenTextures(1, tex, 0)
        textureId = tex[0]
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, textureId)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        boundSession = null
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewW = width
        viewH = height
        GLES20.glViewport(0, 0, width, height)
        boundSession = null
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
        val s = session ?: return

        if (boundSession !== s) {
            s.setCameraTextureName(textureId)
            displayRotation = currentDisplayRotation()
            s.setDisplayGeometry(displayRotation, viewW, viewH)
            updateDebugRotation()
            boundSession = s
        }
        if (!nativeReady) {
            FlowBridge.nativeInit(activity.cacheDir.absolutePath)
            nativeReady = true
        }
        if (frameCount % ROTATION_CHECK_EVERY == 0) {
            val rotation = currentDisplayRotation()
            if (rotation != displayRotation) {
                displayRotation = rotation
                s.setDisplayGeometry(rotation, viewW, viewH)
                updateDebugRotation()
            }
        }

        val frame = try {
            s.update()
        } catch (e: Exception) {
            Log.w(TAG, "session.update failed: ${e.message}")
            return
        }

        val camera = frame.camera
        val tracking = camera.trackingState == TrackingState.TRACKING
        if (tracking && !intrinsicsReady) cacheIntrinsics(camera)

        var depthImage: Image? = null
        var confImage: Image? = null
        if (tracking && intrinsicsReady) {
            try {
                depthImage = frame.acquireRawDepthImage16Bits()
                confImage = frame.acquireRawDepthConfidenceImage()
            } catch (e: NotYetAvailableException) {
                depthImage?.close()
                depthImage = null
                confImage = null
            }
        }

        try {
            if (tracking) camera.pose.toMatrix(cam, 0)

            val d = depthImage
            val c = confImage
            if (d != null && c != null) {
                val dPlane = d.planes[0]
                val cPlane = c.planes[0]
                val dBuf = ensureDirect(dPlane.buffer, depthScratch)
                val cBuf = ensureDirect(cPlane.buffer, confScratch)
                if (dBuf !== dPlane.buffer) depthScratch = dBuf
                if (cBuf !== cPlane.buffer) confScratch = cBuf

                FlowBridge.nativeProcessDepth(
                    dBuf, cBuf, d.width, d.height, dPlane.rowStride, cPlane.rowStride,
                    cam, frame.timestamp, tracking, stats
                )
                if (debugEnabled && frameCount % DEBUG_EVERY == 0) renderDebug(d.width, d.height)
            } else {
                FlowBridge.nativeProcessDepth(
                    null, null, 0, 0, 0, 0, cam, frame.timestamp, tracking, stats
                )
            }
            listener.onStats(stats)
        } finally {
            depthImage?.close()
            confImage?.close()
        }
        frameCount++
    }

    //  Helpers

    private fun cacheIntrinsics(camera: Camera) {
        val k = camera.textureIntrinsics
        cam[16] = k.focalLength[0]
        cam[17] = k.focalLength[1]
        cam[18] = k.principalPoint[0]
        cam[19] = k.principalPoint[1]
        cam[20] = k.imageDimensions[0].toFloat()
        cam[21] = k.imageDimensions[1].toFloat()
        intrinsicsReady = true
    }

    private fun ensureDirect(src: ByteBuffer, scratch: ByteBuffer?): ByteBuffer {
        src.rewind()
        if (src.isDirect) return src
        val dst = if (scratch != null && scratch.capacity() >= src.remaining()) scratch
                  else ByteBuffer.allocateDirect(src.remaining()).order(ByteOrder.nativeOrder())
        dst.clear()
        dst.put(src)
        dst.flip()
        return dst
    }

    @Suppress("DEPRECATION")
    private fun currentDisplayRotation(): Int = activity.windowManager.defaultDisplay.rotation

    private fun updateDebugRotation() {
        val displayDegrees = when (displayRotation) {
            Surface.ROTATION_90 -> 90
            Surface.ROTATION_180 -> 180
            Surface.ROTATION_270 -> 270
            else -> 0
        }
        debugRotation = (sensorOrientation - displayDegrees + 360) % 360
    }

    private fun renderDebug(w: Int, h: Int) {
        val swapped = debugRotation == 90 || debugRotation == 270
        val bw = if (swapped) h else w
        val bh = if (swapped) w else h

        var bmp = debugBitmap
        if (bmp == null || bmp.width != bw || bmp.height != bh) {
            bmp = createBitmap(bw, bh)
            debugBitmap = bmp
            debugBuffer = ByteBuffer.allocateDirect(bw * bh * 4).order(ByteOrder.nativeOrder())
        }
        val buf = debugBuffer ?: return
        if (!FlowBridge.nativeRenderDebug(buf, debugRotation)) return
        buf.rewind()
        bmp.copyPixelsFromBuffer(buf)
        listener.onDebugFrame(bmp)
    }
}
