package com.rehanreghunath.assistivenav

import java.nio.ByteBuffer

object FlowBridge {
    init {
        System.loadLibrary("assistivenav")
    }

    const val CAM_FLOATS  = 22
    const val STAT_FLOATS = 5

    const val STAT_STATUS    = 0
    const val STAT_CORRIDOR  = 1
    const val STAT_VALID     = 2
    const val STAT_FLOOR     = 3
    const val STAT_HAZARDS   = 4

    const val STATUS_OK      = 0
    const val STATUS_SPARSE  = 1
    const val STATUS_LOST    = 2

    /** Create DepthEngine, HazardTracker and AudioEngine. cacheDir receives the
     *  generated OpenAL-Soft config. Call from the GL thread: OpenAL start-up
     *  is too slow for the main thread. */
    external fun nativeInit(cacheDir: String)

    /**
     * Process one ARCore frame.
     *
     * @param depth       direct buffer of the raw depth image (16-bit mm), or null if none yet
     * @param confidence  direct buffer of the raw depth confidence image (8-bit), or null
     * @param width       depth image width
     * @param height      depth image height
     * @param depthStride depth row stride in bytes
     * @param confStride  confidence row stride in bytes
     * @param cam         [0..15] Pose.toMatrix(), [16..19] fx fy cx cy, [20..21] image w/h
     * @param timestampNs Frame.getTimestamp()
     * @param trackingOk  Camera.trackingState == TRACKING
     * @param outStats    filled with STAT_* values
     */
    external fun nativeProcessDepth(
        depth: ByteBuffer?,
        confidence: ByteBuffer?,
        width: Int,
        height: Int,
        depthStride: Int,
        confStride: Int,
        cam: FloatArray,
        timestampNs: Long,
        trackingOk: Boolean,
        outStats: FloatArray
    )

    /** Fill dst (direct, width*height*4 bytes) with the colour-coded last frame,
     *  rotated clockwise by rotationDegrees. False if nothing to draw. */
    external fun nativeRenderDebug(dst: ByteBuffer, rotationDegrees: Int): Boolean

    /** Release all native resources. Call from the GL thread. */
    external fun nativeDestroy()
}
