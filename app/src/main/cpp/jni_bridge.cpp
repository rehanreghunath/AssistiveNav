#include <jni.h>
#include <android/log.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include "DepthEngine.h"
#include "HazardTracker.h"
#include "AudioEngine.h"

#define LOG_TAG "JNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

static std::unique_ptr<assistivenav::DepthEngine>    gDepth;
static std::unique_ptr<assistivenav::HazardTracker>  gTracker;
static std::unique_ptr<assistivenav::AudioEngine>    gAudio;

static std::mutex gMutex;
static int64_t    gPrevTimestampNs = 0;

static constexpr int kCamFloats  = 22;
static constexpr int kStatFloats = 5;

enum : int { kStatusOk = 0, kStatusDepthSparse = 1, kStatusTrackingLost = 2 };

//
//  writeAudioConfig
//
//  OpenAL-Soft reads an extra config file named by ALSOFT_CONF. A 480-frame
//  period with 2 periods at 48 kHz gives ~20 ms of output buffering. The
//  backend may clamp these values; the file only requests them.
//

static void writeAudioConfig(const char* dir) {
    char path[512];
    std::snprintf(path, sizeof(path), "%s/alsoft.conf", dir);
    FILE* f = std::fopen(path, "w");
    if (!f) { LOGE("Cannot write %s", path); return; }
    std::fputs("[general]\nfrequency=48000\nperiod_size=480\nperiods=2\n", f);
    std::fclose(f);
    setenv("ALSOFT_CONF", path, 1);
}

extern "C" {

JNIEXPORT void JNICALL
Java_com_rehanreghunath_assistivenav_FlowBridge_nativeInit(
        JNIEnv* env, jobject /*thiz*/, jstring cacheDir) {
    std::lock_guard<std::mutex> lock(gMutex);

    const char* dir = cacheDir ? env->GetStringUTFChars(cacheDir, nullptr) : nullptr;
    if (dir) {
        writeAudioConfig(dir);
        env->ReleaseStringUTFChars(cacheDir, dir);
    }

    gDepth   = std::make_unique<assistivenav::DepthEngine>();
    gTracker = std::make_unique<assistivenav::HazardTracker>();
    gAudio   = std::make_unique<assistivenav::AudioEngine>();
    gPrevTimestampNs = 0;

    if (!gAudio->isReady()) {
        LOGE("AudioEngine init failed — continuing without audio");
    }
    LOGI("All subsystems init");
}

//
//  nativeProcessDepth — full pipeline for one ARCore frame
//
//    DepthEngine (unproject, floor, cluster)
//      → HazardTracker (match, smooth, TTC, threat)
//      → AudioEngine::updateFromHazards
//
//  Buffers are direct ByteBuffers read in place: no JNI array copies or
//  allocations on the hot path. cam layout (22 floats):
//    [0..15] camera-to-world matrix (column-major), [16..19] fx fy cx cy,
//    [20..21] image width/height the intrinsics belong to.
//  outStats (5 floats): status, nearest corridor hazard (m, 0 = none),
//    valid-depth fraction, floor height (m), audible hazard count.
//
//  If a buffer fails validation the depth is dropped (treated as "no depth"),
//  never guessed: that path ends in silence plus a spoken warning.
//

JNIEXPORT void JNICALL
Java_com_rehanreghunath_assistivenav_FlowBridge_nativeProcessDepth(
        JNIEnv* env, jobject /*thiz*/,
        jobject depthBuf, jobject confBuf,
        jint width, jint height, jint depthStride, jint confStride,
        jfloatArray camArr, jlong timestampNs, jboolean trackingOk,
        jfloatArray outStats) {

    std::lock_guard<std::mutex> lock(gMutex);
    if (!gDepth || !gTracker || !gAudio) return;

    jfloat cam[kCamFloats];
    env->GetFloatArrayRegion(camArr, 0, kCamFloats, cam);

    const int64_t ts = static_cast<int64_t>(timestampNs);
    const float dtS = (gPrevTimestampNs != 0)
            ? std::clamp(static_cast<float>(ts - gPrevTimestampNs) * 1e-9f, 0.005f, 0.25f)
            : 0.033f;
    gPrevTimestampNs = ts;

    const bool tracking = (trackingOk == JNI_TRUE);

    assistivenav::DepthStats  stats{};
    assistivenav::HazardFrame hazards{};

    if (tracking) {
        assistivenav::DepthImage img;
        if (depthBuf && confBuf && width > 0 && height > 0) {
            const auto* d = static_cast<const uint8_t*>(env->GetDirectBufferAddress(depthBuf));
            const auto* c = static_cast<const uint8_t*>(env->GetDirectBufferAddress(confBuf));
            const jlong dCap = env->GetDirectBufferCapacity(depthBuf);
            const jlong cCap = env->GetDirectBufferCapacity(confBuf);
            if (d && c &&
                dCap >= static_cast<jlong>(depthStride) * height &&
                cCap >= static_cast<jlong>(confStride)  * height) {
                img.depth = d;
                img.conf  = c;
                img.depthStrideBytes = depthStride;
                img.confStrideBytes  = confStride;
                img.width  = width;
                img.height = height;
            } else {
                LOGE("Depth buffers invalid: direct=%d/%d cap=%lld/%lld",
                     d != nullptr, c != nullptr,
                     static_cast<long long>(dCap), static_cast<long long>(cCap));
            }
        }

        assistivenav::CameraGeometry geo;
        std::memcpy(geo.camToWorld, cam, 16 * sizeof(float));
        geo.fx = cam[16]; geo.fy = cam[17];
        geo.cx = cam[18]; geo.cy = cam[19];
        geo.imageWidth = cam[20]; geo.imageHeight = cam[21];

        if (geo.fx <= 0.0f || geo.fy <= 0.0f || geo.imageWidth <= 0.0f || geo.imageHeight <= 0.0f)
            img.depth = nullptr;

        assistivenav::ClusterFrame clusters;
        gDepth->process(img, geo, clusters, stats);
        hazards = gTracker->update(clusters, ts);
    } else {
        gTracker->reset();
    }

    gAudio->updateFromHazards(hazards, tracking, dtS);

    int status = kStatusOk;
    if (!tracking)             status = kStatusTrackingLost;
    else if (stats.depthSparse) status = kStatusDepthSparse;

    const jfloat out[kStatFloats] = {
            static_cast<float>(status),
            hazards.nearestCorridorM,
            stats.validFraction,
            stats.floorHeightM,
            static_cast<float>(hazards.activeCount)
    };
    env->SetFloatArrayRegion(outStats, 0, kStatFloats, out);
}

JNIEXPORT jboolean JNICALL
Java_com_rehanreghunath_assistivenav_FlowBridge_nativeRenderDebug(
        JNIEnv* env, jobject /*thiz*/, jobject dstBuf, jint rotationDegrees) {
    std::lock_guard<std::mutex> lock(gMutex);
    if (!gDepth || !dstBuf) return JNI_FALSE;
    auto* dst = static_cast<uint8_t*>(env->GetDirectBufferAddress(dstBuf));
    const jlong cap = env->GetDirectBufferCapacity(dstBuf);
    if (!dst) return JNI_FALSE;
    return gDepth->renderDebugRgba(dst, static_cast<int64_t>(cap),
                                   static_cast<int>(rotationDegrees)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_rehanreghunath_assistivenav_FlowBridge_nativeDestroy(
        JNIEnv* /*env*/, jobject /*thiz*/) {
    std::lock_guard<std::mutex> lock(gMutex);
    gAudio.reset();
    gTracker.reset();
    gDepth.reset();
    LOGI("All native resources destroyed");
}

} // extern "C"
