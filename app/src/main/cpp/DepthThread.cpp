#include "DepthThread.h"
#include "DepthEstimator.h" // Assume DepthEstimator is defined here
#include <android/log.h>
#include <cstring>

#define LOG_TAG "DepthThread"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace assistivenav {

// Pre-allocate for 1280x720 max expected frame to avoid heap allocations
constexpr int kMaxFramePixels = 1280 * 720;

DepthThread::DepthThread(DepthEstimator* estimator)
    : mEstimator(estimator) {
    mStagingBuf.reserve(kMaxFramePixels);
    mStagingBuf.resize(kMaxFramePixels);
    LOGI("DepthThread constructed.");
}

DepthThread::~DepthThread() {
    stop();
}

void DepthThread::start() {
    if (mRunning.load()) {
        LOGE("DepthThread is already running.");
        return;
    }
    mRunning.store(true);
    mWorkReady.store(false);
    mThread = std::thread(&DepthThread::threadLoop, this);
    LOGI("DepthThread started.");
}

void DepthThread::submitFrame(const uint8_t* yPlane, int width, int height,
                              int rowStride, int64_t timestampNs) {
    if (!mRunning.load()) {
        return;
    }

    const int expectedSize = height * rowStride;
    
    std::lock_guard<std::mutex> lock(mMutex);
    
    if (mStagingBuf.size() < expectedSize) {
        mStagingBuf.resize(expectedSize);
    }
    
    std::memcpy(mStagingBuf.data(), yPlane, expectedSize);
    mStagedWidth = width;
    mStagedHeight = height;
    mStagedRowStride = rowStride;
    mStagedTimestampNs = timestampNs;
    
    mWorkReady.store(true);
    mCondVar.notify_one();
}

DepthResult DepthThread::getLatestDepth() const {
    const int currentIdx = mReadIdx.load();
    return mResultSlot[currentIdx];
}

void DepthThread::stop() {
    if (mRunning.exchange(false)) {
        mCondVar.notify_one();
        if (mThread.joinable()) {
            mThread.join();
        }
        LOGI("DepthThread stopped.");
    }
}

void DepthThread::threadLoop() {
    // Local buffer pre-allocated to avoid per-frame heap allocations
    std::vector<uint8_t> localBuf;
    localBuf.reserve(kMaxFramePixels);
    localBuf.resize(kMaxFramePixels);

    int localWidth = 0;
    int localHeight = 0;
    int localRowStride = 0;
    int64_t localTimestampNs = 0;

    LOGI("DepthThread loop started.");

    while (mRunning.load()) {
        {
            std::unique_lock<std::mutex> lock(mMutex);
            mCondVar.wait(lock, [this]() {
                return !mRunning.load() || mWorkReady.load();
            });

            if (!mRunning.load()) {
                break;
            }

            const int expectedSize = mStagedHeight * mStagedRowStride;
            if (localBuf.size() < expectedSize) {
                localBuf.resize(expectedSize);
            }
            std::memcpy(localBuf.data(), mStagingBuf.data(), expectedSize);
            localWidth = mStagedWidth;
            localHeight = mStagedHeight;
            localRowStride = mStagedRowStride;
            localTimestampNs = mStagedTimestampNs;
            
            mWorkReady.store(false);
        }

        if (mEstimator) {
            // Assume estimateDepth returns a DepthResult struct
            const DepthResult result = mEstimator->estimateDepth(
                localBuf.data(), localWidth, localHeight, localRowStride, localTimestampNs);
            
            const int currentIdx = mReadIdx.load();
            const int nextIdx = 1 - currentIdx;
            
            mResultSlot[nextIdx] = result;
            mReadIdx.store(nextIdx);
        }
    }
    
    LOGI("DepthThread loop finished.");
}

} // namespace assistivenav
