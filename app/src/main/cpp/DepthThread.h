#pragma once

#include "FlowTypes.h"
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace assistivenav {

class DepthEstimator;  // forward declaration

class DepthThread {
public:
    // estimator must outlive this object. Does NOT start the thread.
    explicit DepthThread(DepthEstimator* estimator);
    ~DepthThread();

    DepthThread(const DepthThread&) = delete;
    DepthThread& operator=(const DepthThread&) = delete;

    // Start the background inference thread. Call once.
    void start();

    // Submit a Y-plane frame for depth estimation. Non-blocking.
    // Copies the frame data into an internal staging buffer.
    // If a previous frame is still queued, it is overwritten (drop-oldest).
    // Called from the camera thread.
    void submitFrame(const uint8_t* yPlane, int width, int height,
                     int rowStride, int64_t timestampNs);

    // Read the latest depth result. Lock-free, called from camera thread.
    // Returns a copy of the most recent DepthResult.
    DepthResult getLatestDepth() const;

    // Stop the thread and wait for it to finish.
    void stop();

private:
    DepthEstimator* mEstimator;  // not owned

    // Staging buffer (pre-allocated to max expected frame size)
    std::vector<uint8_t> mStagingBuf;
    int mStagedWidth = 0;
    int mStagedHeight = 0;
    int mStagedRowStride = 0;
    int64_t mStagedTimestampNs = 0;

    // Synchronization
    std::mutex mMutex;                  // protects staging buffer only
    std::condition_variable mCondVar;
    std::atomic<bool> mWorkReady{false};
    std::atomic<bool> mRunning{false};

    // Double-buffered depth output (atomic swap for lock-free reading)
    DepthResult mResultSlot[2];
    std::atomic<int> mReadIdx{0};

    std::thread mThread;

    void threadLoop();
};

} // namespace assistivenav
