#include "DepthFlowFuser.h"
#include <android/log.h>
#include <algorithm>
#include <cmath>
#include <cstring>

#define LOG_TAG "DepthFlowFuser"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

namespace assistivenav {

    DepthFlowFuser::DepthFlowFuser(int frameW, int frameH, int depthW, int depthH)
        : mFrameW(frameW), mFrameH(frameH), mDepthW(depthW), mDepthH(depthH)
    {
        std::memset(mCellMeanDepth, 0, sizeof(mCellMeanDepth));
        LOGI("Created frame=%dx%d depth=%dx%d", frameW, frameH, depthW, depthH);
    }

    float DepthFlowFuser::sampleDepth(const DepthOutput& d, float px, float py) const {
        const int x = std::clamp(static_cast<int>(px * mDepthW / mFrameW), 0, mDepthW - 1);
        const int y = std::clamp(static_cast<int>(py * mDepthH / mFrameH), 0, mDepthH - 1);
        return d.depthMap[y * mDepthW + x];
    }

    float DepthFlowFuser::estimateBackgroundDepth(const DepthOutput& d) const {
        // O(N) coarse histogram — avoids sorting kDepthPixels values per frame.
        int hist[16] = {};
        for (int i = 0; i < kDepthPixels; ++i)
            ++hist[std::min(static_cast<int>(d.depthMap[i] * 16.0f), 15)];

        // Find the bucket containing the kBgDepthFraction-th percentile.
        const int target = static_cast<int>(kDepthPixels * kBgDepthFraction);
        int cumul = 0;
        for (int b = 0; b < 16; ++b) {
            cumul += hist[b];
            if (cumul >= target) return (b + 0.5f) / 16.0f;
        }
        return 0.5f;
    }

    void DepthFlowFuser::fuse(FlowResult& flow,
                              const DepthOutput* depth,
                              int64_t frameTimestampNs) {
        std::memset(mCellMeanDepth, 0, sizeof(mCellMeanDepth));

        const bool depthValid = depth && depth->valid &&
            (frameTimestampNs - depth->timestampNs) < kDepthStalenessNs;

        if (!depthValid) {
            for (FlowVector& fv : flow.vectors) {
                fv.depthVal    = 0.0f;
                fv.depthAnomaly = 0.0f;
            }
            return;
        }

        const float bgDepth = estimateBackgroundDepth(*depth);

        float cellDepthSum[9] = {};
        int   cellDepthCount[9] = {};

        for (FlowVector& fv : flow.vectors) {
            fv.depthVal = sampleDepth(*depth, fv.x0, fv.y0);

            // Surfaces closer than background (higher depth value) score higher anomaly.
            // Ratio > 1 means closer than background; ratio = kAnomalyDepthCap → score 1.
            const float ratio = fv.depthVal / (bgDepth + 0.05f);
            fv.depthAnomaly = std::clamp(
                (ratio - 1.0f) / (kAnomalyDepthCap - 1.0f), 0.0f, 1.0f);

            // Accumulate into 3×3 grid (matches GridAnalyzer cell layout)
            const int col = std::clamp(static_cast<int>(fv.x0 * 3.0f / mFrameW), 0, 2);
            const int row = std::clamp(static_cast<int>(fv.y0 * 3.0f / mFrameH), 0, 2);
            const int idx = row * 3 + col;
            cellDepthSum[idx]  += fv.depthVal;
            ++cellDepthCount[idx];
        }

        for (int i = 0; i < 9; ++i) {
            mCellMeanDepth[i] = cellDepthCount[i] > 0
                ? cellDepthSum[i] / static_cast<float>(cellDepthCount[i])
                : 0.0f;
        }
    }

} // namespace assistivenav
