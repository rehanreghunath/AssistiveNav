#pragma once

#include "FlowTypes.h"
#include <cstdint>

namespace assistivenav {

    // Fuses a DepthOutput from DepthEngine into the current FlowResult.
    //
    // For each FlowVector, samples the depth map at the vector's pixel origin
    // and computes a depthAnomaly score [0,1]: how much closer is this surface
    // than the scene background at the same FOE angular distance?
    //
    // Also accumulates per-cell mean depth into a 9-element array (3×3) for
    // GridAnalyzer to use as a danger-score boost.
    //
    // When the latest DepthOutput is absent or older than kDepthStalenessNs,
    // all depth fields are zeroed and the pure-flow path takes over without
    // any degradation.
    //
    // References:
    //   Yang et al., "Depth Anything V2", arXiv 2406.09414
    //   Ranftl et al., "Towards Robust Monocular Depth Estimation", TPAMI 2022

    class DepthFlowFuser {
    public:
        // frameW/H: camera resolution; depthW/H: DepthEngine output dimensions.
        DepthFlowFuser(int frameW, int frameH, int depthW, int depthH);

        // Tags each FlowVector with depthVal and depthAnomaly (in-place).
        // Populates cellMeanDepth() for GridAnalyzer.
        // depth may be nullptr; frameTimestampNs is used to detect staleness.
        void fuse(FlowResult& flow,
                  const DepthOutput* depth,
                  int64_t frameTimestampNs);

        // 9-element array [0,1] (1=closest); valid after fuse() returns.
        // Index layout matches GridAnalyzer's 3×3 grid (row-major, top-left=0).
        const float* cellMeanDepth() const { return mCellMeanDepth; }

    private:
        const int mFrameW;
        const int mFrameH;
        const int mDepthW;
        const int mDepthH;

        float mCellMeanDepth[9];

        // Depth output older than this is treated as unavailable.
        static constexpr int64_t kDepthStalenessNs = 200'000'000LL;  // 200 ms

        // The fraction of pixels (sorted by depth) used to define the background
        // depth level.  70th percentile means 70% of pixels are ≤ background depth;
        // only the top-30% (closest) surfaces are considered potential obstacles.
        static constexpr float kBgDepthFraction = 0.70f;

        // A vector whose depth ratio exceeds this relative to background maps to
        // depthAnomaly = 1.0.  Ratio = vectorDepth / backgroundDepth.
        static constexpr float kAnomalyDepthCap = 3.0f;

        // Nearest-neighbour depth sample for the vector's pixel location.
        float sampleDepth(const DepthOutput& d, float px, float py) const;

        // Coarse histogram-based percentile to avoid sorting kDepthPixels values
        // on the camera thread.  16-bucket resolution = 6.25% step, sufficient
        // for a threshold comparison.
        float estimateBackgroundDepth(const DepthOutput& d) const;
    };

} // namespace assistivenav
