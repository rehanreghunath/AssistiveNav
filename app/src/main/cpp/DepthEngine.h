#pragma once

#include "DepthTypes.h"

#include <array>
#include <cstdint>

namespace assistivenav {

    class DepthEngine {
    public:
        DepthEngine();
        ~DepthEngine() = default;

        DepthEngine(const DepthEngine&)            = delete;
        DepthEngine& operator=(const DepthEngine&) = delete;

        /** Turn one ARCore raw-depth frame into obstacle clusters.
         *  Unprojects confident pixels to a gravity-aligned, heading-relative
         *  frame, tracks the floor height, and clusters points between
         *  kObstacleMinH and kObstacleMaxH above the floor on a top-down grid.
         *  img.depth == nullptr counts as a frame with zero valid depth.
         *  Clusters are sorted nearest-first. Must not allocate. */
        void process(const DepthImage& img, const CameraGeometry& cam,
                     ClusterFrame& out, DepthStats& stats);

        /** Colour-code the last processed frame into dst as RGBA, rotated
         *  clockwise by rotationDegrees (0/90/180/270). Returns false when
         *  there is no frame or dst is too small (needs width*height*4 bytes). */
        bool renderDebugRgba(uint8_t* dst, int64_t capacityBytes, int rotationDegrees) const;

    private:
        static constexpr int kMaxPixels = 320 * 240;

        static constexpr float kMinDepthM       = 0.25f;
        static constexpr float kMaxDepthM       = 5.0f;
        // Raw-depth confidence below this is treated as unknown, not as free space.
        static constexpr int   kMinConfidence   = 102;
        static constexpr float kMinHeadingLen   = 0.2f;

        // The floor is the dominant height peak between these camera-relative
        // heights. The upper bound sits below table height so a desk
        // is not mistaken for the floor.
        static constexpr float kFloorMinH        = -1.9f;
        static constexpr float kFloorMaxH        = -0.7f;
        static constexpr float kFloorBinM        = 0.05f;
        static constexpr int   kFloorBins        = 32;
        static constexpr float kFloorMaxFwdM     = 3.5f;
        static constexpr int   kMinFloorPoints   = 30;
        static constexpr float kMinFloorPeakFrac = 0.20f;
        static constexpr float kFloorAlpha       = 0.15f;
        static constexpr float kFloorJumpM       = 0.30f;
        static constexpr int   kFloorJumpFrames  = 15;
        static constexpr float kDefaultFloorM    = -1.25f;

        // Obstacle band above the floor. The slack grows with range because
        // depth noise grows with range.
        static constexpr float kObstacleMinH     = 0.20f;
        static constexpr float kHeightSlackPerM  = 0.02f;
        static constexpr float kObstacleMaxH     = 2.0f;

        static constexpr float kCellM            = 0.10f;
        static constexpr int   kGridCols         = 50;
        static constexpr int   kGridRows         = 50;
        static constexpr int   kGridCells        = kGridCols * kGridRows;
        static constexpr float kGridHalfWidthM   = 2.5f;

        static constexpr int   kMinCellPoints    = 4;
        static constexpr int   kMinClusterPoints = 15;
        static constexpr float kMinTopM          = 0.35f;
        // Only cells within this distance of the nearest cell define the
        // cluster's audio position, so a long wall is placed where it is closest.
        static constexpr float kBandM            = 0.6f;

        static constexpr float kWallMinSpanM     = 1.2f;
        static constexpr float kWallMinTopM      = 0.8f;
        static constexpr float kPoleMaxSpanM     = 0.5f;
        static constexpr float kPoleMinTopM      = 0.8f;

        static constexpr float kSparseFraction   = 0.10f;
        static constexpr int   kSparseFrameLimit = 30;

        enum : uint8_t {
            kLabelInvalid = 0, kLabelPending, kLabelFloor, kLabelObstacle, kLabelOverhead
        };

        struct Cell {
            int   count = 0;
            float sumLat = 0.0f, sumFwd = 0.0f, sumH = 0.0f;
            float minRange = 1e9f;
            float minHA = 1e9f, maxHA = -1e9f;
        };

        int   mW;
        int   mH;
        float mFloorHeightM;
        bool  mFloorLocked;
        int   mFloorJumpFrames;
        float mHeadX;
        float mHeadZ;
        int   mSparseFrames;

        std::array<float,   kMaxPixels> mPtFwd;
        std::array<float,   kMaxPixels> mPtLat;
        std::array<float,   kMaxPixels> mPtH;
        std::array<uint8_t, kMaxPixels> mLabel;

        std::array<Cell,    kGridCells> mGrid;
        std::array<uint8_t, kGridCells> mVisited;
        std::array<int,     kGridCells> mStack;
        std::array<int,     kGridCells> mComp;

        void updateFloor(const int* hist, int total);
        void buildClusters(ClusterFrame& out);
        void trackSparsity(float validFraction, DepthStats& stats);
    };

} // namespace assistivenav
