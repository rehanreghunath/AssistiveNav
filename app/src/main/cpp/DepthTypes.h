#pragma once

#include <array>
#include <cstdint>

namespace assistivenav {

    static constexpr int kMaxClusters = 8;
    static constexpr int kMaxHazards  = 4;

    enum class HazardKind : uint8_t { Object = 0, Pole = 1, Wall = 2 };

    // One ARCore raw-depth frame. depth is 16-bit little-endian millimetres
    // (nullptr = no depth this frame); conf is 8-bit, 255 = most confident.
    struct DepthImage {
        const uint8_t* depth = nullptr;
        const uint8_t* conf  = nullptr;
        int depthStrideBytes = 0;
        int confStrideBytes  = 0;
        int width  = 0;
        int height = 0;
    };

    // camToWorld is ARCore Pose.toMatrix(): column-major, OpenGL camera
    // convention (+X right, +Y up, -Z forward), world +Y = up.
    // Intrinsics belong to the image the depth map is aligned with.
    struct CameraGeometry {
        float camToWorld[16] = {};
        float fx = 1.0f, fy = 1.0f, cx = 0.0f, cy = 0.0f;
        float imageWidth = 1.0f, imageHeight = 1.0f;
    };

    struct DepthStats {
        float validFraction = 0.0f;
        float floorHeightM  = 0.0f;
        int   obstaclePoints = 0;
        bool  depthSparse    = false;
    };

    struct HazardCluster {
        float lateralM = 0.0f;   // +right of the user's heading
        float forwardM = 0.0f;
        float heightM  = 0.0f;   // mean height relative to the camera, +up
        float nearestM = 0.0f;   // ground-plane distance to the closest point
        float spanM    = 0.0f;   // largest horizontal extent
        float topM     = 0.0f;   // top of the cluster above the floor
        HazardKind kind = HazardKind::Object;
    };

    struct ClusterFrame {
        std::array<HazardCluster, kMaxClusters> clusters;
        int count = 0;
    };

    struct TrackedHazard {
        float lateralM = 0.0f;
        float forwardM = 0.0f;
        float heightM  = 0.0f;
        float rangeM   = 0.0f;
        float closingSpeedMps = 0.0f;   // + when the gap is shrinking
        float ttcS      = 0.0f;         // 0 = not closing
        float spanM     = 0.0f;
        float topM      = 0.0f;
        float proximity = 0.0f;         // [0,1]: 0 = at alert range, 1 = critical
        float threat    = 0.0f;         // [0,1]: proximity weighted by walking corridor and TTC
        int   age = 0;
        int   missedFrames = 0;
        HazardKind kind = HazardKind::Object;
        bool  active  = false;
        bool  audible = false;
    };

    // hazards[i] is tracker slot i; AudioEngine source i plays slot i so a
    // sound never jumps between two different obstacles.
    struct HazardFrame {
        std::array<TrackedHazard, kMaxHazards> hazards;
        int     activeCount = 0;
        float   nearestCorridorM = 0.0f;   // 0 = nothing audible in the walking corridor
        int64_t timestampNs = 0;
    };

} // namespace assistivenav
