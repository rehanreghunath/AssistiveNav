#pragma once

#include "DepthTypes.h"

#include <array>
#include <cstdint>

namespace assistivenav {

    class HazardTracker {
    public:
        HazardTracker() = default;
        ~HazardTracker() = default;

        HazardTracker(const HazardTracker&)            = delete;
        HazardTracker& operator=(const HazardTracker&) = delete;

        /** Match this frame's clusters to persistent slots (greedy,
         *  nearest-first), smooth them, estimate closing speed and TTC, and
         *  score threat. A slot becomes audible only after kMinAgeFrames
         *  matches. Must not allocate. */
        HazardFrame update(const ClusterFrame& clusters, int64_t timestampNs);

        /** Drop all slots, e.g. when ARCore loses tracking and positions go stale. */
        void reset();

    private:
        static constexpr float kMatchRadiusM    = 0.6f;
        static constexpr float kReplaceMarginM  = 0.3f;
        static constexpr int   kMinAgeFrames    = 3;
        static constexpr int   kMaxMissedFrames = 8;

        static constexpr float kAlphaPos        = 0.5f;
        static constexpr float kAlphaRange      = 0.5f;
        // Range noise of a few cm would give metres/second of fake speed at
        // 30 fps, so speed is measured over a window instead of frame to frame.
        static constexpr float kSpeedWindowS    = 0.3f;
        static constexpr float kAlphaSpeed      = 0.5f;
        static constexpr float kMinClosingMps   = 0.3f;

        static constexpr float kAlertRangeM     = 4.0f;
        static constexpr float kCriticalRangeM  = 0.6f;
        static constexpr float kCorridorHalfM   = 0.6f;
        static constexpr float kSideFullM       = 1.8f;
        static constexpr float kSideWeight      = 0.35f;
        static constexpr float kTtcHorizonS     = 3.0f;
        static constexpr float kTtcBoost        = 0.3f;
        static constexpr float kMinAudibleThreat = 0.02f;
        static constexpr float kDefaultDtS      = 0.033f;

        std::array<TrackedHazard, kMaxHazards> mTracks{};
        std::array<float, kMaxHazards> mRefRangeM{};
        std::array<float, kMaxHazards> mRefAgeS{};
        int64_t mPrevTimestampNs = 0;

        static float proximityOf(float rangeM);
        static float threatOf(const TrackedHazard& t);
        void spawnTrack(int i, const HazardCluster& cl);
        void updateTrack(int i, const HazardCluster& cl, float dtS);
    };

} // namespace assistivenav
