#include "HazardTracker.h"
#include <algorithm>
#include <cmath>

namespace assistivenav {

    void HazardTracker::reset() {
        mTracks.fill(TrackedHazard{});
        mRefRangeM.fill(0.0f);
        mRefAgeS.fill(0.0f);
        mPrevTimestampNs = 0;
    }

    float HazardTracker::proximityOf(const float rangeM) {
        return std::clamp((kAlertRangeM - rangeM) / (kAlertRangeM - kCriticalRangeM), 0.0f, 1.0f);
    }

    float HazardTracker::threatOf(const TrackedHazard& t) {
        const float side = std::abs(t.lateralM);
        float corridor = 1.0f;
        if (side > kCorridorHalfM) {
            const float f = (side - kCorridorHalfM) / (kSideFullM - kCorridorHalfM);
            corridor = std::clamp(1.0f - (1.0f - kSideWeight) * f, kSideWeight, 1.0f);
        }
        float urgency = t.proximity;
        if (t.ttcS > 0.0f && t.ttcS < kTtcHorizonS)
            urgency += kTtcBoost * (1.0f - t.ttcS / kTtcHorizonS);
        return std::clamp(urgency * corridor, 0.0f, 1.0f);
    }

    void HazardTracker::spawnTrack(const int i, const HazardCluster& cl) {
        TrackedHazard& t = mTracks[i];
        t = TrackedHazard{};
        t.lateralM = cl.lateralM;
        t.forwardM = cl.forwardM;
        t.heightM  = cl.heightM;
        t.rangeM   = cl.nearestM;
        t.spanM    = cl.spanM;
        t.topM     = cl.topM;
        t.kind     = cl.kind;
        t.age      = 1;
        t.active   = true;
        mRefRangeM[i] = cl.nearestM;
        mRefAgeS[i]   = 0.0f;
    }

    void HazardTracker::updateTrack(const int i, const HazardCluster& cl, const float dtS) {
        TrackedHazard& t = mTracks[i];
        t.lateralM = kAlphaPos * cl.lateralM + (1.0f - kAlphaPos) * t.lateralM;
        t.forwardM = kAlphaPos * cl.forwardM + (1.0f - kAlphaPos) * t.forwardM;
        t.heightM  = kAlphaPos * cl.heightM  + (1.0f - kAlphaPos) * t.heightM;
        t.rangeM   = kAlphaRange * cl.nearestM + (1.0f - kAlphaRange) * t.rangeM;
        t.spanM    = cl.spanM;
        t.topM     = cl.topM;
        t.kind     = cl.kind;
        t.missedFrames = 0;
        ++t.age;

        mRefAgeS[i] += dtS;
        if (mRefAgeS[i] >= kSpeedWindowS) {
            const float inst = (mRefRangeM[i] - t.rangeM) / mRefAgeS[i];
            t.closingSpeedMps = kAlphaSpeed * inst + (1.0f - kAlphaSpeed) * t.closingSpeedMps;
            mRefRangeM[i] = t.rangeM;
            mRefAgeS[i]   = 0.0f;
        }
        t.ttcS = (t.closingSpeedMps > kMinClosingMps) ? t.rangeM / t.closingSpeedMps : 0.0f;
    }

    HazardFrame HazardTracker::update(const ClusterFrame& in, const int64_t timestampNs) {
        float dtS = kDefaultDtS;
        if (mPrevTimestampNs != 0)
            dtS = std::clamp(static_cast<float>(timestampNs - mPrevTimestampNs) * 1e-9f, 0.005f, 0.25f);
        mPrevTimestampNs = timestampNs;

        bool matched[kMaxHazards] = {};

        for (int c = 0; c < in.count; ++c) {
            const HazardCluster& cl = in.clusters[c];

            int   best  = -1;
            float bestD = kMatchRadiusM;
            for (int i = 0; i < kMaxHazards; ++i) {
                if (!mTracks[i].active || matched[i]) continue;
                const float d = std::hypot(cl.lateralM - mTracks[i].lateralM,
                                           cl.forwardM - mTracks[i].forwardM);
                if (d < bestD) { bestD = d; best = i; }
            }
            if (best >= 0) {
                updateTrack(best, cl, dtS);
                matched[best] = true;
                continue;
            }

            int slot = -1;
            for (int i = 0; i < kMaxHazards; ++i) {
                if (!mTracks[i].active) { slot = i; break; }
            }
            if (slot < 0) {
                float farthest = -1.0f;
                for (int i = 0; i < kMaxHazards; ++i) {
                    if (!matched[i] && mTracks[i].rangeM > farthest) {
                        farthest = mTracks[i].rangeM;
                        slot = i;
                    }
                }
                if (slot < 0 || cl.nearestM > farthest - kReplaceMarginM) continue;
            }
            spawnTrack(slot, cl);
            matched[slot] = true;
        }

        for (int i = 0; i < kMaxHazards; ++i) {
            if (!mTracks[i].active || matched[i]) continue;
            if (++mTracks[i].missedFrames > kMaxMissedFrames) mTracks[i] = TrackedHazard{};
        }

        HazardFrame frame{};
        frame.timestampNs = timestampNs;
        float nearestCorridor = 0.0f;

        for (int i = 0; i < kMaxHazards; ++i) {
            TrackedHazard& t = mTracks[i];
            if (!t.active) continue;

            const float fade = 1.0f - static_cast<float>(t.missedFrames) /
                                      static_cast<float>(kMaxMissedFrames + 1);
            t.proximity = proximityOf(t.rangeM);
            t.threat    = threatOf(t) * fade;
            t.audible   = t.age >= kMinAgeFrames && t.threat > kMinAudibleThreat;
            frame.hazards[i] = t;

            if (!t.audible) continue;
            ++frame.activeCount;
            if (std::abs(t.lateralM) <= kCorridorHalfM &&
                (nearestCorridor == 0.0f || t.rangeM < nearestCorridor))
                nearestCorridor = t.rangeM;
        }
        frame.nearestCorridorM = nearestCorridor;
        return frame;
    }

} // namespace assistivenav
