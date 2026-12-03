#pragma once

#include "DepthTypes.h"

#include <AL/al.h>
#include <AL/alc.h>
#include <AL/alext.h>

#include <array>
#include <cstdint>

#ifndef AL_SOURCE_SPATIALIZE_SOFT
#define AL_SOURCE_SPATIALIZE_SOFT 0x1214
#endif

namespace assistivenav {

    // AudioEngine
    //
    // One looping noise source per tracker slot, placed at the hazard's real
    // direction so HRTF supplies azimuth and elevation. Loudness is NOT left to
    // OpenAL's distance model (AL_NONE): gain, pitch and pulse rate are all
    // derived from the metric range so the mapping is deterministic and capped
    // for hearing safety.
    //
    //   gain   <- hazard threat (proximity x walking-corridor weight x TTC)
    //   pitch  <- proximity
    //   pulse  <- proximity (parking-sensor style); walls pulse far less so a
    //             continuous hiss reads as "wall" and a beeping one as "pole/object"
    //
    // The listener is fixed at the origin facing -Z: the sound field is
    // chest-relative, matching a chest-mounted camera.
    //
    // Fail-safe: if tracking is not valid every source fades to silence.

    class AudioEngine {
    public:
        AudioEngine();
        ~AudioEngine();

        AudioEngine(const AudioEngine&)            = delete;
        AudioEngine& operator=(const AudioEngine&) = delete;

        /** Update all sources from the tracker output. dtS is the time since the
         *  previous call (drives the pulse phase). Must not allocate heap memory
         *  (called from the GL/camera thread). */
        void updateFromHazards(const HazardFrame& frame, bool trackingOk, float dtS);

        bool isReady() const { return mReady; }

    private:
        ALCdevice*  mDevice;
        ALCcontext* mContext;
        ALuint      mNoiseBuffer;

        static constexpr int kNumSources = kMaxHazards;
        std::array<ALuint, kNumSources> mSources;
        std::array<float,  kNumSources> mSmoothedGain;
        std::array<float,  kNumSources> mSmoothedPitch;
        std::array<float,  kNumSources> mPhase;
        std::array<std::array<float, 3>, kNumSources> mPos;
        std::array<bool,   kNumSources> mWasAudible;

        bool mReady;
        int  mDiagFrames;

        // AL coordinate system: +Y = up, -Z = forward, listener at origin.
        static constexpr float kSourceRadius     = 1.5f;
        // Ears sit roughly this far above a chest-mounted camera.
        static constexpr float kEarAboveCameraM  = 0.30f;

        // Hearing safety: per-source and summed gain are capped so overlapping
        // hazards cannot add up to a painful level.
        static constexpr float kMasterGain       = 0.50f;
        static constexpr float kMaxSourceGain    = 0.45f;
        static constexpr float kMaxTotalGain     = 0.80f;

        static constexpr float kAttackAlpha      = 0.35f;
        static constexpr float kReleaseAlpha     = 0.15f;
        static constexpr float kPosAlpha         = 0.40f;

        static constexpr float kPitchFar         = 0.80f;
        static constexpr float kPitchNear        = 1.50f;
        static constexpr float kPitchAlpha       = 0.15f;

        static constexpr float kRateFarHz        = 1.5f;
        static constexpr float kRateNearHz       = 5.0f;
        static constexpr float kPulseDepth       = 0.65f;
        static constexpr float kWallPulseDepth   = 0.15f;

        static constexpr int   kSampleRate  = 48000;
        static constexpr int   kNoiseFrames = 48000;
        static constexpr float kHpAlpha     = 0.9715f;

        void initOpenAL();
        void generateNoiseBuffer();
        void initSources();
        void shutdownOpenAL();
    };

} // namespace assistivenav
