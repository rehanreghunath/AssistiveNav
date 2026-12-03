#include "AudioEngine.h"
#include <android/log.h>
#include <algorithm>
#include <cmath>
#include <random>

#define LOG_TAG "AudioEngine"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace assistivenav {

    AudioEngine::AudioEngine()
            : mDevice(nullptr), mContext(nullptr), mNoiseBuffer(0),
              mSources{}, mSmoothedGain{}, mSmoothedPitch{}, mPhase{}, mPos{}, mWasAudible{},
              mReady(false), mDiagFrames(0)
    {
        for (float& p : mSmoothedPitch) p = 1.0f;
        initOpenAL();
        if (mReady) { generateNoiseBuffer(); initSources(); }
    }

    AudioEngine::~AudioEngine() { shutdownOpenAL(); }

    void AudioEngine::initOpenAL() {
        setenv("ALSOFT_ANDROID_STREAM_TYPE", "3", 1);

        mDevice = alcOpenDevice(nullptr);
        if (!mDevice) { LOGE("alcOpenDevice failed (0x%x)", alcGetError(nullptr)); return; }

        if (alcIsExtensionPresent(mDevice, "ALC_SOFT_HRTF")) {
            const ALCint attrs[] = { ALC_HRTF_SOFT, ALC_TRUE, ALC_FREQUENCY, kSampleRate, 0 };
            mContext = alcCreateContext(mDevice, attrs);
            LOGI("HRTF context requested at %d Hz", kSampleRate);
        } else {
            const ALCint attrs[] = { ALC_FREQUENCY, kSampleRate, 0 };
            mContext = alcCreateContext(mDevice, attrs);
            LOGI("ALC_SOFT_HRTF unavailable — stereo panning only");
        }

        if (!mContext) {
            LOGE("alcCreateContext failed (0x%x)", alcGetError(mDevice));
            alcCloseDevice(mDevice); mDevice = nullptr; return;
        }

        if (alcMakeContextCurrent(mContext) == ALC_FALSE) {
            LOGE("alcMakeContextCurrent failed");
            alcDestroyContext(mContext); alcCloseDevice(mDevice);
            mContext = nullptr; mDevice = nullptr; return;
        }

        ALCint hrtfStatus = 0;
        alcGetIntegerv(mDevice, ALC_HRTF_STATUS_SOFT, 1, &hrtfStatus);
        LOGI("HRTF status: %d (%s)", hrtfStatus, hrtfStatus == 1 ? "ENABLED" : "NOT ENABLED");

        const ALfloat orientation[6] = { 0.0f, 0.0f, -1.0f, 0.0f, 1.0f, 0.0f };
        alListener3f(AL_POSITION,    0.0f, 0.0f, 0.0f);
        alListener3f(AL_VELOCITY,    0.0f, 0.0f, 0.0f);
        alListenerfv(AL_ORIENTATION, orientation);
        alListenerf (AL_GAIN,        1.0f);
        alDistanceModel(AL_NONE);

        mReady = true;
        LOGI("AudioEngine ready");
    }

    void AudioEngine::generateNoiseBuffer() {
        std::vector<int16_t> samples(kNoiseFrames);
        std::mt19937 rng(0xA55174u);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        float prevX = 0.0f, prevY = 0.0f;
        for (int n = 0; n < kNoiseFrames; ++n) {
            const float x = dist(rng);
            const float y = kHpAlpha * (prevY + x - prevX);
            prevX = x; prevY = y;
            samples[n] = static_cast<int16_t>(std::clamp(y, -1.0f, 1.0f) * 32767.0f);
        }
        alGenBuffers(1, &mNoiseBuffer);
        alBufferData(mNoiseBuffer, AL_FORMAT_MONO16, samples.data(),
                     static_cast<ALsizei>(samples.size() * sizeof(int16_t)), kSampleRate);
        const ALenum err = alGetError();
        if (err != AL_NO_ERROR) LOGE("alBufferData: 0x%x", err);
        else LOGI("Noise buffer OK (%d frames @ %d Hz)", kNoiseFrames, kSampleRate);
    }

    //  initSources
    //
    //  All sources start at gain=0 to eliminate per-detection startup latency.

    void AudioEngine::initSources() {
        alGenSources(kNumSources, mSources.data());
        const ALboolean hasSpatialise = alIsExtensionPresent("AL_SOFT_source_spatialize");

        for (int i = 0; i < kNumSources; ++i) {
            const ALuint src = mSources[i];
            alSourcei (src, AL_BUFFER,         static_cast<ALint>(mNoiseBuffer));
            alSourcei (src, AL_LOOPING,        AL_TRUE);
            alSourcef (src, AL_GAIN,           0.0f);
            alSourcef (src, AL_PITCH,          1.0f);
            alSourcef (src, AL_ROLLOFF_FACTOR, 0.0f);
            alSource3f(src, AL_POSITION,       0.0f, 0.0f, -kSourceRadius);
            alSource3f(src, AL_VELOCITY,       0.0f, 0.0f, 0.0f);
            if (hasSpatialise) alSourcei(src, AL_SOURCE_SPATIALIZE_SOFT, AL_TRUE);
            mSmoothedGain[i]  = 0.0f;
            mSmoothedPitch[i] = 1.0f;
            mPhase[i]         = 0.0f;
            mPos[i]           = { 0.0f, 0.0f, -kSourceRadius };
            mWasAudible[i]    = false;
        }

        alSourcePlayv(kNumSources, mSources.data());
        const ALenum err = alGetError();
        if (err != AL_NO_ERROR) LOGE("Source init: 0x%x", err);
        else LOGI("%d sources started silent", kNumSources);
    }

    //  updateFromHazards
    //
    //  POSITION: the hazard's metric (lateral, height, -forward) direction
    //  scaled to kSourceRadius. Direction only: loudness is set separately.
    //  On first becoming audible the position snaps instead of gliding from a
    //  stale value, which would sweep the sound across the head.
    //
    //  PULSE: gain is multiplied by a raised-cosine envelope whose rate rises
    //  with proximity. It is applied after the gain EMA so the envelope does not
    //  feed back into the smoothing state.
    //
    //  PITCH: only written while audible so a stale value cannot pop on re-entry.

    void AudioEngine::updateFromHazards(const HazardFrame& frame, const bool trackingOk,
                                        const float dtS) {
        if (!mReady) return;

        float outGain[kNumSources] = {};
        float totalGain = 0.0f;

        for (int s = 0; s < kNumSources; ++s) {
            const ALuint src = mSources[s];
            const TrackedHazard& hz = frame.hazards[s];
            const bool audible = trackingOk && hz.active && hz.audible;

            const float target = audible
                                 ? std::min(hz.threat * kMasterGain, kMaxSourceGain) : 0.0f;
            const float a = (target > mSmoothedGain[s]) ? kAttackAlpha : kReleaseAlpha;
            mSmoothedGain[s] += a * (target - mSmoothedGain[s]);

            float envelope = 1.0f;
            if (audible) {
                const float dx = hz.lateralM;
                const float dy = hz.heightM + kEarAboveCameraM;
                const float dz = -hz.forwardM;
                const float len = std::max(std::sqrt(dx * dx + dy * dy + dz * dz), 0.1f);
                const float k = kSourceRadius / len;
                const float tx = dx * k, ty = dy * k, tz = dz * k;

                if (!mWasAudible[s]) {
                    mPos[s] = { tx, ty, tz };
                } else {
                    mPos[s][0] += kPosAlpha * (tx - mPos[s][0]);
                    mPos[s][1] += kPosAlpha * (ty - mPos[s][1]);
                    mPos[s][2] += kPosAlpha * (tz - mPos[s][2]);
                }
                alSource3f(src, AL_POSITION, mPos[s][0], mPos[s][1], mPos[s][2]);

                const float rate  = kRateFarHz + hz.proximity * (kRateNearHz - kRateFarHz);
                const float depth = (hz.kind == HazardKind::Wall) ? kWallPulseDepth : kPulseDepth;
                mPhase[s] += 6.2831853f * rate * dtS;
                if (mPhase[s] > 6.2831853f) mPhase[s] -= 6.2831853f;
                envelope = 1.0f - depth * 0.5f * (1.0f - std::cos(mPhase[s]));

                if (mSmoothedGain[s] > 0.01f) {
                    const float targetPitch = kPitchFar + hz.proximity * (kPitchNear - kPitchFar);
                    mSmoothedPitch[s] += kPitchAlpha * (targetPitch - mSmoothedPitch[s]);
                    alSourcef(src, AL_PITCH, mSmoothedPitch[s]);
                }
            }
            mWasAudible[s] = audible;

            outGain[s] = mSmoothedGain[s] * envelope;
            totalGain += outGain[s];
        }

        const float limiter = (totalGain > kMaxTotalGain) ? kMaxTotalGain / totalGain : 1.0f;
        for (int s = 0; s < kNumSources; ++s)
            alSourcef(mSources[s], AL_GAIN, outGain[s] * limiter);

        if (++mDiagFrames >= 90) {
            mDiagFrames = 0;
            LOGI("Hazard audio | active=%d tracking=%d | g=%.2f %.2f %.2f %.2f",
                 frame.activeCount, trackingOk ? 1 : 0,
                 mSmoothedGain[0], mSmoothedGain[1], mSmoothedGain[2], mSmoothedGain[3]);
            const ALenum alErr = alGetError();
            if (alErr != AL_NO_ERROR) LOGE("OpenAL error: 0x%x", alErr);
        }
    }

    void AudioEngine::shutdownOpenAL() {
        if (!mReady) return;
        mReady = false;
        alSourceStopv(kNumSources, mSources.data());
        alDeleteSources(kNumSources, mSources.data());
        if (mNoiseBuffer) { alDeleteBuffers(1, &mNoiseBuffer); mNoiseBuffer = 0; }
        alcMakeContextCurrent(nullptr);
        if (mContext) { alcDestroyContext(mContext); mContext = nullptr; }
        if (mDevice)  { alcCloseDevice(mDevice);     mDevice  = nullptr; }
        LOGI("AudioEngine shut down");
    }

} // namespace assistivenav
