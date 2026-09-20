#include "DepthEstimator.h"
#include "nnapi_provider_factory.h"
#include <android/log.h>
#include <algorithm>
#include <stdexcept>
#include <cmath>

#define LOG_TAG "DepthEstimator"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace assistivenav {

DepthEstimator::DepthEstimator(const std::string& modelPath)
    : mEnv(ORT_LOGGING_LEVEL_WARNING, "DepthAnythingV2"),
      mMemInfo(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    
    // Pre-allocate buffers
    mGrayResized = cv::Mat(kInputH, kInputW, CV_8UC1);
    mRgbResized = cv::Mat(kInputH, kInputW, CV_8UC3);
    mInputTensor.resize(kInputTensorSize);
    mOutputBuffer.resize(kInputPixels);

    mInputNames = {"image"};
    mOutputNames = {"depth"};

    try {
        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        // Try enabling NNAPI (with FP16 flag: bit 0x001)
        uint32_t nnapiFlags = 1; // NNAPI_FLAG_USE_FP16
        OrtStatus* nnapiStatus = OrtSessionOptionsAppendExecutionProvider_Nnapi(opts, nnapiFlags);
        if (nnapiStatus != nullptr) {
            LOGI("NNAPI unavailable (%s). Falling back to CPU.",
                 Ort::GetApi().GetErrorMessage(nnapiStatus));
            Ort::GetApi().ReleaseStatus(nnapiStatus);
        } else {
            LOGI("NNAPI execution provider appended successfully.");
        }

        mSession = std::make_unique<Ort::Session>(mEnv, modelPath.c_str(), opts);
        mReady = true;
        LOGI("Depth model loaded successfully from %s", modelPath.c_str());
    } catch (const Ort::Exception& e) {
        LOGE("ONNX Runtime error loading depth model: %s", e.what());
        mReady = false;
    }
}

bool DepthEstimator::isReady() const {
    return mReady;
}

void DepthEstimator::preprocess(const uint8_t* yPlane, int frameW, int frameH, int rowStride) {
    // 1. Wrap Y-plane
    cv::Mat yMat(frameH, frameW, CV_8UC1, const_cast<uint8_t*>(yPlane), rowStride);

    // 2. Resize to 518x518
    cv::resize(yMat, mGrayResized, cv::Size(kInputW, kInputH), 0, 0, cv::INTER_LINEAR);

    // 3. Convert to RGB (replicates Y to 3 channels)
    cv::cvtColor(mGrayResized, mRgbResized, cv::COLOR_GRAY2RGB);

    // 4. Pack into NCHW float32 with ImageNet normalization
    const float kInvStdR = 1.0f / kStdR;
    const float kInvStdG = 1.0f / kStdG;
    const float kInvStdB = 1.0f / kStdB;

    float* rChannel = mInputTensor.data();
    float* gChannel = rChannel + kInputPixels;
    float* bChannel = gChannel + kInputPixels;

    const uint8_t* rgbData = mRgbResized.ptr<uint8_t>(0);
    for (int i = 0; i < kInputPixels; ++i) {
        const float r = rgbData[i * 3 + 0] / 255.0f;
        const float g = rgbData[i * 3 + 1] / 255.0f;
        const float b = rgbData[i * 3 + 2] / 255.0f;

        rChannel[i] = (r - kMeanR) * kInvStdR;
        gChannel[i] = (g - kMeanG) * kInvStdG;
        bChannel[i] = (b - kMeanB) * kInvStdB;
    }
}

DepthResult DepthEstimator::estimateDepth(const uint8_t* yPlane, int frameW, int frameH,
                                          int rowStride, int64_t timestampNs) {
    if (!mReady || !mSession) {
        LOGE("Cannot estimate depth: model not ready");
        return DepthResult{{}, 0, 0, timestampNs, false};
    }

    try {
        preprocess(yPlane, frameW, frameH, rowStride);

        const int64_t inputShape[] = {1, 3, kInputH, kInputW};
        Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
            mMemInfo, mInputTensor.data(), mInputTensor.size(),
            inputShape, 4);

        const int64_t outputShape[] = {1, kInputH, kInputW};
        Ort::Value outputTensor = Ort::Value::CreateTensor<float>(
            mMemInfo, mOutputBuffer.data(), mOutputBuffer.size(),
            outputShape, 3);

        mSession->Run(Ort::RunOptions{nullptr}, 
                      mInputNames.data(), &inputTensor, 1,
                      mOutputNames.data(), &outputTensor, 1);

        return postprocess(timestampNs);
    } catch (const Ort::Exception& e) {
        LOGE("ONNX Runtime error during inference: %s", e.what());
        return DepthResult{{}, 0, 0, timestampNs, false};
    }
}

DepthResult DepthEstimator::postprocess(int64_t timestampNs) const {
    float minVal = mOutputBuffer[0];
    float maxVal = mOutputBuffer[0];

    for (int i = 1; i < kInputPixels; ++i) {
        const float val = mOutputBuffer[i];
        if (val < minVal) minVal = val;
        if (val > maxVal) maxVal = val;
    }

    std::vector<float> depthMap(kInputPixels, 0.0f);
    const float range = maxVal - minVal;

    if (range < 1e-6f) {
        // Uniform depth, return all zeros
        return DepthResult{std::move(depthMap), kInputW, kInputH, timestampNs, true};
    }

    const float invRange = 1.0f / range;
    for (int i = 0; i < kInputPixels; ++i) {
        depthMap[i] = (mOutputBuffer[i] - minVal) * invRange;
    }

    return DepthResult{std::move(depthMap), kInputW, kInputH, timestampNs, true};
}

} // namespace assistivenav
