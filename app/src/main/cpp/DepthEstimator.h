#pragma once

#include "FlowTypes.h"
#include "onnxruntime_cxx_api.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <cstdint>
#include <string>
#include <vector>
#include <memory>

namespace assistivenav {

class DepthEstimator {
public:
    // modelPath: absolute path to the .onnx file on device storage.
    // The model MUST be exported with static input shape [1, 3, 518, 518].
    explicit DepthEstimator(const std::string& modelPath);
    ~DepthEstimator() = default;

    DepthEstimator(const DepthEstimator&) = delete;
    DepthEstimator& operator=(const DepthEstimator&) = delete;

    // Run depth inference on a single Y-plane camera frame.
    // Returns a DepthResult with the normalized [0,1] depth map.
    // NOT thread-safe — must be called from a single thread (the depth thread).
    DepthResult estimateDepth(const uint8_t* yPlane, int frameW, int frameH,
                              int rowStride, int64_t timestampNs);

    // Whether the model loaded successfully.
    bool isReady() const;

private:
    static constexpr int kInputW = 518;
    static constexpr int kInputH = 518;
    static constexpr int kInputPixels = kInputW * kInputH; // 268,324
    static constexpr int kInputTensorSize = 3 * kInputPixels; // 804,972

    // ImageNet normalization constants
    static constexpr float kMeanR = 0.485f;
    static constexpr float kMeanG = 0.456f;
    static constexpr float kMeanB = 0.406f;
    static constexpr float kStdR = 0.229f;
    static constexpr float kStdG = 0.224f;
    static constexpr float kStdB = 0.225f;

    bool mReady = false;

    // ONNX Runtime objects
    Ort::Env mEnv;
    std::unique_ptr<Ort::Session> mSession;
    Ort::MemoryInfo mMemInfo;

    // Pre-allocated buffers (constructor-reserved, no hot-path allocation)
    cv::Mat mGrayResized;          // 518×518 grayscale
    cv::Mat mRgbResized;           // 518×518 RGB
    std::vector<float> mInputTensor;  // [3 * 518 * 518] NCHW float32
    std::vector<float> mOutputBuffer; // [518 * 518] model output

    // ORT input/output names (owned strings)
    std::vector<const char*> mInputNames;
    std::vector<const char*> mOutputNames;

    // Preprocessing: Y-plane → NCHW float32 tensor
    void preprocess(const uint8_t* yPlane, int frameW, int frameH, int rowStride);

    // Post-processing: raw model output → normalized [0,1] depth map
    DepthResult postprocess(int64_t timestampNs) const;
};

} // namespace assistivenav
