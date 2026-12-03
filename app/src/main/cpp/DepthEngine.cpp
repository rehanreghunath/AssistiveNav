#include "DepthEngine.h"
#include <android/log.h>
#include <algorithm>
#include <cmath>
#include <cstring>

#define LOG_TAG "DepthEngine"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace assistivenav {

    DepthEngine::DepthEngine()
            : mW(0), mH(0), mFloorHeightM(kDefaultFloorM), mFloorLocked(false),
              mFloorJumpFrames(0), mHeadX(0.0f), mHeadZ(-1.0f), mSparseFrames(0),
              mPtFwd{}, mPtLat{}, mPtH{}, mLabel{}, mGrid{}, mVisited{}, mStack{}, mComp{}
    {
        LOGI("Created, grid %dx%d @ %.2f m", kGridCols, kGridRows, kCellM);
    }

    void DepthEngine::trackSparsity(const float validFraction, DepthStats& stats) {
        stats.validFraction = validFraction;
        if (validFraction < kSparseFraction) ++mSparseFrames;
        else                                 mSparseFrames = 0;
        stats.depthSparse = mSparseFrames >= kSparseFrameLimit;
    }

    void DepthEngine::updateFloor(const int* hist, const int total) {
        if (total < kMinFloorPoints) return;

        int bestSum = 0;
        int bestBin = -1;
        for (int b = 0; b < kFloorBins; ++b) {
            const int lo = std::max(b - 1, 0);
            const int hi = std::min(b + 1, kFloorBins - 1);
            int sum = 0;
            for (int k = lo; k <= hi; ++k) sum += hist[k];
            if (sum > bestSum) { bestSum = sum; bestBin = b; }
        }
        if (bestBin < 0 || bestSum < kMinFloorPoints ||
            static_cast<float>(bestSum) < kMinFloorPeakFrac * static_cast<float>(total)) return;

        const int lo = std::max(bestBin - 1, 0);
        const int hi = std::min(bestBin + 1, kFloorBins - 1);
        float num = 0.0f;
        for (int k = lo; k <= hi; ++k)
            num += static_cast<float>(hist[k]) * (kFloorMinH + (static_cast<float>(k) + 0.5f) * kFloorBinM);
        const float level = num / static_cast<float>(bestSum);

        if (!mFloorLocked) {
            mFloorHeightM = level;
            mFloorLocked  = true;
            return;
        }
        // A sudden jump is accepted only if it persists, so one large flat
        // surface (a table top) cannot yank the floor level for a frame.
        if (std::abs(level - mFloorHeightM) > kFloorJumpM) {
            if (++mFloorJumpFrames < kFloorJumpFrames) return;
            mFloorHeightM    = level;
            mFloorJumpFrames = 0;
            return;
        }
        mFloorJumpFrames = 0;
        mFloorHeightM += kFloorAlpha * (level - mFloorHeightM);
    }

    void DepthEngine::process(const DepthImage& img, const CameraGeometry& cam,
                              ClusterFrame& out, DepthStats& stats) {
        out.count = 0;
        stats = DepthStats{};
        stats.floorHeightM = mFloorHeightM;

        const int w = img.width;
        const int h = img.height;
        if (img.depth == nullptr || w <= 0 || h <= 0 || w * h > kMaxPixels) {
            if (img.depth != nullptr) LOGE("Unsupported depth size %dx%d", w, h);
            mW = 0;
            mH = 0;
            trackSparsity(0.0f, stats);
            return;
        }
        mW = w;
        mH = h;

        const float sx = static_cast<float>(w) / cam.imageWidth;
        const float sy = static_cast<float>(h) / cam.imageHeight;
        const float invFx = 1.0f / (cam.fx * sx);
        const float invFy = 1.0f / (cam.fy * sy);
        const float cx = cam.cx * sx;
        const float cy = cam.cy * sy;

        const float* m = cam.camToWorld;

        const float hx   = -m[8];
        const float hz   = -m[10];
        const float hLen = std::sqrt(hx * hx + hz * hz);
        if (hLen > kMinHeadingLen) {
            mHeadX = hx / hLen;
            mHeadZ = hz / hLen;
        }
        const float rightX = -mHeadZ;
        const float rightZ =  mHeadX;

        int hist[kFloorBins] = {};
        int histTotal  = 0;
        int validCount = 0;

        for (int y = 0; y < h; ++y) {
            const uint8_t* dRow = img.depth + static_cast<size_t>(y) * img.depthStrideBytes;
            const uint8_t* cRow = img.conf ? img.conf + static_cast<size_t>(y) * img.confStrideBytes
                                           : nullptr;
            for (int x = 0; x < w; ++x) {
                const int idx = y * w + x;
                mLabel[idx] = kLabelInvalid;

                uint16_t mm;
                std::memcpy(&mm, dRow + 2 * x, sizeof(mm));
                if (mm == 0) continue;
                if (cRow && cRow[x] < kMinConfidence) continue;

                const float z = static_cast<float>(mm) * 0.001f;
                if (z < kMinDepthM || z > kMaxDepthM) continue;
                ++validCount;

                const float X = (static_cast<float>(x) + 0.5f - cx) * invFx * z;
                const float Y = (static_cast<float>(y) + 0.5f - cy) * invFy * z;

                const float wx = m[0] * X - m[4] * Y - m[8]  * z;
                const float wy = m[1] * X - m[5] * Y - m[9]  * z;
                const float wz = m[2] * X - m[6] * Y - m[10] * z;

                const float fwd = wx * mHeadX + wz * mHeadZ;
                mPtFwd[idx] = fwd;
                mPtLat[idx] = wx * rightX + wz * rightZ;
                mPtH[idx]   = wy;
                mLabel[idx] = kLabelPending;

                if (wy > kFloorMinH && wy < kFloorMaxH && fwd > 0.4f && fwd < kFloorMaxFwdM) {
                    int bin = static_cast<int>((wy - kFloorMinH) / kFloorBinM);
                    bin = std::clamp(bin, 0, kFloorBins - 1);
                    ++hist[bin];
                    ++histTotal;
                }
            }
        }

        updateFloor(hist, histTotal);
        stats.floorHeightM = mFloorHeightM;
        trackSparsity(static_cast<float>(validCount) / static_cast<float>(w * h), stats);

        mGrid.fill(Cell{});
        const int n = w * h;
        for (int idx = 0; idx < n; ++idx) {
            if (mLabel[idx] != kLabelPending) continue;

            const float fwd   = mPtFwd[idx];
            const float lat   = mPtLat[idx];
            const float hA    = mPtH[idx] - mFloorHeightM;
            const float range = std::sqrt(fwd * fwd + lat * lat);

            if (hA < kObstacleMinH + kHeightSlackPerM * range) { mLabel[idx] = kLabelFloor;    continue; }
            if (hA > kObstacleMaxH)                            { mLabel[idx] = kLabelOverhead; continue; }

            mLabel[idx] = kLabelObstacle;
            ++stats.obstaclePoints;

            const float gxF = lat + kGridHalfWidthM;
            if (gxF < 0.0f || fwd < 0.0f) continue;
            const int gx = static_cast<int>(gxF / kCellM);
            const int gz = static_cast<int>(fwd / kCellM);
            if (gx >= kGridCols || gz >= kGridRows) continue;

            Cell& c = mGrid[gz * kGridCols + gx];
            ++c.count;
            c.sumLat += lat;
            c.sumFwd += fwd;
            c.sumH   += mPtH[idx];
            c.minRange = std::min(c.minRange, range);
            c.minHA    = std::min(c.minHA, hA);
            c.maxHA    = std::max(c.maxHA, hA);
        }

        buildClusters(out);
    }

    void DepthEngine::buildClusters(ClusterFrame& out) {
        mVisited.fill(0);

        for (int seed = 0; seed < kGridCells; ++seed) {
            if (mVisited[seed] || mGrid[seed].count < kMinCellPoints) continue;

            int top = 0;
            int compN = 0;
            mStack[top++] = seed;
            mVisited[seed] = 1;

            while (top > 0) {
                const int cur = mStack[--top];
                mComp[compN++] = cur;
                const int gz = cur / kGridCols;
                const int gx = cur % kGridCols;
                for (int dz = -1; dz <= 1; ++dz) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dz == 0) continue;
                        const int nz = gz + dz;
                        const int nx = gx + dx;
                        if (nz < 0 || nz >= kGridRows || nx < 0 || nx >= kGridCols) continue;
                        const int nb = nz * kGridCols + nx;
                        if (!mVisited[nb] && mGrid[nb].count >= kMinCellPoints) {
                            mVisited[nb] = 1;
                            mStack[top++] = nb;
                        }
                    }
                }
            }

            float nearest = 1e9f;
            float topHA   = -1e9f;
            int   points  = 0;
            int   minGx = kGridCols, maxGx = -1, minGz = kGridRows, maxGz = -1;
            for (int k = 0; k < compN; ++k) {
                const Cell& c = mGrid[mComp[k]];
                const int gz = mComp[k] / kGridCols;
                const int gx = mComp[k] % kGridCols;
                nearest = std::min(nearest, c.minRange);
                topHA   = std::max(topHA, c.maxHA);
                points += c.count;
                minGx = std::min(minGx, gx); maxGx = std::max(maxGx, gx);
                minGz = std::min(minGz, gz); maxGz = std::max(maxGz, gz);
            }
            if (points < kMinClusterPoints || topHA < kMinTopM) continue;

            float sumLat = 0.0f, sumFwd = 0.0f, sumH = 0.0f;
            int   bandN  = 0;
            for (int k = 0; k < compN; ++k) {
                const Cell& c = mGrid[mComp[k]];
                if (c.minRange > nearest + kBandM) continue;
                sumLat += c.sumLat;
                sumFwd += c.sumFwd;
                sumH   += c.sumH;
                bandN  += c.count;
            }
            if (bandN == 0) continue;
            const float invN = 1.0f / static_cast<float>(bandN);

            HazardCluster cl{};
            cl.lateralM = sumLat * invN;
            cl.forwardM = sumFwd * invN;
            cl.heightM  = sumH * invN;
            cl.nearestM = nearest;
            cl.topM     = topHA;
            cl.spanM    = static_cast<float>(std::max(maxGx - minGx + 1, maxGz - minGz + 1)) * kCellM;

            if (cl.spanM >= kWallMinSpanM && cl.topM >= kWallMinTopM)       cl.kind = HazardKind::Wall;
            else if (cl.spanM <= kPoleMaxSpanM && cl.topM >= kPoleMinTopM) cl.kind = HazardKind::Pole;
            else                                                            cl.kind = HazardKind::Object;

            if (out.count < kMaxClusters) {
                out.clusters[out.count++] = cl;
            } else {
                int far = 0;
                for (int i = 1; i < kMaxClusters; ++i)
                    if (out.clusters[i].nearestM > out.clusters[far].nearestM) far = i;
                if (cl.nearestM < out.clusters[far].nearestM) out.clusters[far] = cl;
            }
        }

        for (int i = 1; i < out.count; ++i) {
            const HazardCluster key = out.clusters[i];
            int j = i - 1;
            while (j >= 0 && out.clusters[j].nearestM > key.nearestM) {
                out.clusters[j + 1] = out.clusters[j];
                --j;
            }
            out.clusters[j + 1] = key;
        }
    }

    bool DepthEngine::renderDebugRgba(uint8_t* dst, const int64_t capacityBytes,
                                      const int rotationDegrees) const {
        if (!dst || mW <= 0) return false;
        const int w = mW;
        const int h = mH;
        if (capacityBytes < static_cast<int64_t>(w) * h * 4) return false;

        const bool swapped = (rotationDegrees == 90 || rotationDegrees == 270);
        const int  dw      = swapped ? h : w;

        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const int idx = y * w + x;

                int ox, oy;
                switch (rotationDegrees) {
                    case 90:  ox = h - 1 - y; oy = x;         break;
                    case 180: ox = w - 1 - x; oy = h - 1 - y; break;
                    case 270: ox = y;         oy = w - 1 - x; break;
                    default:  ox = x;         oy = y;         break;
                }

                float r = 0.0f, g = 0.0f, b = 0.0f;
                switch (mLabel[idx]) {
                    case kLabelFloor:    r = 20.0f; g = 70.0f; b = 70.0f; break;
                    case kLabelOverhead: r = 70.0f; g = 70.0f; b = 70.0f; break;
                    case kLabelObstacle: {
                        const float t = std::clamp(mPtFwd[idx] / kMaxDepthM, 0.0f, 1.0f);
                        r = 255.0f * (1.0f - t) + 80.0f  * t;
                        g = 40.0f  * (1.0f - t) + 255.0f * t;
                        b = 40.0f  * (1.0f - t) + 80.0f  * t;
                        break;
                    }
                    default: break;
                }

                uint8_t* p = dst + (static_cast<size_t>(oy) * dw + ox) * 4;
                p[0] = static_cast<uint8_t>(r);
                p[1] = static_cast<uint8_t>(g);
                p[2] = static_cast<uint8_t>(b);
                p[3] = 255;
            }
        }
        return true;
    }

} // namespace assistivenav
