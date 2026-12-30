#pragma once

#include <cstdint>

namespace basalt::models::magi2 {

inline constexpr const char* kArch = "magi2";
inline constexpr int kNumLayers = 40;
inline constexpr int kHiddenSize = 6144;
inline constexpr int kHeadDim = 128;
inline constexpr int kNumHeadsQ = 64;
inline constexpr int kNumHeadsKV = 8;
inline constexpr int kRopeDim = kHiddenSize / kNumHeadsQ; // 96 (matches FourierRope(hidden_size // num_heads_q))
inline constexpr int kNumStreams = 4;
inline constexpr int kIntermediateSize = 16384;
inline constexpr int kSplitMergeSize = 8192;
inline constexpr int kMoeHeads = 16;
inline constexpr int kMoeExpertsPerHead = 256;
inline constexpr int kMoeTopK = 8;
inline constexpr float kRouteScale = 5.16f;
inline constexpr int kMoeHeadDim = 512;
inline constexpr int kMoeExpertFf = 2048;
inline constexpr float kSwiglu7Limit = 7.0f;
inline constexpr float kSwiglu7Alpha = 1.702f;

}  // namespace basalt::models::magi2
