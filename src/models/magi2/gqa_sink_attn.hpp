#pragma once

#include <cstdint>

namespace basalt::models::magi2 {

struct ClipSpan {
    int start = 0;      ///< Inclusive start token index in packed [total_tokens, ...] tensor.
    int valid_end = 0;  ///< Exclusive end of valid (unpadded) tokens for this clip.
    int end = 0;        ///< Exclusive end of clip in packed tensor (valid_end .. end are zeroed).
};

/// Memory-efficient Flash GQA (n_hq=64, n_hkv=8, head_dim=128) with learned per-head attention sinks.
/// Q is [total_tokens, n_hq, head_dim] BF16, K/V are [total_tokens, n_hkv, head_dim] BF16,
/// d_sinks_f32 is [n_hq] FP32, out is [total_tokens, n_hq, head_dim] BF16.
/// If d_spans is nullptr, treats the entire sequence as 1 clip: [0, single_valid_tokens, total_tokens].
void flash_gqa_sink_bf16(const uint16_t* d_q_bf16, const uint16_t* d_k_bf16, const uint16_t* d_v_bf16,
                         const float* d_sinks_f32, const ClipSpan* d_spans, int n_clips,
                         int max_clip_len, int single_valid_tokens, int total_tokens,
                         int n_hq, int n_hkv, int head_dim, uint16_t* d_out_bf16, void* stream);

}  // namespace basalt::models::magi2
