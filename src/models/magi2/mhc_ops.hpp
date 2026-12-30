#pragma once

#include <cstdint>

namespace basalt::models::magi2 {

/// Compute unscaled RMSNorm over [S, 4 * hidden] BF16 streams into FP32 [S, 4 * hidden].
void mhc_rms_norm_f32(const uint16_t* d_streams_bf16, int n_tokens, int hidden, float eps,
                      float* d_normed_f32, void* stream);

/// Given linear logits h [S, 24] (FP32) + bias [24] (FP32), compute 20-iter Sinkhorn h_res [S, 16] (BF16),
/// h_post [S, 4] (BF16), and collapsed branch input inp [S, hidden] (BF16) from streams [S, 4, hidden] (BF16).
void mhc_sinkhorn_pre_bf16(const float* d_logits_f32, const float* d_bias_f32,
                           const uint16_t* d_streams_bf16, int n_tokens, int hidden,
                           uint16_t* d_h_post_bf16, uint16_t* d_h_res_bf16, uint16_t* d_inp_bf16,
                           void* stream);

/// Update 4-stream residual in place (or out): s_out = h_res @ s + h_post * branch_out (BF16).
void mhc_post_bf16(const uint16_t* d_streams_in, const uint16_t* d_branch_out,
                   const uint16_t* d_h_post, const uint16_t* d_h_res,
                   int n_tokens, int hidden, uint16_t* d_streams_out, void* stream);

}  // namespace basalt::models::magi2
