#pragma once

#include <cstdint>

namespace basalt::models::magi2 {

/// RMSNorm over BF16 [n_tokens, dim] -> FP32 [n_tokens, dim], supporting 1 or 3 modalities.
/// `d_sizes` is optional device [3] (or host-passed s0, s1, s2). When num_modality == 1, s0 = n_tokens.
void rms_norm_bf16_to_f32(const uint16_t* d_x, const float* d_w, int n_tokens, int dim,
                          int num_modality, int s0, int s1, int s2, float eps,
                          float* d_out_f32, void* stream);

/// Unscaled RMSNorm over BF16 [n_tokens, dim] -> FP32 [n_tokens, dim] (for PostAdapter).
void rms_norm_unscaled_bf16_to_f32(const uint16_t* d_x, int n_tokens, int dim, float eps,
                                   float* d_out_f32, void* stream);

/// Compute FourierRoPE [L, rope_dim] (FP32) from multimodal 4-axis coords [L, 10] (FP32).
void compute_fourier_rope(const float* d_coords, int n_tokens, int rope_dim, bool multimodal,
                          float* d_rope_f32, void* stream);

/// Apply per-modality q_norm + perm scatter + Fourier RoPE on QKV [S, 10240] (FP32)
/// -> sequence-ordered Q [S, 64, 128] BF16, K [S, 8, 128] BF16, V [S, 8, 128] BF16.
void qkv_norm_rope_scatter(const float* d_qkv_mod_f32, const float* d_q_norm_w, const float* d_k_norm_w,
                           const float* d_rope_f32, const int32_t* d_perm,
                           int n_tokens, int n_hq, int n_hkv, int head_dim, int rope_dim,
                           int num_modality, int s0, int s1, int s2, float eps,
                           uint16_t* d_q_seq_bf16, uint16_t* d_k_seq_bf16, uint16_t* d_v_seq_bf16,
                           void* stream);

/// Permute attention output [S, 64, 128] BF16 by perm -> modality order, apply sigmoid(g [S, 64]) gate,
/// and write [S, 8192] FP32 (ready for fp4_dense::quantize).
void attn_gate_gather_f32(const uint16_t* d_attn_seq_bf16, const float* d_g_mod_f32,
                          const int32_t* d_perm, int n_tokens, int n_hq, int head_dim,
                          float* d_out_mod_f32, void* stream);

/// Clamped SwiGLU7 over [S, 2 * ff] FP32 -> [S, ff] FP32.
void swiglu7_f32(const float* d_gate_up_f32, int n_tokens, int ff, float* d_out_f32, void* stream);

/// Add two FP32 [S, dim] buffers -> BF16 [S, dim] (or FP32 add).
void add_f32_to_bf16(const float* d_a, const float* d_b, int n_elems, uint16_t* d_out_bf16, void* stream);
void add_f32_inplace(float* d_dst, const float* d_src, int n_elems, void* stream);
void f32_to_bf16(const float* d_src, int n_elems, uint16_t* d_dst, void* stream);
void bf16_to_f32(const uint16_t* d_src, int n_elems, float* d_dst, void* stream);
void permute_rows_bf16(const uint16_t* d_src, const int32_t* d_idx, int n_tokens, int dim,
                       uint16_t* d_dst, void* stream);

/// Subtract dequantized NVFP4 activation (fp4_dense format) from x_f32 into x_res_f32 for 2-term W4A8.
void nvfp4_residual_f32(const float* d_x_f32, const void* d_act, const float* d_gs,
                        int n_tokens, int cols, float* d_x_res_f32, void* stream);


/// Gather rows by index: dst[i, 0..cols) = src[idx[i], 0..cols).
void gather_rows_f32(const float* d_src, const int32_t* d_idx, int n_idx, int src_ld, int cols,
                     float* d_dst, void* stream);
void gather_rows_bf16(const uint16_t* d_src, const int32_t* d_idx, int n_idx, int cols,
                      uint16_t* d_dst, void* stream);
/// Scatter FP32 or BF16 rows by index: dst[idx[i], 0..cols) = src[i, 0..cols).
void scatter_f32_to_bf16(const float* d_src_f32, const int32_t* d_idx, int n_idx, int cols,
                         uint16_t* d_dst_bf16, void* stream);
void scatter_rows_bf16(const uint16_t* d_src_bf16, const int32_t* d_idx, int n_idx, int cols,
                       uint16_t* d_dst_bf16, void* stream);
void scatter_rows_f32(const float* d_src_f32, const int32_t* d_idx, int n_idx, int src_ld, int dst_ld, int cols,
                      float* d_dst_f32, void* stream);
/// Write FP32 time_features [n_tokens, time_dim] into first `time_dim` BF16 channels of [n_tokens, width].
void overlay_time_bf16(const float* d_time_f32, int n_tokens, int time_dim, int width,
                       uint16_t* d_dst_bf16, void* stream);


/// Compute BF16 diff (dst = a - b) and add (dst += delta) in-place, plus per-modality L1 delta stats.
void sub_bf16(const uint16_t* d_a, const uint16_t* d_b, size_t n_elems, uint16_t* d_out, void* stream);
void add_bf16_inplace(uint16_t* d_dst, const uint16_t* d_delta, size_t n_elems, void* stream);
void l1_diff_bf16_segments(const uint16_t* d_cur, const uint16_t* d_prev,
                           int s0, int s1, int row_elems, double* h_stats_4, void* stream);

}  // namespace basalt::models::magi2
