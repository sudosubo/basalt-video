#include "models/magi2/rope_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::magi2 {
namespace {

__device__ __forceinline__ int modality_of_row(int r, int num_mod, int s0, int s1) {
    if (num_mod <= 1) return 0;
    if (r < s0) return 0;
    if (r < s0 + s1) return 1;
    return 2;
}

__global__ void __launch_bounds__(256) rms_norm_bf16_kernel(
    const uint16_t* __restrict__ x, const float* __restrict__ w, int n_tokens, int dim,
    int num_mod, int s0, int s1, float eps, float* __restrict__ out) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const uint16_t* xr = x + static_cast<size_t>(r) * dim;
    float* yr = out + static_cast<size_t>(r) * dim;

    float ss = 0.0f;
    for (int i = tid * 2; i + 1 < dim; i += 512) {
        const float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + i));
        ss = fmaf(fv.x, fv.x, ss);
        ss = fmaf(fv.y, fv.y, ss);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float red[8];
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += red[i];
        s_inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    const int m = modality_of_row(r, num_mod, s0, s1);
    const float* wm = w ? (w + static_cast<size_t>(m) * dim) : nullptr;
    for (int i = tid * 2; i + 1 < dim; i += 512) {
        const float2 fv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xr + i));
        const float w0 = wm ? wm[i] : 1.0f;
        const float w1 = wm ? wm[i + 1] : 1.0f;
        yr[i] = fv.x * inv * w0;
        yr[i + 1] = fv.y * inv * w1;
    }
}

__global__ void __launch_bounds__(256) fourier_rope_kernel(
    const float* __restrict__ coords, int n_tokens, int rope_dim, bool multimodal, float* __restrict__ rope) {
    const int s = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (s >= n_tokens) return;
    const int stride = multimodal ? 10 : 9;
    const float* c = coords + static_cast<size_t>(s) * stride;
    const int first = multimodal ? 1 : 0;
    const int num_bands = rope_dim / 8; // 12 for rope_dim=96
    const int axes = multimodal ? 4 : 3;
    const int half = axes * num_bands;  // 64

    float pos[4];
    int p_idx = 0;
    if (multimodal) pos[p_idx++] = c[0];
    for (int a = 0; a < 3; ++a) {
        const float thw = c[first + a];
        const float sz = c[first + 3 + a];
        const float rf = c[first + 6 + a];
        const float sc = (rf == 1.0f && sz == 1.0f) ? 1.0f : (rf - 1.0f) / (sz - 1.0f);
        const float ctr = (a == 0) ? 0.0f : (sz - 1.0f) * 0.5f;
        pos[p_idx++] = (thw - ctr) * sc;
    }

    float* out = rope + static_cast<size_t>(s) * (2 * half);
    for (int a = 0; a < axes; ++a) {
        for (int b = 0; b < num_bands; ++b) {
            const float band = 1.0f / powf(10000.0f, static_cast<float>(b) / static_cast<float>(num_bands));
            const float ang = pos[a] * band;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            out[a * num_bands + b] = sn;
            out[half + a * num_bands + b] = cs;
        }
    }
}

// 1 block per token r (modality order): 64+8+8 = 80 heads (3 warps of 32 threads? Use 3*32=96 threads, 1 warp? No, 80 threads or 96 threads: 1 head per warp? Better: 128 threads, 1 thread per feature d for head h!)
// Let grid = (n_tokens), block = 128 threads (one per feature d in 0..127).
// Loop over Q heads (64) and KV heads (8): shared reduction across 128 threads for RMSNorm per head is trivial (4 warps)!
__global__ void __launch_bounds__(128) qkv_norm_rope_scatter_kernel(
    const float* __restrict__ qkv_mod, const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const float* __restrict__ rope, const int32_t* __restrict__ perm,
    int n_tokens, int n_hq, int n_hkv, int head_dim, int rope_dim, int num_mod, int s0, int s1, float eps,
    uint16_t* __restrict__ q_seq, uint16_t* __restrict__ k_seq, uint16_t* __restrict__ v_seq) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_tokens) return;
    const int d = static_cast<int>(threadIdx.x);
    const int seq = perm ? perm[r] : r;
    const int m = modality_of_row(r, num_mod, s0, s1);
    const int q_size = n_hq * head_dim;
    const int kv_size = n_hkv * head_dim;
    const int qkv_ld = q_size + 2 * kv_size;
    const float* row = qkv_mod + static_cast<size_t>(r) * qkv_ld;

    const float qw = q_norm_w[static_cast<size_t>(m) * head_dim + d];
    const float kw = k_norm_w[static_cast<size_t>(m) * head_dim + d];
    const int half = rope_dim / 2; // 48 for rope_dim=96; d >= rope_dim stays unrotated
    const float* rp = rope + static_cast<size_t>(seq) * rope_dim;
    const float sin_v = (d < half) ? rp[d] : ((d < rope_dim) ? rp[d - half] : 0.0f);
    const float cos_v = (d < half) ? rp[half + d] : ((d < rope_dim) ? rp[d] : 1.0f);

    __shared__ float s_buf[128];
    __shared__ float s_red[4];

    auto norm_and_rope = [&](const float* src, float w_d, uint16_t* dst) {
        const float x = src[d];
        s_buf[d] = x;
        float ss = x * x;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if ((d & 31) == 0) s_red[d >> 5] = ss;
        __syncthreads();
        __shared__ float inv;
        if (d == 0) inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(head_dim) + eps);
        __syncthreads();
        s_buf[d] = x * inv * w_d;
        __syncthreads();
        float y = s_buf[d];
        if (d < half) {
            y = s_buf[d] * cos_v - s_buf[d + half] * sin_v;
        } else if (d < rope_dim) {
            y = s_buf[d] * cos_v + s_buf[d - half] * sin_v;
        }
        dst[d] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
        __syncthreads();
    };

    for (int h = 0; h < n_hq; ++h) {
        norm_and_rope(row + h * head_dim, qw, q_seq + (static_cast<size_t>(seq) * n_hq + h) * head_dim);
    }
    for (int h = 0; h < n_hkv; ++h) {
        norm_and_rope(row + q_size + h * head_dim, kw, k_seq + (static_cast<size_t>(seq) * n_hkv + h) * head_dim);
        const float v = row[q_size + kv_size + h * head_dim + d];
        v_seq[(static_cast<size_t>(seq) * n_hkv + h) * head_dim + d] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
    }
}

__global__ void __launch_bounds__(256) attn_gate_gather_kernel(
    const uint16_t* __restrict__ attn_seq, const float* __restrict__ g_mod, const int32_t* __restrict__ perm,
    int n_tokens, int n_hq, int head_dim, float* __restrict__ out_mod) {
    const size_t total = static_cast<size_t>(n_tokens) * n_hq * head_dim;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int q_size = n_hq * head_dim;
    const int r = static_cast<int>(idx / q_size);
    const int rem = static_cast<int>(idx - static_cast<size_t>(r) * q_size);
    const int h = rem / head_dim;
    const int seq = perm ? perm[r] : r;
    const float val = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
        attn_seq + static_cast<size_t>(seq) * q_size + rem));
    const float gate = 1.0f / (1.0f + expf(-g_mod[static_cast<size_t>(r) * n_hq + h]));
    // Match magi2.py: (out[perm].float() * gate.float()).bfloat16()
    const __nv_bfloat16 bv = __float2bfloat16_rn(val * gate);
    out_mod[idx] = __bfloat162float(bv);
}

__global__ void __launch_bounds__(256) swiglu7_f32_kernel(
    const float* __restrict__ gu, int n_tokens, int ff, float* __restrict__ out) {
    const size_t total = static_cast<size_t>(n_tokens) * ff;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / ff);
    const int c = static_cast<int>(idx - static_cast<size_t>(r) * ff);
    const float g = fminf(gu[static_cast<size_t>(r) * 2 * ff + c], 7.0f);
    const float u = fminf(fmaxf(gu[static_cast<size_t>(r) * 2 * ff + ff + c], -7.0f), 7.0f);
    out[idx] = (g / (1.0f + expf(-1.702f * g))) * (u + 1.0f);
}

__global__ void __launch_bounds__(256) add_f32_to_bf16_kernel(
    const float* __restrict__ a, const float* __restrict__ b, int n, uint16_t* __restrict__ out) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (i < n) out[i] = __bfloat16_as_ushort(__float2bfloat16_rn(a[i] + b[i]));
}

__global__ void __launch_bounds__(256) add_f32_inplace_kernel(
    float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (i < n) dst[i] += src[i];
}

__global__ void __launch_bounds__(256) f32_to_bf16_kernel(
    const float* __restrict__ src, int n, uint16_t* __restrict__ dst) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (i < n) dst[i] = __bfloat16_as_ushort(__float2bfloat16_rn(src[i]));
}

__global__ void __launch_bounds__(256) bf16_to_f32_kernel(
    const uint16_t* __restrict__ src, int n, float* __restrict__ dst) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (i < n) dst[i] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&src[i]));
}

__global__ void __launch_bounds__(256) permute_rows_bf16_kernel(
    const uint16_t* __restrict__ src, const int32_t* __restrict__ idx, int n_tokens, int dim, uint16_t* __restrict__ dst) {
    const size_t total = static_cast<size_t>(n_tokens) * dim;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int r = static_cast<int>(i / dim);
    const int d = static_cast<int>(i - static_cast<size_t>(r) * dim);
    const int sr = idx ? idx[r] : r;
    dst[i] = src[static_cast<size_t>(sr) * dim + d];
}


__device__ __forceinline__ float decode_e2m1(uint8_t nibble) {
    constexpr float kTab[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kTab[nibble & 7u];
    return (nibble & 8u) ? -v : v;
}

__global__ void nvfp4_residual_kernel(const float* __restrict__ x, const uint8_t* __restrict__ codes,
                                      const uint8_t* __restrict__ scales, const float* __restrict__ gs,
                                      int n_tokens, int cols, float* __restrict__ x_res) {
    const int b_global = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    const int nb_row = cols / 16;
    const int total_groups = n_tokens * nb_row;
    if (b_global >= total_groups) return;
    const int r = b_global / nb_row;
    const int b = b_global % nb_row;
    const int ktiles = cols / 256;
    const int tile_base = (r / 256) * ktiles;
    const uint8_t sb = scales[(static_cast<size_t>(tile_base + b / 16) * 256 + (r % 256)) * 16 + (b & 15)];
    const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(sb), __NV_E4M3)));
    const float tot = sd * gs[r];
    const uint2 cw = *reinterpret_cast<const uint2*>(codes + static_cast<size_t>(r) * (cols / 2) + 8 * b);
    const uint32_t words[2] = {cw.x, cw.y};
    const size_t base_idx = static_cast<size_t>(r) * cols + static_cast<size_t>(b) * 16;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t byte_val = static_cast<uint8_t>((words[j >> 2] >> (8 * (j & 3))) & 0xFFu);
        const float q0 = decode_e2m1(byte_val & 0x0Fu) * tot;
        const float q1 = decode_e2m1(byte_val >> 4) * tot;
        x_res[base_idx + 2 * j] = x[base_idx + 2 * j] - q0;
        x_res[base_idx + 2 * j + 1] = x[base_idx + 2 * j + 1] - q1;
    }
}

}  // namespace


void nvfp4_residual_f32(const float* d_x_f32, const void* d_act, const float* d_gs,
                        int n_tokens, int cols, float* d_x_res_f32, void* stream) {
    if (n_tokens <= 0 || cols <= 0) return;
    const uint8_t* codes = static_cast<const uint8_t*>(d_act);
    const uint8_t* scales = codes + static_cast<size_t>(n_tokens) * static_cast<size_t>(cols / 2);
    const int total_groups = n_tokens * (cols / 16);
    constexpr int kBlock = 256;
    const int grid = (total_groups + kBlock - 1) / kBlock;
    nvfp4_residual_kernel<<<grid, kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        d_x_f32, codes, scales, d_gs, n_tokens, cols, d_x_res_f32);
}

void rms_norm_bf16_to_f32(const uint16_t* d_x, const float* d_w, int n_tokens, int dim,
                          int num_modality, int s0, int s1, int, float eps,
                          float* d_out_f32, void* stream) {
    if (n_tokens <= 0) return;
    rms_norm_bf16_kernel<<<static_cast<unsigned>(n_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_x, d_w, n_tokens, dim, num_modality, s0, s1, eps, d_out_f32);
}

void rms_norm_unscaled_bf16_to_f32(const uint16_t* d_x, int n_tokens, int dim, float eps,
                                   float* d_out_f32, void* stream) {
    rms_norm_bf16_to_f32(d_x, nullptr, n_tokens, dim, 1, n_tokens, 0, 0, eps, d_out_f32, stream);
}

void compute_fourier_rope(const float* d_coords, int n_tokens, int rope_dim, bool multimodal,
                          float* d_rope_f32, void* stream) {
    if (n_tokens <= 0) return;
    fourier_rope_kernel<<<static_cast<unsigned>((n_tokens + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_coords, n_tokens, rope_dim, multimodal, d_rope_f32);
}

void qkv_norm_rope_scatter(const float* d_qkv_mod_f32, const float* d_q_norm_w, const float* d_k_norm_w,
                           const float* d_rope_f32, const int32_t* d_perm,
                           int n_tokens, int n_hq, int n_hkv, int head_dim, int rope_dim,
                           int num_modality, int s0, int s1, int, float eps,
                           uint16_t* d_q_seq_bf16, uint16_t* d_k_seq_bf16, uint16_t* d_v_seq_bf16,
                           void* stream) {
    if (n_tokens <= 0) return;
    qkv_norm_rope_scatter_kernel<<<static_cast<unsigned>(n_tokens), static_cast<unsigned>(head_dim), 0,
                                   static_cast<cudaStream_t>(stream)>>>(
        d_qkv_mod_f32, d_q_norm_w, d_k_norm_w, d_rope_f32, d_perm,
        n_tokens, n_hq, n_hkv, head_dim, rope_dim, num_modality, s0, s1, eps,
        d_q_seq_bf16, d_k_seq_bf16, d_v_seq_bf16);
}

void attn_gate_gather_f32(const uint16_t* d_attn_seq_bf16, const float* d_g_mod_f32,
                          const int32_t* d_perm, int n_tokens, int n_hq, int head_dim,
                          float* d_out_mod_f32, void* stream) {
    const size_t total = static_cast<size_t>(n_tokens) * n_hq * head_dim;
    if (total == 0) return;
    attn_gate_gather_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_attn_seq_bf16, d_g_mod_f32, d_perm, n_tokens, n_hq, head_dim, d_out_mod_f32);
}

void swiglu7_f32(const float* d_gate_up_f32, int n_tokens, int ff, float* d_out_f32, void* stream) {
    const size_t total = static_cast<size_t>(n_tokens) * ff;
    if (total == 0) return;
    swiglu7_f32_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_gate_up_f32, n_tokens, ff, d_out_f32);
}

void add_f32_to_bf16(const float* d_a, const float* d_b, int n_elems, uint16_t* d_out_bf16, void* stream) {
    if (n_elems <= 0) return;
    add_f32_to_bf16_kernel<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_a, d_b, n_elems, d_out_bf16);
}

void add_f32_inplace(float* d_dst, const float* d_src, int n_elems, void* stream) {
    if (n_elems <= 0) return;
    add_f32_inplace_kernel<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_dst, d_src, n_elems);
}

void f32_to_bf16(const float* d_src, int n_elems, uint16_t* d_dst, void* stream) {
    if (n_elems <= 0) return;
    f32_to_bf16_kernel<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_src, n_elems, d_dst);
}

void bf16_to_f32(const uint16_t* d_src, int n_elems, float* d_dst, void* stream) {
    if (n_elems <= 0) return;
    bf16_to_f32_kernel<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_src, n_elems, d_dst);
}

void permute_rows_bf16(const uint16_t* d_src, const int32_t* d_idx, int n_tokens, int dim,
                       uint16_t* d_dst, void* stream) {
    const size_t total = static_cast<size_t>(n_tokens) * dim;
    if (total == 0) return;
    permute_rows_bf16_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_src, d_idx, n_tokens, dim, d_dst);
}


namespace {
__global__ void gather_rows_f32_kernel(const float* __restrict__ src, const int32_t* __restrict__ idx,
                                       int n_idx, int src_ld, int cols, float* __restrict__ dst) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_idx) * cols;
    if (tid >= total) return;
    const int i = static_cast<int>(tid / cols);
    const int c = static_cast<int>(tid % cols);
    dst[tid] = src[static_cast<size_t>(idx[i]) * src_ld + c];
}

__global__ void gather_rows_bf16_kernel(const uint16_t* __restrict__ src, const int32_t* __restrict__ idx,
                                        int n_idx, int cols, uint16_t* __restrict__ dst) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_idx) * cols;
    if (tid >= total) return;
    const int i = static_cast<int>(tid / cols);
    const int c = static_cast<int>(tid % cols);
    dst[tid] = src[static_cast<size_t>(idx[i]) * cols + c];
}

__global__ void scatter_f32_to_bf16_kernel(const float* __restrict__ src, const int32_t* __restrict__ idx,
                                           int n_idx, int cols, uint16_t* __restrict__ dst) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_idx) * cols;
    if (tid >= total) return;
    const int i = static_cast<int>(tid / cols);
    const int c = static_cast<int>(tid % cols);
    dst[static_cast<size_t>(idx[i]) * cols + c] = __bfloat16_as_ushort(__float2bfloat16_rn(src[tid]));
}

__global__ void scatter_rows_bf16_kernel(const uint16_t* __restrict__ src, const int32_t* __restrict__ idx,
                                         int n_idx, int cols, uint16_t* __restrict__ dst) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_idx) * cols;
    if (tid >= total) return;
    const int i = static_cast<int>(tid / cols);
    const int c = static_cast<int>(tid % cols);
    dst[static_cast<size_t>(idx[i]) * cols + c] = src[tid];
}

__global__ void scatter_rows_f32_kernel(const float* __restrict__ src, const int32_t* __restrict__ idx,
                                        int n_idx, int src_ld, int dst_ld, int cols, float* __restrict__ dst) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_idx) * cols;
    if (tid >= total) return;
    const int i = static_cast<int>(tid / cols);
    const int c = static_cast<int>(tid % cols);
    dst[static_cast<size_t>(idx[i]) * dst_ld + c] = src[static_cast<size_t>(i) * src_ld + c];
}

__global__ void overlay_time_bf16_kernel(const float* __restrict__ tm, int n_tokens, int time_dim,
                                         int width, uint16_t* __restrict__ dst) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_tokens) * time_dim;
    if (tid >= total) return;
    const int t = static_cast<int>(tid / time_dim);
    const int c = static_cast<int>(tid % time_dim);
    dst[static_cast<size_t>(t) * width + c] = __bfloat16_as_ushort(__float2bfloat16_rn(tm[tid]));
}
}  // namespace

void gather_rows_f32(const float* d_src, const int32_t* d_idx, int n_idx, int src_ld, int cols,
                     float* d_dst, void* stream) {
    if (n_idx <= 0 || cols <= 0) return;
    const size_t total = static_cast<size_t>(n_idx) * cols;
    gather_rows_f32_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_src, d_idx, n_idx, src_ld, cols, d_dst);
}
void gather_rows_bf16(const uint16_t* d_src, const int32_t* d_idx, int n_idx, int cols,
                      uint16_t* d_dst, void* stream) {
    if (n_idx <= 0 || cols <= 0) return;
    const size_t total = static_cast<size_t>(n_idx) * cols;
    gather_rows_bf16_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_src, d_idx, n_idx, cols, d_dst);
}
void scatter_f32_to_bf16(const float* d_src_f32, const int32_t* d_idx, int n_idx, int cols,
                         uint16_t* d_dst_bf16, void* stream) {
    if (n_idx <= 0 || cols <= 0) return;
    const size_t total = static_cast<size_t>(n_idx) * cols;
    scatter_f32_to_bf16_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_src_f32, d_idx, n_idx, cols, d_dst_bf16);
}
void scatter_rows_bf16(const uint16_t* d_src_bf16, const int32_t* d_idx, int n_idx, int cols,
                       uint16_t* d_dst_bf16, void* stream) {
    if (n_idx <= 0 || cols <= 0) return;
    const size_t total = static_cast<size_t>(n_idx) * cols;
    scatter_rows_bf16_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_src_bf16, d_idx, n_idx, cols, d_dst_bf16);
}
void scatter_rows_f32(const float* d_src_f32, const int32_t* d_idx, int n_idx, int src_ld, int dst_ld, int cols,
                      float* d_dst_f32, void* stream) {
    if (n_idx <= 0 || cols <= 0) return;
    const size_t total = static_cast<size_t>(n_idx) * cols;
    scatter_rows_f32_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_src_f32, d_idx, n_idx, src_ld, dst_ld, cols, d_dst_f32);
}
void overlay_time_bf16(const float* d_time_f32, int n_tokens, int time_dim, int width,
                       uint16_t* d_dst_bf16, void* stream) {
    if (n_tokens <= 0 || time_dim <= 0) return;
    const size_t total = static_cast<size_t>(n_tokens) * time_dim;
    overlay_time_bf16_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_time_f32, n_tokens, time_dim, width, d_dst_bf16);
}


namespace {
__global__ void sub_bf16_kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
                                size_t n, uint16_t* __restrict__ out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float fa = __bfloat162float(__nv_bfloat16(__nv_bfloat16_raw{a[i]}));
    const float fb = __bfloat162float(__nv_bfloat16(__nv_bfloat16_raw{b[i]}));
    out[i] = __bfloat16_as_ushort(__float2bfloat16_rn(fa - fb));
}

__global__ void add_bf16_inplace_kernel(uint16_t* __restrict__ dst, const uint16_t* __restrict__ delta, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float fd = __bfloat162float(__nv_bfloat16(__nv_bfloat16_raw{dst[i]}));
    const float fl = __bfloat162float(__nv_bfloat16(__nv_bfloat16_raw{delta[i]}));
    dst[i] = __bfloat16_as_ushort(__float2bfloat16_rn(fd + fl));
}

__global__ void l1_diff_seg_kernel(const uint16_t* __restrict__ cur, const uint16_t* __restrict__ prev,
                                     int r0, int r1, int row_elems, double* __restrict__ out_pair) {
    __shared__ double s_d[8];
    __shared__ double s_p[8];
    const int tid = static_cast<int>(threadIdx.x);
    double ld = 0.0, lp = 0.0;
    const size_t start = static_cast<size_t>(r0) * row_elems;
    const size_t end = static_cast<size_t>(r1) * row_elems;
    for (size_t i = start + static_cast<size_t>(blockIdx.x) * blockDim.x + tid; i < end;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const double fc = __bfloat162float(__nv_bfloat16(__nv_bfloat16_raw{cur[i]}));
        const double fp = __bfloat162float(__nv_bfloat16(__nv_bfloat16_raw{prev[i]}));
        ld += fabs(fc - fp);
        lp += fabs(fp);
    }
    for (int off = 16; off > 0; off >>= 1) {
        ld += __shfl_xor_sync(0xffffffffu, ld, off);
        lp += __shfl_xor_sync(0xffffffffu, lp, off);
    }
    if ((tid & 31) == 0) { s_d[tid >> 5] = ld; s_p[tid >> 5] = lp; }
    __syncthreads();
    if (tid == 0) {
        double sd = 0.0, sp = 0.0;
        for (int w = 0; w < 8; ++w) { sd += s_d[w]; sp += s_p[w]; }
        atomicAdd(&out_pair[0], sd);
        atomicAdd(&out_pair[1], sp);
    }
}
}  // namespace

void sub_bf16(const uint16_t* d_a, const uint16_t* d_b, size_t n_elems, uint16_t* d_out, void* stream) {
    if (n_elems == 0) return;
    sub_bf16_kernel<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_a, d_b, n_elems, d_out);
}
void add_bf16_inplace(uint16_t* d_dst, const uint16_t* d_delta, size_t n_elems, void* stream) {
    if (n_elems == 0) return;
    add_bf16_inplace_kernel<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        d_dst, d_delta, n_elems);
}
void l1_diff_bf16_segments(const uint16_t* d_cur, const uint16_t* d_prev,
                           int s0, int s1, int row_elems, double* h_stats_4, void* stream) {
    double* d_pair = nullptr;
    cudaMalloc(&d_pair, 4 * sizeof(double));
    cudaMemsetAsync(d_pair, 0, 4 * sizeof(double), static_cast<cudaStream_t>(stream));
    if (s0 > 0) {
        l1_diff_seg_kernel<<<128, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            d_cur, d_prev, 0, s0, row_elems, d_pair);
    }
    if (s1 > 0) {
        l1_diff_seg_kernel<<<64, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            d_cur, d_prev, s0, s0 + s1, row_elems, d_pair + 2);
    }
    cudaMemcpyAsync(h_stats_4, d_pair, 4 * sizeof(double), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream));
    cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    cudaFree(d_pair);
}

}  // namespace basalt::models::magi2
