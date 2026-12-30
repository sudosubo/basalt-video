#include "models/magi2/gqa_sink_attn.hpp"

#include "basalt/log.hpp"
#include <string>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace basalt::models::magi2 {
namespace {

constexpr int kHeadDim = 128;
constexpr int kBq = 16;
constexpr int kBk = 64;
constexpr int kSmemStride = 136; // 128 + 8 BF16 padding (272B, 16B aligned, avoids bank conflicts)
constexpr int kMaxWarps = 8;

__device__ __forceinline__ uint32_t pack_bf16x2(float f0, float f1) {
    __nv_bfloat162 b = __floats2bfloat162_rn(f0, f1);
    uint32_t u = 0;
    std::memcpy(&u, &b, sizeof(u));
    return u;
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float d[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

__global__ void flash_gqa_sink_kernel(
    const uint16_t* __restrict__ q_ptr,
    const uint16_t* __restrict__ k_ptr,
    const uint16_t* __restrict__ v_ptr,
    const float* __restrict__ sinks_ptr,
    const ClipSpan* __restrict__ spans,
    int single_valid_tokens,
    int total_tokens,
    int n_hq,
    int n_hkv,
    uint16_t* __restrict__ out_ptr) {
    const int clip_idx = static_cast<int>(blockIdx.z);
    const ClipSpan span = spans ? spans[clip_idx] : ClipSpan{0, single_valid_tokens, total_tokens};

    const int q_base = span.start + static_cast<int>(blockIdx.x) * kBq;
    if (q_base >= span.end) return;

    const int gqa_ratio = n_hq / n_hkv;
    const int hkv = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;

    const int hq = hkv * gqa_ratio + warp_id;
    const bool warp_active = (warp_id < gqa_ratio) && (hq < n_hq);

    const int q_row0 = q_base + group_id;
    const int q_row1 = q_base + group_id + 8;

    // Fast path for padding queries or empty valid region: zero out and exit.
    if (q_base >= span.valid_end || span.start >= span.valid_end) {
        if (warp_active) {
            const int d0 = tid_in_group * 2;
            for (int dt = 0; dt < 16; ++dt) {
                const int d = dt * 8 + d0;
                if (q_row0 < span.end) {
                    const size_t off0 = (static_cast<size_t>(q_row0) * n_hq + hq) * kHeadDim + d;
                    *reinterpret_cast<uint32_t*>(&out_ptr[off0]) = 0u;
                }
                if (q_row1 < span.end) {
                    const size_t off1 = (static_cast<size_t>(q_row1) * n_hq + hq) * kHeadDim + d;
                    *reinterpret_cast<uint32_t*>(&out_ptr[off1]) = 0u;
                }
            }
        }
        return;
    }

    __shared__ __align__(16) uint16_t s_k[kBk * kSmemStride];
    __shared__ __align__(16) uint16_t s_v[kBk * kSmemStride];

    // Load Q [16, 128] into warp registers in mma.m16n8k16 A-fragment layout.
    uint32_t q_frag[8][4];
    if (warp_active) {
        const size_t row_stride_q = static_cast<size_t>(n_hq) * kHeadDim;
        const uint16_t* q_r0 = q_ptr + static_cast<size_t>(q_row0) * row_stride_q + hq * kHeadDim;
        const uint16_t* q_r1 = q_ptr + static_cast<size_t>(q_row1) * row_stride_q + hq * kHeadDim;
        const bool valid0 = (q_row0 < span.valid_end);
        const bool valid1 = (q_row1 < span.valid_end);
#pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            const int c0 = kd * 16 + tid_in_group * 2;
            const int c1 = c0 + 8;
            q_frag[kd][0] = valid0 ? *reinterpret_cast<const uint32_t*>(q_r0 + c0) : 0u;
            q_frag[kd][1] = valid1 ? *reinterpret_cast<const uint32_t*>(q_r1 + c0) : 0u;
            q_frag[kd][2] = valid0 ? *reinterpret_cast<const uint32_t*>(q_r0 + c1) : 0u;
            q_frag[kd][3] = valid1 ? *reinterpret_cast<const uint32_t*>(q_r1 + c1) : 0u;
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }

    float m0 = -1e38f;
    float m1 = -1e38f;
    float l0 = 0.0f;
    float l1 = 0.0f;

    // 1 / sqrt(128) * log2(e)
    constexpr float kScaleLog2 = 0.08838834764831844f * 1.4426950408889634f;
    const size_t row_stride_kv = static_cast<size_t>(n_hkv) * kHeadDim;

    for (int k_start = span.start; k_start < span.valid_end; k_start += kBk) {
        const int k_valid = min(kBk, span.valid_end - k_start);

        // Collaborative 256-thread vectorized load of K[64, 128] and V[64, 128] into shared memory.
        const int vec_col = (tid & 15) * 8;
        const int r0 = tid >> 4;
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int kr = r0 + iter * 16;
            uint4 kv_val{0, 0, 0, 0};
            uint4 vv_val{0, 0, 0, 0};
            if (kr < k_valid) {
                const size_t kv_off = static_cast<size_t>(k_start + kr) * row_stride_kv +
                                      static_cast<size_t>(hkv) * kHeadDim + vec_col;
                kv_val = *reinterpret_cast<const uint4*>(k_ptr + kv_off);
                vv_val = *reinterpret_cast<const uint4*>(v_ptr + kv_off);
            }
            *reinterpret_cast<uint4*>(&s_k[kr * kSmemStride + vec_col]) = kv_val;
            *reinterpret_cast<uint4*>(&s_v[kr * kSmemStride + vec_col]) = vv_val;
        }
        __syncthreads();

        if (warp_active) {
            // 1. S = Q @ K^T [16, 64]
            float s_acc[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_acc[nt][0] = 0.0f;
                s_acc[nt][1] = 0.0f;
                s_acc[nt][2] = 0.0f;
                s_acc[nt][3] = 0.0f;
            }
#pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                const int d0 = kd * 16 + tid_in_group * 2;
                const int d1 = d0 + 8;
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int kr = nt * 8 + group_id;
                    uint32_t b_frag[2];
                    b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_k[kr * kSmemStride + d0]);
                    b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_k[kr * kSmemStride + d1]);
                    mma_m16n8k16_bf16_f32(s_acc[nt], q_frag[kd], b_frag);
                }
            }

            // 2. Online softmax in log2 domain
            float rmax0 = -1e38f;
            float rmax1 = -1e38f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + tid_in_group * 2;
                const int c1 = c0 + 1;
                const float v0 = (c0 < k_valid) ? (s_acc[nt][0] * kScaleLog2) : -1e38f;
                const float v1 = (c1 < k_valid) ? (s_acc[nt][1] * kScaleLog2) : -1e38f;
                const float v2 = (c0 < k_valid) ? (s_acc[nt][2] * kScaleLog2) : -1e38f;
                const float v3 = (c1 < k_valid) ? (s_acc[nt][3] * kScaleLog2) : -1e38f;
                s_acc[nt][0] = v0;
                s_acc[nt][1] = v1;
                s_acc[nt][2] = v2;
                s_acc[nt][3] = v3;
                rmax0 = fmaxf(rmax0, fmaxf(v0, v1));
                rmax1 = fmaxf(rmax1, fmaxf(v2, v3));
            }
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffff, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffff, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffff, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffff, rmax1, 2));

            const float m0_new = fmaxf(m0, rmax0);
            const float m1_new = fmaxf(m1, rmax1);
            const float alpha0 = (m0 < -1e30f) ? 0.0f : exp2f(m0 - m0_new);
            const float alpha1 = (m1 < -1e30f) ? 0.0f : exp2f(m1 - m1_new);

#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

            float rsum0 = 0.0f;
            float rsum1 = 0.0f;
            uint32_t p_frag[4][4];
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int nt0 = kt * 2;
                const int nt1 = kt * 2 + 1;
                const int c00 = nt0 * 8 + tid_in_group * 2;
                const int c01 = c00 + 1;
                const int c10 = nt1 * 8 + tid_in_group * 2;
                const int c11 = c10 + 1;
                const float p00 = (c00 < k_valid) ? exp2f(s_acc[nt0][0] - m0_new) : 0.0f;
                const float p01 = (c01 < k_valid) ? exp2f(s_acc[nt0][1] - m0_new) : 0.0f;
                const float p02 = (c00 < k_valid) ? exp2f(s_acc[nt0][2] - m1_new) : 0.0f;
                const float p03 = (c01 < k_valid) ? exp2f(s_acc[nt0][3] - m1_new) : 0.0f;
                const float p10 = (c10 < k_valid) ? exp2f(s_acc[nt1][0] - m0_new) : 0.0f;
                const float p11 = (c11 < k_valid) ? exp2f(s_acc[nt1][1] - m0_new) : 0.0f;
                const float p12 = (c10 < k_valid) ? exp2f(s_acc[nt1][2] - m1_new) : 0.0f;
                const float p13 = (c11 < k_valid) ? exp2f(s_acc[nt1][3] - m1_new) : 0.0f;
                rsum0 += (p00 + p01 + p10 + p11);
                rsum1 += (p02 + p03 + p12 + p13);
                p_frag[kt][0] = pack_bf16x2(p00, p01);
                p_frag[kt][1] = pack_bf16x2(p02, p03);
                p_frag[kt][2] = pack_bf16x2(p10, p11);
                p_frag[kt][3] = pack_bf16x2(p12, p13);
            }
            rsum0 += __shfl_xor_sync(0xffffffff, rsum0, 1);
            rsum0 += __shfl_xor_sync(0xffffffff, rsum0, 2);
            rsum1 += __shfl_xor_sync(0xffffffff, rsum1, 1);
            rsum1 += __shfl_xor_sync(0xffffffff, rsum1, 2);

            l0 = l0 * alpha0 + rsum0;
            l1 = l1 * alpha1 + rsum1;
            m0 = m0_new;
            m1 = m1_new;

            // 3. O += P @ V [16, 64] @ [64, 128]
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                if (kt * 16 >= k_valid) break;
                const int k0 = kt * 16 + tid_in_group * 2;
                const int k1 = k0 + 8;
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d_col = dt * 8 + group_id;
                    uint32_t b_frag[2];
                    b_frag[0] = static_cast<uint32_t>(s_v[k0 * kSmemStride + d_col]) |
                                (static_cast<uint32_t>(s_v[(k0 + 1) * kSmemStride + d_col]) << 16);
                    b_frag[1] = static_cast<uint32_t>(s_v[k1 * kSmemStride + d_col]) |
                                (static_cast<uint32_t>(s_v[(k1 + 1) * kSmemStride + d_col]) << 16);
                    mma_m16n8k16_bf16_f32(o_acc[dt], p_frag[kt], b_frag);
                }
            }
        }
        __syncthreads();
    }

    if (!warp_active) return;

    constexpr float kLn2 = 0.6931471805599453f;
    const float sink = sinks_ptr ? sinks_ptr[hq] : -1e30f;
    const float lse0 = (m0 + log2f(fmaxf(l0, 1e-38f))) * kLn2;
    const float lse1 = (m1 + log2f(fmaxf(l1, 1e-38f))) * kLn2;
    const float gate0 = sinks_ptr ? (1.0f / (1.0f + expf(-(lse0 - sink)))) : 1.0f;
    const float gate1 = sinks_ptr ? (1.0f / (1.0f + expf(-(lse1 - sink)))) : 1.0f;
    const float scale0 = (l0 > 0.0f && q_row0 < span.valid_end) ? (gate0 / l0) : 0.0f;
    const float scale1 = (l1 > 0.0f && q_row1 < span.valid_end) ? (gate1 / l1) : 0.0f;

    const size_t row_stride_out = static_cast<size_t>(n_hq) * kHeadDim;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int d = dt * 8 + tid_in_group * 2;
        if (q_row0 < span.end) {
            const uint32_t v0 = pack_bf16x2(o_acc[dt][0] * scale0, o_acc[dt][1] * scale0);
            *reinterpret_cast<uint32_t*>(&out_ptr[static_cast<size_t>(q_row0) * row_stride_out + hq * kHeadDim + d]) = v0;
        }
        if (q_row1 < span.end) {
            const uint32_t v1 = pack_bf16x2(o_acc[dt][2] * scale1, o_acc[dt][3] * scale1);
            *reinterpret_cast<uint32_t*>(&out_ptr[static_cast<size_t>(q_row1) * row_stride_out + hq * kHeadDim + d]) = v1;
        }
    }
}


__global__ void add_bias_f32_kernel(float* __restrict__ y, const float* __restrict__ bias, int M, int N) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * N;
    if (idx < total) {
        y[idx] += bias[idx % static_cast<size_t>(N)];
    }
}

}  // namespace


void add_bias_f32(float* d_y, const float* d_bias, int M, int N, void* stream) {
    if (!d_y || !d_bias || M <= 0 || N <= 0) return;
    const size_t total = static_cast<size_t>(M) * N;
    constexpr int kBlock = 256;
    const int grid = static_cast<int>((total + kBlock - 1) / kBlock);
    add_bias_f32_kernel<<<grid, kBlock, 0, static_cast<cudaStream_t>(stream)>>>(d_y, d_bias, M, N);
}

void flash_gqa_sink_bf16(const uint16_t* d_q_bf16, const uint16_t* d_k_bf16, const uint16_t* d_v_bf16,
                         const float* d_sinks_f32, const ClipSpan* d_spans, int n_clips,
                         int max_clip_len, int single_valid_tokens, int total_tokens,
                         int n_hq, int n_hkv, int head_dim, uint16_t* d_out_bf16, void* stream) {
    if (total_tokens <= 0 || n_clips <= 0 || max_clip_len <= 0) return;
    if (head_dim != kHeadDim || n_hkv <= 0 || n_hq % n_hkv != 0 || (n_hq / n_hkv) > kMaxWarps) {
        basalt::log::error("magi2", "flash_gqa_sink_bf16 unsupported dims");
        std::abort();
    }
    const dim3 block(32 * kMaxWarps);
    const dim3 grid((max_clip_len + kBq - 1) / kBq, n_hkv, n_clips);
    flash_gqa_sink_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        d_q_bf16, d_k_bf16, d_v_bf16, d_sinks_f32, d_spans,
        single_valid_tokens, total_tokens, n_hq, n_hkv, d_out_bf16);
}

}  // namespace basalt::models::magi2
