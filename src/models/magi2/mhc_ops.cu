#include "models/magi2/mhc_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::magi2 {
namespace {

constexpr int kMhcThreads = 256;
constexpr int kSinkhornIters = 20;
constexpr float kSinkhornEps = 1e-12f;

// 1 block per token over flat = 4 * hidden (24576)
__global__ void __launch_bounds__(kMhcThreads) mhc_rms_norm_kernel(
    const uint16_t* __restrict__ in_bf16, int flat, float eps, float* __restrict__ out_f32) {
    const int s = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const uint16_t* row = in_bf16 + static_cast<size_t>(s) * flat;
    float* dst = out_f32 + static_cast<size_t>(s) * flat;

    float ss = 0.0f;
    for (int i = tid * 4; i + 3 < flat; i += kMhcThreads * 4) {
        const uint2 u = *reinterpret_cast<const uint2*>(row + i);
        const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
        const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
        const float2 fa = __bfloat1622float2(a);
        const float2 fb = __bfloat1622float2(b);
        ss = fmaf(fa.x, fa.x, ss);
        ss = fmaf(fa.y, fa.y, ss);
        ss = fmaf(fb.x, fb.x, ss);
        ss = fmaf(fb.y, fb.y, ss);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float s_red[kMhcThreads / 32];
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    __shared__ float s_inv;
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < kMhcThreads / 32; ++w) tot += s_red[w];
        s_inv = rsqrtf(tot / static_cast<float>(flat) + eps);
    }
    __syncthreads();
    const float inv = s_inv;

    for (int i = tid * 4; i + 3 < flat; i += kMhcThreads * 4) {
        const uint2 u = *reinterpret_cast<const uint2*>(row + i);
        const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
        const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
        const float2 fa = __bfloat1622float2(a);
        const float2 fb = __bfloat1622float2(b);
        *reinterpret_cast<float4*>(dst + i) = make_float4(fa.x * inv, fa.y * inv, fb.x * inv, fb.y * inv);
    }
}

// 1 block per token: computes Sinkhorn on 4x4 res + sigmoid pre/post, then collapses 4 streams -> hidden
__global__ void __launch_bounds__(kMhcThreads) mhc_sinkhorn_pre_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    const uint16_t* __restrict__ streams, int n_tokens, int hidden,
    uint16_t* __restrict__ h_post_out, uint16_t* __restrict__ h_res_out, uint16_t* __restrict__ inp_out) {
    const int s = static_cast<int>(blockIdx.x);
    if (s >= n_tokens) return;

    __shared__ float s_pre[4];
    if (threadIdx.x == 0) {
        const float* lg = logits + static_cast<size_t>(s) * 24;
        float pre_f[4];
        for (int i = 0; i < 4; ++i) {
            const float v = 1.0f / (1.0f + expf(-(lg[i] + bias[i])));
            const __nv_bfloat16 bv = __float2bfloat16_rn(v);
            pre_f[i] = __bfloat162float(bv);
            s_pre[i] = pre_f[i];

            const float pv = 2.0f / (1.0f + expf(-(lg[4 + i] + bias[4 + i])));
            h_post_out[static_cast<size_t>(s) * 4 + i] = __bfloat16_as_ushort(__float2bfloat16_rn(pv));
        }

        // Softmax per row over 4x4 res + 20 Sinkhorn iters (dim -2 col norm, then dim -1 row norm)
        float m[4][4];
        for (int r = 0; r < 4; ++r) {
            float mx = -1e30f;
            float rowv[4];
            for (int c = 0; c < 4; ++c) {
                rowv[c] = lg[8 + r * 4 + c] + bias[8 + r * 4 + c];
                mx = fmaxf(mx, rowv[c]);
            }
            float sum = 0.0f;
            for (int c = 0; c < 4; ++c) {
                m[r][c] = expf(rowv[c] - mx);
                sum += m[r][c];
            }
            const float inv = 1.0f / sum;
            for (int c = 0; c < 4; ++c) m[r][c] = m[r][c] * inv + kSinkhornEps;
        }
        for (int it = 0; it < kSinkhornIters; ++it) {
            for (int c = 0; c < 4; ++c) {
                const float cs = m[0][c] + m[1][c] + m[2][c] + m[3][c] + kSinkhornEps;
                const float inv = 1.0f / cs;
                for (int r = 0; r < 4; ++r) m[r][c] *= inv;
            }
            for (int r = 0; r < 4; ++r) {
                const float rs = m[r][0] + m[r][1] + m[r][2] + m[r][3] + kSinkhornEps;
                const float inv = 1.0f / rs;
                for (int c = 0; c < 4; ++c) m[r][c] *= inv;
            }
        }
        uint16_t* hr = h_res_out + static_cast<size_t>(s) * 16;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                hr[r * 4 + c] = __bfloat16_as_ushort(__float2bfloat16_rn(m[r][c]));
            }
        }
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const uint16_t* st = streams + static_cast<size_t>(s) * 4 * hidden;
    uint16_t* dst = inp_out + static_cast<size_t>(s) * hidden;

    for (int d = static_cast<int>(threadIdx.x) * 2; d + 1 < hidden; d += kMhcThreads * 2) {
        const auto ld2 = [&](int stream_i) -> float2 {
            const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(st + stream_i * hidden + d);
            return __bfloat1622float2(v);
        };
        const float2 s0 = ld2(0), s1 = ld2(1), s2 = ld2(2), s3 = ld2(3);
        const float x0 = p0 * s0.x + p1 * s1.x + p2 * s2.x + p3 * s3.x;
        const float x1 = p0 * s0.y + p1 * s1.y + p2 * s2.y + p3 * s3.y;
        const __nv_bfloat162 out2 = __floats2bfloat162_rn(x0, x1);
        *reinterpret_cast<uint32_t*>(dst + d) = *reinterpret_cast<const uint32_t*>(&out2);
    }
}

__global__ void __launch_bounds__(kMhcThreads) mhc_post_kernel(
    const uint16_t* __restrict__ s_in, const uint16_t* __restrict__ branch_out,
    const uint16_t* __restrict__ h_post, const uint16_t* __restrict__ h_res,
    int n_tokens, int hidden, uint16_t* __restrict__ s_out) {
    const int d = (static_cast<int>(blockIdx.x) * kMhcThreads + static_cast<int>(threadIdx.x)) * 2;
    if (d + 1 >= hidden) return;
    for (int s = static_cast<int>(blockIdx.y); s < n_tokens; s += static_cast<int>(gridDim.y)) {
        float hp[4];
        float hr[4][4];
        for (int i = 0; i < 4; ++i) {
            hp[i] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(h_post + static_cast<size_t>(s) * 4 + i));
            for (int j = 0; j < 4; ++j) {
                hr[i][j] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
                    h_res + static_cast<size_t>(s) * 16 + i * 4 + j));
            }
        }

        const uint16_t* st = s_in + static_cast<size_t>(s) * 4 * hidden + d;
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
            branch_out + static_cast<size_t>(s) * hidden + d));
        float2 sv[4];
        for (int j = 0; j < 4; ++j) {
            sv[j] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(st + j * hidden));
        }
        uint16_t* dst = s_out + static_cast<size_t>(s) * 4 * hidden + d;
        for (int i = 0; i < 4; ++i) {
            const float y0 = hr[i][0] * sv[0].x + hr[i][1] * sv[1].x + hr[i][2] * sv[2].x + hr[i][3] * sv[3].x + hp[i] * f.x;
            const float y1 = hr[i][0] * sv[0].y + hr[i][1] * sv[1].y + hr[i][2] * sv[2].y + hr[i][3] * sv[3].y + hp[i] * f.y;
            const __nv_bfloat162 out2 = __floats2bfloat162_rn(y0, y1);
            *reinterpret_cast<uint32_t*>(dst + i * hidden) = *reinterpret_cast<const uint32_t*>(&out2);
        }
    }
}

}  // namespace

void mhc_rms_norm_f32(const uint16_t* d_streams_bf16, int n_tokens, int hidden, float eps,
                      float* d_normed_f32, void* stream) {
    if (n_tokens <= 0) return;
    mhc_rms_norm_kernel<<<static_cast<unsigned>(n_tokens), kMhcThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        d_streams_bf16, 4 * hidden, eps, d_normed_f32);
}

void mhc_sinkhorn_pre_bf16(const float* d_logits_f32, const float* d_bias_f32,
                           const uint16_t* d_streams_bf16, int n_tokens, int hidden,
                           uint16_t* d_h_post_bf16, uint16_t* d_h_res_bf16, uint16_t* d_inp_bf16,
                           void* stream) {
    if (n_tokens <= 0) return;
    mhc_sinkhorn_pre_kernel<<<static_cast<unsigned>(n_tokens), kMhcThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        d_logits_f32, d_bias_f32, d_streams_bf16, n_tokens, hidden, d_h_post_bf16, d_h_res_bf16, d_inp_bf16);
}

void mhc_post_bf16(const uint16_t* d_streams_in, const uint16_t* d_branch_out,
                   const uint16_t* d_h_post, const uint16_t* d_h_res,
                   int n_tokens, int hidden, uint16_t* d_streams_out, void* stream) {
    if (n_tokens <= 0) return;
    const unsigned grid_y = static_cast<unsigned>(n_tokens < 65535 ? n_tokens : 65535);
    const dim3 grid(static_cast<unsigned>((hidden / 2 + kMhcThreads - 1) / kMhcThreads), grid_y);
    mhc_post_kernel<<<grid, kMhcThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        d_streams_in, d_branch_out, d_h_post, d_h_res, n_tokens, hidden, d_streams_out);
}

}  // namespace basalt::models::magi2
