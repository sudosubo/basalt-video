#include "models/magi2/mhl_moe.hpp"

#include "basalt/prefill/moe_fp4.hpp"
#include "streaming/cyclic_streamer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <string>

namespace basalt::models::magi2 {
namespace {

constexpr int kRouterThreads = 256;
constexpr int kMaxExpertsPerHead = 256;
constexpr int kTopK = 8;

std::string cuda_err(cudaError_t e) {
    const char* s = cudaGetErrorString(e);
    return s ? std::string(s) : "unknown CUDA error";
}

// 1 block (256 threads = 8 warps) per token s.
// Computes scores[e] = sigmoid(dot(x[s, h*512..], w[e, :])), selects top-8 by (scores + bias),
// L1-normalizes selected scores and scales by route_scale.
__global__ void __launch_bounds__(kRouterThreads) router_topk_kernel(
    const float* __restrict__ x, int x_ld, int head_off, const float* __restrict__ w,
    const float* __restrict__ bias, int n_tokens, int n_exp, int d_head, float route_scale,
    int32_t* __restrict__ ids, float* __restrict__ probs) {
    const int s = static_cast<int>(blockIdx.x);
    if (s >= n_tokens) return;

    __shared__ float s_x[512];
    __shared__ float s_scores[kMaxExpertsPerHead];
    __shared__ float s_biased[kMaxExpertsPerHead];

    const int tid = static_cast<int>(threadIdx.x);
    const float* x_row = x + static_cast<size_t>(s) * x_ld + head_off;
    for (int d = tid; d < d_head; d += kRouterThreads) {
        s_x[d] = x_row[d];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    // 8 warps compute 256 experts in 32 passes (100% coalesced float4 loads)
    for (int base_e = 0; base_e < n_exp; base_e += 8) {
        const int e = base_e + warp;
        if (e < n_exp) {
            const float4* w4 = reinterpret_cast<const float4*>(w + static_cast<size_t>(e) * d_head);
            const float4* x4 = reinterpret_cast<const float4*>(s_x);
            float dot = 0.0f;
            for (int i = lane; i < d_head / 4; i += 32) {
                const float4 a = x4[i];
                const float4 b = w4[i];
                dot = fmaf(a.x, b.x, dot);
                dot = fmaf(a.y, b.y, dot);
                dot = fmaf(a.z, b.z, dot);
                dot = fmaf(a.w, b.w, dot);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            if (lane == 0) {
                const float sc = 1.0f / (1.0f + expf(-dot));
                s_scores[e] = sc;
                s_biased[e] = sc + bias[e];
            }
        }
    }
    __syncthreads();

    // Thread 0..255 collaborate on 8 warp-reduction rounds for exact deterministic top-8 (tie: lower idx)
    __shared__ float red_v[8];
    __shared__ int red_i[8];
    __shared__ int sel_i[kTopK];
    __shared__ float sel_s[kTopK];

    float val = (tid < n_exp) ? s_biased[tid] : -FLT_MAX;
    for (int k = 0; k < kTopK; ++k) {
        float bv = val;
        int bi = tid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            red_v[warp] = bv;
            red_i[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float best_v = red_v[0];
            int best_i = red_i[0];
            for (int w_i = 1; w_i < 8; ++w_i) {
                if (red_v[w_i] > best_v || (red_v[w_i] == best_v && red_i[w_i] < best_i)) {
                    best_v = red_v[w_i];
                    best_i = red_i[w_i];
                }
            }
            sel_i[k] = best_i;
            sel_s[k] = s_scores[best_i];
        }
        __syncthreads();
        if (tid == sel_i[k]) val = -FLT_MAX;
    }

    if (tid == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) sum += sel_s[k];
        const float inv = route_scale / fmaxf(sum, 1e-12f);
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            ids[static_cast<size_t>(s) * kTopK + k] = sel_i[k];
            probs[static_cast<size_t>(s) * kTopK + k] = sel_s[k] * inv;
        }
    }
}

__global__ void count_experts_kernel(const int32_t* __restrict__ ids, int total_rows, int32_t* __restrict__ counts) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total_rows) atomicAdd(&counts[ids[i]], 1);
}

__global__ void scan_bounds_kernel(const int32_t* __restrict__ counts, int n_exp, int32_t* __restrict__ bounds,
                                   int32_t* __restrict__ offsets) {
    __shared__ int32_t tmp[kMaxExpertsPerHead];
    const int tid = static_cast<int>(threadIdx.x);
    tmp[tid] = (tid < n_exp) ? counts[tid] : 0;
    __syncthreads();
    for (int off = 1; off < kMaxExpertsPerHead; off <<= 1) {
        const int32_t a = (tid >= off) ? tmp[tid - off] : 0;
        __syncthreads();
        tmp[tid] += a;
        __syncthreads();
    }
    if (tid == 0) bounds[0] = 0;
    if (tid < n_exp) {
        bounds[tid + 1] = tmp[tid];
        offsets[tid] = (tid == 0) ? 0 : tmp[tid - 1];
    }
}

__global__ void scatter_rows_kernel(const int32_t* __restrict__ ids, int total_rows, int top_k,
                                    int32_t* __restrict__ offsets, int32_t* __restrict__ tok,
                                    int32_t* __restrict__ inv_pos) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total_rows) return;
    const int e = ids[i];
    const int pos = atomicAdd(&offsets[e], 1);
    tok[pos] = i / top_k;
    inv_pos[i] = pos;
}

__global__ void gather_weighted_kernel(const float* __restrict__ dm, const int32_t* __restrict__ inv_pos,
                                       const float* __restrict__ probs, int n_tokens, int top_k, int d_head,
                                       int out_ld, int head_off, float* __restrict__ out) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_tokens) * d_head;
    if (idx >= total) return;
    const int s = static_cast<int>(idx / d_head);
    const int d = static_cast<int>(idx - static_cast<size_t>(s) * d_head);
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const size_t pk = static_cast<size_t>(s) * top_k + k;
        const int r = inv_pos[pk];
        acc = fmaf(probs[pk], dm[static_cast<size_t>(r) * d_head + d], acc);
    }
    out[static_cast<size_t>(s) * out_ld + head_off + d] = acc;
}

}  // namespace

size_t expert_blob_bytes(int d_head, int d_expert) {
    const size_t gu_row = static_cast<size_t>(d_head) / 64 * 36;
    const size_t dn_row = static_cast<size_t>(d_expert) / 64 * 36;
    const size_t raw = static_cast<size_t>(2 * d_expert) * gu_row + static_cast<size_t>(d_head) * dn_row + 16;
    return (raw + 143) / 144 * 144;
}

size_t head_blob_bytes(int num_experts, int d_head, int d_expert) {
    return static_cast<size_t>(num_experts) * expert_blob_bytes(d_head, d_expert);
}

struct MhlMoeRunner::Impl {
    MhlMoeConfig cfg;
    int max_tokens = 0;
    bool initialized = false;

    int32_t* d_ids = nullptr;
    float* d_probs = nullptr;
    int32_t* d_counts = nullptr;
    int32_t* d_offsets = nullptr;
    int32_t* d_bounds = nullptr;
    int32_t* d_tile_off = nullptr;
    int32_t* d_blk_off = nullptr;
    int32_t* d_tok = nullptr;
    int32_t* d_inv_pos = nullptr;
    uint8_t* d_a4_x = nullptr;
    float* d_gs_x = nullptr;
    float* d_h_buf = nullptr;
    uint8_t* d_a4_h = nullptr;
    float* d_gs_h = nullptr;
    float* d_dm_buf = nullptr;
};

MhlMoeRunner::MhlMoeRunner() : impl_(std::make_unique<Impl>()) {}
MhlMoeRunner::~MhlMoeRunner() { shutdown(); }

bool MhlMoeRunner::init(const MhlMoeConfig& cfg, int max_tokens, std::string& err) {
    shutdown();
    if (cfg.num_experts != 256 || cfg.top_k != 8 || cfg.d_head != 512 || cfg.d_expert != 2048 || max_tokens <= 0) {
        err = "MhlMoeRunner::init: unsupported geometry";
        return false;
    }
    impl_->cfg = cfg;
    impl_->max_tokens = max_tokens;
    const size_t max_rows = static_cast<size_t>(max_tokens) * cfg.top_k;
    const int mult = cfg.two_term ? 2 : 1;

    auto alloc = [&](auto** ptr, size_t bytes, const char* what) -> bool {
        const cudaError_t ce = cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
        if (ce != cudaSuccess) {
            err = std::string(what) + ": " + cuda_err(ce);
            return false;
        }
        return true;
    };

    namespace fp4 = basalt::prefill::fp4;
    const bool ok =
        alloc(&impl_->d_ids, max_rows * sizeof(int32_t), "d_ids") &&
        alloc(&impl_->d_probs, max_rows * sizeof(float), "d_probs") &&
        alloc(&impl_->d_counts, cfg.num_experts * sizeof(int32_t), "d_counts") &&
        alloc(&impl_->d_offsets, cfg.num_experts * sizeof(int32_t), "d_offsets") &&
        alloc(&impl_->d_bounds, (cfg.num_experts + 1) * sizeof(int32_t), "d_bounds") &&
        alloc(&impl_->d_tile_off, (cfg.num_experts + 1) * sizeof(int32_t), "d_tile_off") &&
        alloc(&impl_->d_blk_off, (cfg.num_experts + 1) * sizeof(int32_t), "d_blk_off") &&
        alloc(&impl_->d_tok, max_rows * sizeof(int32_t), "d_tok") &&
        alloc(&impl_->d_inv_pos, max_rows * sizeof(int32_t), "d_inv_pos") &&
        alloc(&impl_->d_a4_x, fp4::token_bytes(max_tokens, mult * cfg.d_head), "d_a4_x") &&
        alloc(&impl_->d_gs_x, max_tokens * sizeof(float), "d_gs_x") &&
        alloc(&impl_->d_h_buf, max_rows * cfg.d_expert * sizeof(float), "d_h_buf") &&
        alloc(&impl_->d_a4_h, fp4::a4_bytes(max_rows, mult * cfg.d_expert, cfg.num_experts), "d_a4_h") &&
        alloc(&impl_->d_gs_h, fp4::scale_count(max_rows, cfg.num_experts) * sizeof(float), "d_gs_h") &&
        alloc(&impl_->d_dm_buf, max_rows * cfg.d_head * sizeof(float), "d_dm_buf");
    if (!ok) {
        shutdown();
        return false;
    }
    fp4::warm();
    impl_->initialized = true;
    return true;
}

void MhlMoeRunner::shutdown() {
    if (!impl_) return;
    auto free_p = [](auto*& p) {
        if (p) { cudaFree(p); p = nullptr; }
    };
    free_p(impl_->d_ids);
    free_p(impl_->d_probs);
    free_p(impl_->d_counts);
    free_p(impl_->d_offsets);
    free_p(impl_->d_bounds);
    free_p(impl_->d_tile_off);
    free_p(impl_->d_blk_off);
    free_p(impl_->d_tok);
    free_p(impl_->d_inv_pos);
    free_p(impl_->d_a4_x);
    free_p(impl_->d_gs_x);
    free_p(impl_->d_h_buf);
    free_p(impl_->d_a4_h);
    free_p(impl_->d_gs_h);
    free_p(impl_->d_dm_buf);
    impl_->initialized = false;
}

bool MhlMoeRunner::run_head(int head_idx, int n_tokens, const float* d_x, const float* d_router_w,
                            const float* d_router_bias, const uint8_t* d_head_blobs, float* d_out, void* stream,
                            std::string& err) {
    if (!impl_->initialized || n_tokens <= 0 || head_idx < 0 || head_idx >= impl_->cfg.num_heads) {
        err = "MhlMoeRunner::run_head: invalid arguments";
        return false;
    }
    const int x_ld_full = impl_->cfg.num_heads * impl_->cfg.d_head;
    if (n_tokens > impl_->max_tokens) {
        for (int tok0 = 0; tok0 < n_tokens; tok0 += impl_->max_tokens) {
            const int slice_n = std::min(impl_->max_tokens, n_tokens - tok0);
            if (!run_head(head_idx, slice_n,
                          d_x + static_cast<size_t>(tok0) * x_ld_full,
                          d_router_w, d_router_bias, d_head_blobs,
                          d_out + static_cast<size_t>(tok0) * x_ld_full, stream, err)) {
                return false;
            }
        }
        return true;
    }

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto& cfg = impl_->cfg;
    const int total_rows = n_tokens * cfg.top_k;
    const int x_ld = cfg.num_heads * cfg.d_head;
    const int head_off = head_idx * cfg.d_head;

    router_topk_kernel<<<static_cast<unsigned>(n_tokens), kRouterThreads, 0, s>>>(
        d_x, x_ld, head_off, d_router_w, d_router_bias, n_tokens, cfg.num_experts, cfg.d_head, cfg.route_scale,
        impl_->d_ids, impl_->d_probs);

    cudaMemsetAsync(impl_->d_counts, 0, cfg.num_experts * sizeof(int32_t), s);
    count_experts_kernel<<<static_cast<unsigned>((total_rows + 255) / 256), 256, 0, s>>>(
        impl_->d_ids, total_rows, impl_->d_counts);
    scan_bounds_kernel<<<1, kMaxExpertsPerHead, 0, s>>>(
        impl_->d_counts, cfg.num_experts, impl_->d_bounds, impl_->d_offsets);
    scatter_rows_kernel<<<static_cast<unsigned>((total_rows + 255) / 256), 256, 0, s>>>(
        impl_->d_ids, total_rows, cfg.top_k, impl_->d_offsets, impl_->d_tok, impl_->d_inv_pos);

    namespace fp4 = basalt::prefill::fp4;
    fp4::plan_blocks(impl_->d_bounds, cfg.num_experts, impl_->d_tile_off, impl_->d_blk_off, s);
    fp4::quantize_tokens(d_x + head_off, n_tokens, cfg.d_head, x_ld, impl_->d_a4_x, impl_->d_gs_x, s, cfg.two_term);

    const size_t exp_stride = expert_blob_bytes(cfg.d_head, cfg.d_expert);
    const size_t gu_bytes = static_cast<size_t>(2 * cfg.d_expert) * (cfg.d_head / 64 * 36);
    const size_t dn_bytes = static_cast<size_t>(cfg.d_head) * (cfg.d_expert / 64 * 36);
    const int64_t blocks = fp4::max_blocks(total_rows, cfg.num_experts);

    fp4::Product p_gu;
    p_gu.base = d_head_blobs;
    p_gu.stride = exp_stride;
    p_gu.w_off = 0;
    p_gu.w_rows = 2 * cfg.d_expert;
    p_gu.w_cols = cfg.d_head;
    p_gu.n = cfg.num_experts;
    p_gu.a4 = impl_->d_a4_x;
    p_gu.gs = impl_->d_gs_x;
    p_gu.bounds = impl_->d_bounds;
    p_gu.tile_off = impl_->d_tile_off;
    p_gu.blk_off = impl_->d_blk_off;
    p_gu.blocks = blocks;
    p_gu.dst = impl_->d_h_buf;
    p_gu.ld_dst = cfg.d_expert;
    p_gu.swiglu = true;
    p_gu.swiglu7 = true;
    p_gu.ids = impl_->d_tok;
    p_gu.tokens = n_tokens;
    p_gu.tail_off = gu_bytes + dn_bytes;
    p_gu.two = cfg.two_term;
    fp4::run(p_gu, s);

    fp4::quantize(impl_->d_h_buf, nullptr, impl_->d_bounds, impl_->d_tile_off, cfg.num_experts,
                  impl_->d_a4_h, impl_->d_gs_h, cfg.d_expert, cfg.d_expert, total_rows, s, cfg.two_term);

    fp4::Product p_dn;
    p_dn.base = d_head_blobs;
    p_dn.stride = exp_stride;
    p_dn.w_off = gu_bytes;
    p_dn.w_rows = cfg.d_head;
    p_dn.w_cols = cfg.d_expert;
    p_dn.n = cfg.num_experts;
    p_dn.a4 = impl_->d_a4_h;
    p_dn.gs = impl_->d_gs_h;
    p_dn.bounds = impl_->d_bounds;
    p_dn.tile_off = impl_->d_tile_off;
    p_dn.blk_off = impl_->d_blk_off;
    p_dn.blocks = blocks;
    p_dn.dst = impl_->d_dm_buf;
    p_dn.ld_dst = cfg.d_head;
    p_dn.swiglu = false;
    p_dn.two = cfg.two_term;
    fp4::run(p_dn, s);

    const size_t total_out = static_cast<size_t>(n_tokens) * cfg.d_head;
    gather_weighted_kernel<<<static_cast<unsigned>((total_out + 255) / 256), 256, 0, s>>>(
        impl_->d_dm_buf, impl_->d_inv_pos, impl_->d_probs, n_tokens, cfg.top_k, cfg.d_head, x_ld, head_off, d_out);

    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = "MhlMoeRunner::run_head CUDA error: " + cuda_err(ce);
        return false;
    }
    return true;
}

bool MhlMoeRunner::run_layer(int n_tokens, const float* d_x, const float* d_router_w_all,
                             const float* d_router_bias_all, basalt::streaming::CyclicStreamer& streamer,
                             size_t chunk_base, float* d_out, void* stream, std::string& err,
                             double* out_compute_ms, int next_layer_chunk_base) {
    if (!impl_->initialized) {
        err = "MhlMoeRunner::run_layer: not initialized";
        return false;
    }
    const int H = impl_->cfg.num_heads;
    const size_t w_stride = static_cast<size_t>(impl_->cfg.num_experts) * impl_->cfg.d_head;
    const size_t b_stride = static_cast<size_t>(impl_->cfg.num_experts);

    if (!streamer.prefetch(chunk_base, err)) return false;
    double compute_sum = 0.0;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (out_compute_ms) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); }
    for (int h = 0; h < H; ++h) {
        if (h + 1 < H) {
            if (!streamer.prefetch(chunk_base + static_cast<size_t>(h + 1), err)) return false;
        }
        const uint8_t* head_ptr = streamer.acquire(chunk_base + static_cast<size_t>(h), stream, err);
        if (head_ptr && h + 1 == H && next_layer_chunk_base >= 0) {
            // Overlap Layer L+1 Head 0 NVMe read (slot 0) with Head 15 GPU compute + merge + L+1 Attention.
            if (!streamer.prefetch(static_cast<size_t>(next_layer_chunk_base), err)) {
                if (ev0) { cudaEventDestroy(ev0); cudaEventDestroy(ev1); }
                return false;
            }
        }
        if (!head_ptr) {
            if (ev0) { cudaEventDestroy(ev0); cudaEventDestroy(ev1); }
            return false;
        }
        if (out_compute_ms) cudaEventRecord(ev0, static_cast<cudaStream_t>(stream));
        if (!run_head(h, n_tokens, d_x, d_router_w_all + h * w_stride, d_router_bias_all + h * b_stride,
                      head_ptr, d_out, stream, err)) {
            if (ev0) { cudaEventDestroy(ev0); cudaEventDestroy(ev1); }
            return false;
        }
        if (out_compute_ms) {
            cudaEventRecord(ev1, static_cast<cudaStream_t>(stream));
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            compute_sum += static_cast<double>(ms);
        }
        streamer.release(chunk_base + static_cast<size_t>(h), stream);
    }
    if (ev0) { cudaEventDestroy(ev0); cudaEventDestroy(ev1); }
    if (out_compute_ms) *out_compute_ms = compute_sum;
    return true;
}

}  // namespace basalt::models::magi2
