#include "models/magi2/blas_ops.hpp"
#include "models/magi2/gqa_sink_attn.hpp"
#include "models/magi2/meta.hpp"
#include "models/magi2/mhc_ops.hpp"
#include "models/magi2/rope_ops.hpp"
#include "models/magi2/dit_blocks.hpp"
#include "basalt/core/model_file.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::magi2;

#define CK_CUDA(call)                                                                            \
    do {                                                                                         \
        cudaError_t err_ = (call);                                                               \
        if (err_ != cudaSuccess) {                                                               \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                \
                         cudaGetErrorString(err_));                                              \
            return false;                                                                        \
        }                                                                                        \
    } while (0)

uint16_t f2bf(float x) {
    __nv_bfloat16 b = __float2bfloat16_rn(x);
    uint16_t u = 0;
    std::memcpy(&u, &b, sizeof(u));
    return u;
}

float bf2f(uint16_t u) {
    __nv_bfloat16_raw raw{u};
    return __bfloat162float(__nv_bfloat16(raw));
}

struct Metrics {
    double cos_sim = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
};

Metrics compute_metrics(const std::vector<float>& got, const std::vector<float>& ref) {
    double dot = 0.0, ng = 0.0, nr = 0.0, diff2 = 0.0, maxa = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = got[i];
        const double r = ref[i];
        dot += g * r;
        ng += g * g;
        nr += r * r;
        const double d = g - r;
        diff2 += d * d;
        maxa = std::max(maxa, std::abs(d));
    }
    Metrics m;
    m.cos_sim = (ng > 0.0 && nr > 0.0) ? dot / (std::sqrt(ng) * std::sqrt(nr)) : 0.0;
    m.rel_l2 = (nr > 0.0) ? std::sqrt(diff2) / std::sqrt(nr) : std::sqrt(diff2);
    m.max_abs = maxa;
    return m;
}

float det_rand(uint64_t& state, float scale = 1.0f) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    const int32_t s = static_cast<int32_t>((state >> 32) & 0xFFFF) - 32768;
    return (static_cast<float>(s) / 32768.0f) * scale;
}

bool test_mhc_ops() {
    constexpr int S = 137;
    constexpr int H = 6144;
    constexpr int K = 4 * H;
    constexpr int P = 24;
    uint64_t rng = 42;

    std::vector<uint16_t> h_streams_bf(static_cast<size_t>(S) * K);
    std::vector<uint16_t> h_branch_bf(static_cast<size_t>(S) * H);
    std::vector<float> h_proj(static_cast<size_t>(P) * K);
    std::vector<float> h_bias(P);
    for (auto& v : h_streams_bf) v = f2bf(det_rand(rng, 0.8f));
    for (auto& v : h_branch_bf) v = f2bf(det_rand(rng, 0.5f));
    for (auto& v : h_proj) v = det_rand(rng, 0.02f);
    for (auto& v : h_bias) v = det_rand(rng, 0.2f);

    // CPU reference
    std::vector<float> ref_inp(static_cast<size_t>(S) * H);
    std::vector<float> ref_out(static_cast<size_t>(S) * K);
    for (int t = 0; t < S; ++t) {
        double ss = 0.0;
        std::vector<float> xnorm(K);
        for (int c = 0; c < K; ++c) {
            const float v = bf2f(h_streams_bf[static_cast<size_t>(t) * K + c]);
            ss += static_cast<double>(v) * v;
        }
        const float rstd = 1.0f / std::sqrt(static_cast<float>(ss / K) + 1e-6f);
        for (int c = 0; c < K; ++c) {
            xnorm[c] = bf2f(h_streams_bf[static_cast<size_t>(t) * K + c]) * rstd;
        }
        float h[24];
        for (int p = 0; p < 24; ++p) {
            double acc = h_bias[p];
            for (int c = 0; c < K; ++c) acc += static_cast<double>(xnorm[c]) * h_proj[static_cast<size_t>(p) * K + c];
            h[p] = static_cast<float>(acc);
        }
        float hp[4], hpo[4], m[4][4];
        for (int i = 0; i < 4; ++i) {
            hp[i] = 1.0f / (1.0f + std::exp(-h[i]));
            hpo[i] = 2.0f / (1.0f + std::exp(-h[4 + i]));
        }
        double mx = h[8];
        for (int k = 1; k < 16; ++k) mx = std::max(mx, static_cast<double>(h[8 + k]));
        double expsum = 0.0;
        for (int k = 0; k < 16; ++k) expsum += std::exp(static_cast<double>(h[8 + k]) - mx);
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                m[r][c] = static_cast<float>(std::exp(static_cast<double>(h[8 + r * 4 + c]) - mx) / expsum + 1e-12);
        for (int it = 0; it < 20; ++it) {
            for (int c = 0; c < 4; ++c) {
                float s = m[0][c] + m[1][c] + m[2][c] + m[3][c];
                for (int r = 0; r < 4; ++r) m[r][c] /= s;
            }
            for (int r = 0; r < 4; ++r) {
                float s = m[r][0] + m[r][1] + m[r][2] + m[r][3];
                for (int c = 0; c < 4; ++c) m[r][c] /= s;
            }
        }
        for (int d = 0; d < H; ++d) {
            float acc_in = 0.0f;
            float sv[4];
            for (int r = 0; r < 4; ++r) {
                sv[r] = bf2f(h_streams_bf[static_cast<size_t>(t) * K + r * H + d]);
                acc_in += hp[r] * sv[r];
            }
            ref_inp[static_cast<size_t>(t) * H + d] = bf2f(f2bf(acc_in));
            const float br = bf2f(h_branch_bf[static_cast<size_t>(t) * H + d]);
            for (int r = 0; r < 4; ++r) {
                float acc_out = hpo[r] * br;
                for (int c = 0; c < 4; ++c) acc_out += m[r][c] * sv[c];
                ref_out[static_cast<size_t>(t) * K + r * H + d] = bf2f(f2bf(acc_out));
            }
        }
    }

    BlasContext blas;
    std::string err;
    if (!blas.init(nullptr, &err)) {
        std::fprintf(stderr, "BlasContext init failed: %s\n", err.c_str());
        return false;
    }

    uint16_t *d_streams = nullptr, *d_branch = nullptr, *d_hp = nullptr, *d_hr = nullptr, *d_inp = nullptr, *d_out = nullptr;
    float *d_norm = nullptr, *d_proj = nullptr, *d_bias = nullptr, *d_logits = nullptr;
    CK_CUDA(cudaMalloc(&d_streams, h_streams_bf.size() * 2));
    CK_CUDA(cudaMalloc(&d_branch, h_branch_bf.size() * 2));
    CK_CUDA(cudaMalloc(&d_hp, static_cast<size_t>(S) * 4 * 2));
    CK_CUDA(cudaMalloc(&d_hr, static_cast<size_t>(S) * 16 * 2));
    CK_CUDA(cudaMalloc(&d_inp, static_cast<size_t>(S) * H * 2));
    CK_CUDA(cudaMalloc(&d_out, h_streams_bf.size() * 2));
    CK_CUDA(cudaMalloc(&d_norm, static_cast<size_t>(S) * K * 4));
    CK_CUDA(cudaMalloc(&d_proj, h_proj.size() * 4));
    CK_CUDA(cudaMalloc(&d_bias, h_bias.size() * 4));
    CK_CUDA(cudaMalloc(&d_logits, static_cast<size_t>(S) * P * 4));

    CK_CUDA(cudaMemcpy(d_streams, h_streams_bf.data(), h_streams_bf.size() * 2, cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_branch, h_branch_bf.data(), h_branch_bf.size() * 2, cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * 4, cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice));

    mhc_rms_norm_f32(d_streams, S, H, 1e-6f, d_norm, nullptr);
    if (!blas.gemm_f32_tn(S, P, K, 1.0f, d_norm, d_proj, 0.0f, d_logits, &err)) {
        std::fprintf(stderr, "gemm_f32_tn failed: %s\n", err.c_str());
        return false;
    }
    mhc_sinkhorn_pre_bf16(d_logits, d_bias, d_streams, S, H, d_hp, d_hr, d_inp, nullptr);
    mhc_post_bf16(d_streams, d_branch, d_hp, d_hr, S, H, d_out, nullptr);
    CK_CUDA(cudaDeviceSynchronize());

    std::vector<uint16_t> h_inp_bf(static_cast<size_t>(S) * H), h_out_bf(h_streams_bf.size());
    CK_CUDA(cudaMemcpy(h_inp_bf.data(), d_inp, h_inp_bf.size() * 2, cudaMemcpyDeviceToHost));
    CK_CUDA(cudaMemcpy(h_out_bf.data(), d_out, h_out_bf.size() * 2, cudaMemcpyDeviceToHost));

    std::vector<float> got_inp(h_inp_bf.size()), got_out(h_out_bf.size());
    for (size_t i = 0; i < got_inp.size(); ++i) got_inp[i] = bf2f(h_inp_bf[i]);
    for (size_t i = 0; i < got_out.size(); ++i) got_out[i] = bf2f(h_out_bf[i]);

    const auto m_inp = compute_metrics(got_inp, ref_inp);
    const auto m_out = compute_metrics(got_out, ref_out);
    std::printf("[ops:mhc]  inp cos_sim=%.6f rel_l2=%.6f | out cos_sim=%.6f rel_l2=%.6f\n",
                m_inp.cos_sim, m_inp.rel_l2, m_out.cos_sim, m_out.rel_l2);

    cudaFree(d_streams); cudaFree(d_branch); cudaFree(d_hp); cudaFree(d_hr);
    cudaFree(d_inp); cudaFree(d_out); cudaFree(d_norm); cudaFree(d_proj);
    cudaFree(d_bias); cudaFree(d_logits);

    return m_inp.cos_sim >= 0.9999 && m_out.cos_sim >= 0.9999;
}

bool test_flash_gqa_sink() {
    // 2 clips packed in S=256:
    // clip 0: [0, 128), valid_end = 103
    // clip 1: [128, 256), valid_end = 231
    constexpr int S = 256;
    constexpr int Hq = 64;
    constexpr int Hkv = 8;
    constexpr int D = 128;
    const std::vector<ClipSpan> spans = {{0, 103, 128}, {128, 231, 256}};
    uint64_t rng = 1337;

    std::vector<uint16_t> h_q(static_cast<size_t>(S) * Hq * D);
    std::vector<uint16_t> h_k(static_cast<size_t>(S) * Hkv * D);
    std::vector<uint16_t> h_v(static_cast<size_t>(S) * Hkv * D);
    std::vector<float> h_sinks(Hq);
    for (auto& x : h_q) x = f2bf(det_rand(rng, 0.7f));
    for (auto& x : h_k) x = f2bf(det_rand(rng, 0.7f));
    for (auto& x : h_v) x = f2bf(det_rand(rng, 0.7f));
    for (auto& x : h_sinks) x = det_rand(rng, 2.0f) + 1.0f;

    // CPU exact attention reference per clip
    std::vector<float> ref_out(static_cast<size_t>(S) * Hq * D, 0.0f);
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    for (const auto& sp : spans) {
        for (int hq = 0; hq < Hq; ++hq) {
            const int hkv = hq / (Hq / Hkv);
            for (int qi = sp.start; qi < sp.valid_end; ++qi) {
                std::vector<double> logits(sp.valid_end - sp.start);
                double mx = -1e30;
                for (int kj = sp.start; kj < sp.valid_end; ++kj) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += static_cast<double>(bf2f(h_q[(static_cast<size_t>(qi) * Hq + hq) * D + d])) *
                               static_cast<double>(bf2f(h_k[(static_cast<size_t>(kj) * Hkv + hkv) * D + d]));
                    }
                    const double s = dot * scale;
                    logits[kj - sp.start] = s;
                    mx = std::max(mx, s);
                }
                double lse_sum = 0.0;
                for (double s : logits) lse_sum += std::exp(s - mx);
                const double lse = mx + std::log(lse_sum);
                const double gate = 1.0 / (1.0 + std::exp(-(lse - static_cast<double>(h_sinks[hq]))));
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int kj = sp.start; kj < sp.valid_end; ++kj) {
                        const double p = std::exp(logits[kj - sp.start] - mx) / lse_sum;
                        acc += p * static_cast<double>(bf2f(h_v[(static_cast<size_t>(kj) * Hkv + hkv) * D + d]));
                    }
                    ref_out[(static_cast<size_t>(qi) * Hq + hq) * D + d] = static_cast<float>(acc * gate);
                }
            }
        }
    }

    uint16_t *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
    float* d_sinks = nullptr;
    ClipSpan* d_spans = nullptr;
    CK_CUDA(cudaMalloc(&d_q, h_q.size() * 2));
    CK_CUDA(cudaMalloc(&d_k, h_k.size() * 2));
    CK_CUDA(cudaMalloc(&d_v, h_v.size() * 2));
    CK_CUDA(cudaMalloc(&d_o, h_q.size() * 2));
    CK_CUDA(cudaMalloc(&d_sinks, h_sinks.size() * 4));
    CK_CUDA(cudaMalloc(&d_spans, spans.size() * sizeof(ClipSpan)));

    CK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 4, cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_spans, spans.data(), spans.size() * sizeof(ClipSpan), cudaMemcpyHostToDevice));

    flash_gqa_sink_bf16(d_q, d_k, d_v, d_sinks, d_spans, 2, 128, S, S, Hq, Hkv, D, d_o, nullptr);
    CK_CUDA(cudaDeviceSynchronize());

    std::vector<uint16_t> h_o(h_q.size());
    CK_CUDA(cudaMemcpy(h_o.data(), d_o, h_o.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> got_o(h_o.size());
    for (size_t i = 0; i < got_o.size(); ++i) got_o[i] = bf2f(h_o[i]);

    const auto m = compute_metrics(got_o, ref_out);
    float pad_max = 0.0f;
    for (const auto& sp : spans) {
        for (int t = sp.valid_end; t < sp.end; ++t) {
            for (int k = 0; k < Hq * D; ++k) {
                pad_max = std::max(pad_max, std::abs(got_o[static_cast<size_t>(t) * Hq * D + k]));
            }
        }
    }
    std::printf("[ops:gqa]  2-clip block-diag cos_sim=%.6f rel_l2=%.6f max_abs=%.6f pad_max=%.6f\n",
                m.cos_sim, m.rel_l2, m.max_abs, pad_max);

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
    cudaFree(d_sinks); cudaFree(d_spans);

    return m.cos_sim >= 0.9999 && pad_max == 0.0f;
}

bool test_rope_and_swiglu() {
    constexpr int S = 96;
    constexpr int Hq = 64, Hkv = 8, D = 128;
    constexpr int Ff = 256;
    uint64_t rng = 77;

    std::vector<float> h_coords(static_cast<size_t>(S) * 10);
    for (int t = 0; t < S; ++t) {
        for (int j = 0; j < 10; ++j) h_coords[t * 10 + j] = det_rand(rng, 4.0f);
        h_coords[t * 10 + 9] = (t < 64) ? 0.0f : 1.0f;
    }

    std::vector<float> h_gu(static_cast<size_t>(S) * 2 * Ff);
    for (auto& x : h_gu) x = det_rand(rng, 9.0f); // hits clamping +-7

    std::vector<float> ref_sw(static_cast<size_t>(S) * Ff);
    for (int t = 0; t < S; ++t) {
        for (int j = 0; j < Ff; ++j) {
            const float g = std::min(h_gu[static_cast<size_t>(t) * 2 * Ff + j], 7.0f);
            const float u = std::max(-7.0f, std::min(h_gu[static_cast<size_t>(t) * 2 * Ff + Ff + j], 7.0f)) + 1.0f;
            const float sig = 1.0f / (1.0f + std::exp(-1.702f * g));
            ref_sw[static_cast<size_t>(t) * Ff + j] = g * sig * u;
        }
    }

    float *d_coords = nullptr, *d_rope = nullptr, *d_gu = nullptr, *d_sw = nullptr;
    CK_CUDA(cudaMalloc(&d_coords, h_coords.size() * 4));
    CK_CUDA(cudaMalloc(&d_rope, static_cast<size_t>(S) * kRopeDim * 4));
    CK_CUDA(cudaMalloc(&d_gu, h_gu.size() * 4));
    CK_CUDA(cudaMalloc(&d_sw, ref_sw.size() * 4));
    CK_CUDA(cudaMemcpy(d_coords, h_coords.data(), h_coords.size() * 4, cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_gu, h_gu.data(), h_gu.size() * 4, cudaMemcpyHostToDevice));

    compute_fourier_rope(d_coords, S, kRopeDim, true, d_rope, nullptr);
    swiglu7_f32(d_gu, S, Ff, d_sw, nullptr);
    CK_CUDA(cudaDeviceSynchronize());

    std::vector<float> got_sw(ref_sw.size());
    CK_CUDA(cudaMemcpy(got_sw.data(), d_sw, got_sw.size() * 4, cudaMemcpyDeviceToHost));
    const auto m_sw = compute_metrics(got_sw, ref_sw);

    // Quick sanity on RoPE output unit-circle norm (cos^2 + sin^2? wait, FourierRoPE outputs concatenated cos/sin pairs or cis?)
    // Verify scatter/gather roundtrip without NaNs on QKV
    std::vector<float> h_qkv(static_cast<size_t>(S) * (Hq + 2 * Hkv) * D);
    std::vector<float> h_qn(3 * D, 1.0f), h_kn(3 * D, 1.0f);
    std::vector<float> h_g(static_cast<size_t>(S) * Hq, 0.0f);
    std::vector<int32_t> h_perm(S), h_inv(S);
    for (int t = 0; t < S; ++t) { h_perm[t] = (t * 7) % S; }
    // S=96 and 7 are coprime (gcd(96,7)=1)
    for (int t = 0; t < S; ++t) h_inv[h_perm[t]] = t;
    for (auto& x : h_qkv) x = det_rand(rng, 1.0f);

    float *d_qkv = nullptr, *d_qn = nullptr, *d_kn = nullptr, *d_g = nullptr, *d_mod_out = nullptr;
    int32_t *d_perm = nullptr, *d_inv = nullptr;
    uint16_t *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    CK_CUDA(cudaMalloc(&d_qkv, h_qkv.size() * 4));
    CK_CUDA(cudaMalloc(&d_qn, h_qn.size() * 4));
    CK_CUDA(cudaMalloc(&d_kn, h_kn.size() * 4));
    CK_CUDA(cudaMalloc(&d_g, h_g.size() * 4));
    CK_CUDA(cudaMalloc(&d_mod_out, static_cast<size_t>(S) * Hq * D * 4));
    CK_CUDA(cudaMalloc(&d_perm, S * 4));
    CK_CUDA(cudaMalloc(&d_inv, S * 4));
    CK_CUDA(cudaMalloc(&d_q, static_cast<size_t>(S) * Hq * D * 2));
    CK_CUDA(cudaMalloc(&d_k, static_cast<size_t>(S) * Hkv * D * 2));
    CK_CUDA(cudaMalloc(&d_v, static_cast<size_t>(S) * Hkv * D * 2));

    CK_CUDA(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 4, cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_qn, h_qn.data(), h_qn.size() * 4, cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_kn, h_kn.data(), h_kn.size() * 4, cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_g, h_g.data(), h_g.size() * 4, cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_perm, h_perm.data(), S * 4, cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(d_inv, h_inv.data(), S * 4, cudaMemcpyHostToDevice));

    qkv_norm_rope_scatter(d_qkv, d_qn, d_kn, d_rope, d_inv, S, Hq, Hkv, D, kRopeDim, 3, 40, 24, 32, 1e-6f, d_q, d_k, d_v, nullptr);
    attn_gate_gather_f32(d_q, d_g, d_perm, S, Hq, D, d_mod_out, nullptr);
    CK_CUDA(cudaDeviceSynchronize());

    std::vector<float> got_rope(static_cast<size_t>(S) * kRopeDim);
    CK_CUDA(cudaMemcpy(got_rope.data(), d_rope, got_rope.size() * 4, cudaMemcpyDeviceToHost));
    bool finite = true;
    for (float v : got_rope) finite = finite && std::isfinite(v);

    // Exact CPU reference for FourierRope(kRopeDim=96, multimodal=true): 4 axes x 12 bands -> [sin(48) | cos(48)]
    std::vector<float> ref_rope(static_cast<size_t>(S) * kRopeDim);
    constexpr int kBands = kRopeDim / 8;
    constexpr int kHalf = kRopeDim / 2;
    for (int t = 0; t < S; ++t) {
        const float* c = h_coords.data() + static_cast<size_t>(t) * 10;
        float pos[4] = {c[0], 0.0f, 0.0f, 0.0f};
        for (int a = 0; a < 3; ++a) {
            const float thw = c[1 + a], sz = c[4 + a], rf = c[7 + a];
            const float sc = (rf == 1.0f && sz == 1.0f) ? 1.0f : (rf - 1.0f) / (sz - 1.0f);
            const float ctr = (a == 0) ? 0.0f : (sz - 1.0f) * 0.5f;
            pos[1 + a] = (thw - ctr) * sc;
        }
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < kBands; ++b) {
                const float band = 1.0f / std::pow(10000.0f, static_cast<float>(b) / static_cast<float>(kBands));
                const float ang = pos[a] * band;
                ref_rope[static_cast<size_t>(t) * kRopeDim + a * kBands + b] = std::sin(ang);
                ref_rope[static_cast<size_t>(t) * kRopeDim + kHalf + a * kBands + b] = std::cos(ang);
            }
        }
    }
    const auto m_rope = compute_metrics(got_rope, ref_rope);

    // Verify partial RoPE on Q: [0..95] rotated by kRopeDim=96, [96..127] strictly unrotated
    std::vector<uint16_t> got_q_bf16(static_cast<size_t>(S) * Hq * D);
    CK_CUDA(cudaMemcpy(got_q_bf16.data(), d_q, got_q_bf16.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> got_q_rot, ref_q_rot, got_q_rest, ref_q_rest;
    const int qkv_ld = (Hq + 2 * Hkv) * D;
    for (int r = 0; r < S; ++r) {
        const int seq = h_inv[static_cast<size_t>(r)];
        const float* rp = ref_rope.data() + static_cast<size_t>(seq) * kRopeDim;
        for (int h = 0; h < 4; ++h) {
            const float* qr = h_qkv.data() + static_cast<size_t>(r) * qkv_ld + h * D;
            double ss = 0.0;
            for (int d = 0; d < D; ++d) ss += static_cast<double>(qr[d]) * qr[d];
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(D) + 1e-6));
            float qn[128];
            for (int d = 0; d < D; ++d) qn[d] = qr[d] * inv;
            const uint16_t* gq = got_q_bf16.data() + (static_cast<size_t>(seq) * Hq + h) * D;
            for (int d = 0; d < D; ++d) {
                const float gv = bf2f(gq[d]);
                if (d < kHalf) {
                    got_q_rot.push_back(gv);
                    ref_q_rot.push_back(qn[d] * rp[kHalf + d] - qn[d + kHalf] * rp[d]);
                } else if (d < kRopeDim) {
                    got_q_rot.push_back(gv);
                    ref_q_rot.push_back(qn[d] * rp[d] + qn[d - kHalf] * rp[d - kHalf]);
                } else {
                    got_q_rest.push_back(gv);
                    ref_q_rest.push_back(qn[d]);
                }
            }
        }
    }
    const auto m_qrot = compute_metrics(got_q_rot, ref_q_rot);
    const auto m_qrest = compute_metrics(got_q_rest, ref_q_rest);

    std::printf("[ops:sw7]  cos_sim=%.6f rel_l2=%.6f | rope96 cos=%.6f rel=%.6f | q_rot cos=%.6f | q_rest[96:128] cos=%.6f\n",
                m_sw.cos_sim, m_sw.rel_l2, m_rope.cos_sim, m_rope.rel_l2, m_qrot.cos_sim, m_qrest.cos_sim);

    cudaFree(d_coords); cudaFree(d_rope); cudaFree(d_gu); cudaFree(d_sw);
    cudaFree(d_qkv); cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_g); cudaFree(d_mod_out);
    cudaFree(d_perm); cudaFree(d_inv); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);

    return m_sw.cos_sim >= 0.99999 && finite && m_rope.cos_sim >= 0.999999 && m_rope.rel_l2 < 1e-4 &&
           m_qrot.cos_sim >= 0.9999 && m_qrest.cos_sim >= 0.9999;
}

}  // namespace


namespace {

bool run_block_parity_cli(const std::string& pack_path, int layer_idx,
                          const std::string& in_path, const std::string& out_path) {
    basalt::core::ModelFile mf;
    std::string err;
    if (!mf.open(pack_path, err, true)) {
        std::fprintf(stderr, "ModelFile open failed: %s\n", err.c_str());
        return false;
    }
    const auto* dense_sec = mf.find("dense");
    if (!dense_sec) {
        std::fprintf(stderr, "missing dense section\n");
        return false;
    }
    std::vector<uint8_t> d_idx_raw;
    if (!mf.read("dense.index", d_idx_raw, err)) {
        std::fprintf(stderr, "read dense.index failed: %s\n", err.c_str());
        return false;
    }
    std::map<std::string, DenseIndexEntry> d_index;
    std::string d_idx_str(reinterpret_cast<const char*>(d_idx_raw.data()), d_idx_raw.size());
    if (!parse_dense_index(d_idx_str, &d_index, &err)) {
        std::fprintf(stderr, "parse_dense_index failed: %s\n", err.c_str());
        return false;
    }

    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "cannot open input file: %s\n", in_path.c_str());
        return false;
    }
    int32_t hdr[5] = {};
    if (!ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) {
        std::fprintf(stderr, "failed reading input header\n");
        return false;
    }
    const int n_tokens = hdr[0];
    const int valid_tokens = hdr[1];
    const int mod_sizes[3] = {hdr[2], hdr[3], hdr[4]};
    std::vector<uint16_t> h_streams(static_cast<size_t>(n_tokens) * 4 * kHiddenSize);
    std::vector<float> h_rope(static_cast<size_t>(n_tokens) * kRopeDim);
    std::vector<int32_t> h_perm(static_cast<size_t>(n_tokens));
    ifs.read(reinterpret_cast<char*>(h_streams.data()), static_cast<std::streamsize>(h_streams.size() * 2));
    ifs.read(reinterpret_cast<char*>(h_rope.data()), static_cast<std::streamsize>(h_rope.size() * 4));
    ifs.read(reinterpret_cast<char*>(h_perm.data()), static_cast<std::streamsize>(h_perm.size() * 4));

    BlasContext blas;
    if (!blas.init(nullptr, &err)) {
        std::fprintf(stderr, "BlasContext init failed: %s\n", err.c_str());
        return false;
    }
    DitWorkspace ws;
    if (!ws.init(n_tokens, 512, &err)) {
        std::fprintf(stderr, "DitWorkspace init failed: %s\n", err.c_str());
        return false;
    }
    CK_CUDA(cudaMemcpy(ws.d_streams, h_streams.data(), h_streams.size() * 2, cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(ws.d_rope, h_rope.data(), h_rope.size() * 4, cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemcpy(ws.d_perm, h_perm.data(), h_perm.size() * 4, cudaMemcpyHostToDevice));

    const bool is_dense = (layer_idx == 0 || layer_idx == 1 || layer_idx == 38 || layer_idx == 39);
    cudaEvent_t t0, t1;
    CK_CUDA(cudaEventCreate(&t0));
    CK_CUDA(cudaEventCreate(&t1));

    if (is_dense) {
        std::vector<uint8_t> h_blob;
        DenseLayerOffsets off;
        if (!build_dense_layer_blob(d_index, dense_sec->path, dense_sec->offset, layer_idx, &h_blob, &off, &err)) {
            std::fprintf(stderr, "build_dense_layer_blob failed: %s\n", err.c_str());
            return false;
        }
        uint8_t* d_blob = nullptr;
        CK_CUDA(cudaMalloc(&d_blob, h_blob.size()));
        CK_CUDA(cudaMemcpy(d_blob, h_blob.data(), h_blob.size(), cudaMemcpyHostToDevice));
        CK_CUDA(cudaEventRecord(t0));
        if (!run_dense_layer(d_blob, off, blas, ws, n_tokens, mod_sizes, nullptr, 1, n_tokens, valid_tokens, nullptr, &err)) {
            std::fprintf(stderr, "run_dense_layer failed: %s\n", err.c_str());
            return false;
        }
        CK_CUDA(cudaEventRecord(t1));
        CK_CUDA(cudaEventSynchronize(t1));
        cudaFree(d_blob);
    } else {
        std::vector<uint8_t> e_lay_raw;
        if (!mf.read("experts.layout", e_lay_raw, err)) {
            std::fprintf(stderr, "read experts.layout failed: %s\n", err.c_str());
            return false;
        }
        basalt::core::Json e_lay;
        if (!basalt::core::parse_json(reinterpret_cast<const char*>(e_lay_raw.data()), e_lay_raw.size(), e_lay, err)) {
            std::fprintf(stderr, "parse experts.layout failed: %s\n", err.c_str());
            return false;
        }
        const auto* exp_sec = mf.find("experts");
        const auto* chunks_j = e_lay.get("chunks");
        const size_t head_bytes = static_cast<size_t>(e_lay.get("head_bytes")->u64());
        basalt::streaming::StreamerConfig scfg;
        scfg.pack_path = exp_sec->path;
        scfg.slot_bytes = head_bytes;
        scfg.pinned_prefix_chunks = 0;
        scfg.io_workers = 8;
        int base_slot = -1;
        for (size_t idx = 0; idx < chunks_j->items.size(); ++idx) {
            const auto& item = chunks_j->items[idx];
            if (static_cast<int>(item.get("layer")->i64()) == layer_idx && base_slot < 0) {
                base_slot = static_cast<int>(idx);
            }
            scfg.chunks.push_back(basalt::streaming::ChunkSpan{
                exp_sec->offset + item.get("offset")->u64(),
                item.get("aligned_bytes")->u64(),
                item.get("bytes")->u64(),
            });
        }
        if (base_slot < 0) {
            std::fprintf(stderr, "MoE layer %d not found in experts.layout\n", layer_idx);
            return false;
        }
        basalt::streaming::CyclicStreamer streamer;
        if (!streamer.init(scfg, err)) {
            std::fprintf(stderr, "CyclicStreamer init failed: %s\n", err.c_str());
            return false;
        }
        MhlMoeRunner moe_runner;
        MhlMoeConfig mcfg;
        mcfg.two_term = true;
        if (!moe_runner.init(mcfg, n_tokens, err)) {
            std::fprintf(stderr, "MhlMoeRunner init failed: %s\n", err.c_str());
            return false;
        }
        std::vector<uint8_t> h_blob;
        MoeLayerOffsets off;
        if (!build_moe_layer_blob(d_index, dense_sec->path, dense_sec->offset, layer_idx, &h_blob, &off, &err)) {
            std::fprintf(stderr, "build_moe_layer_blob failed: %s\n", err.c_str());
            return false;
        }
        uint8_t* d_blob = nullptr;
        CK_CUDA(cudaMalloc(&d_blob, h_blob.size()));
        CK_CUDA(cudaMemcpy(d_blob, h_blob.data(), h_blob.size(), cudaMemcpyHostToDevice));
        CK_CUDA(cudaEventRecord(t0));
        if (!run_moe_layer(layer_idx, d_blob, off, blas, moe_runner, streamer, base_slot,
                           ws, n_tokens, mod_sizes, nullptr, 1, n_tokens, valid_tokens, nullptr, nullptr, &err)) {
            std::fprintf(stderr, "run_moe_layer failed: %s\n", err.c_str());
            return false;
        }
        CK_CUDA(cudaEventRecord(t1));
        CK_CUDA(cudaEventSynchronize(t1));
        cudaFree(d_blob);
        moe_runner.shutdown();
        streamer.shutdown();
    }

    float ms = 0.0f;
    CK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
    size_t vfree = 0, vtotal = 0;
    cudaMemGetInfo(&vfree, &vtotal);
    std::printf("[block_parity] layer=%d n_tokens=%d elapsed=%.2f ms vram_used=%.2f MiB (ws=%.2f MiB)\n",
                layer_idx, n_tokens, ms,
                static_cast<double>(vtotal - vfree) / (1024.0 * 1024.0),
                static_cast<double>(ws.allocated_bytes()) / (1024.0 * 1024.0));

    CK_CUDA(cudaMemcpy(h_streams.data(), ws.d_streams, h_streams.size() * 2, cudaMemcpyDeviceToHost));
    std::ofstream ofs(out_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(h_streams.data()), static_cast<std::streamsize>(h_streams.size() * 2));
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    ws.destroy();
    return true;
}

}  // namespace

bool test_grid_limit_70k() {
    constexpr int kN = 70000;
    constexpr int kH = 64;
    uint16_t *d_si = nullptr, *d_br = nullptr, *d_hp = nullptr, *d_hr = nullptr, *d_so = nullptr;
    if (cudaMalloc(&d_si, static_cast<size_t>(kN) * 4 * kH * 2) != cudaSuccess ||
        cudaMalloc(&d_br, static_cast<size_t>(kN) * kH * 2) != cudaSuccess ||
        cudaMalloc(&d_hp, static_cast<size_t>(kN) * 4 * 2) != cudaSuccess ||
        cudaMalloc(&d_hr, static_cast<size_t>(kN) * 16 * 2) != cudaSuccess ||
        cudaMalloc(&d_so, static_cast<size_t>(kN) * 4 * kH * 2) != cudaSuccess) {
        return false;
    }
    cudaMemset(d_si, 0, static_cast<size_t>(kN) * 4 * kH * 2);
    cudaMemset(d_br, 0, static_cast<size_t>(kN) * kH * 2);
    cudaMemset(d_hp, 0, static_cast<size_t>(kN) * 4 * 2);
    cudaMemset(d_hr, 0, static_cast<size_t>(kN) * 16 * 2);
    mhc_post_bf16(d_si, d_br, d_hp, d_hr, kN, kH, d_so, nullptr);
    const cudaError_t ce = cudaDeviceSynchronize();
    cudaFree(d_si); cudaFree(d_br); cudaFree(d_hp); cudaFree(d_hr); cudaFree(d_so);
    std::printf("[ops:grid70k] mhc_post_bf16 n_tokens=%d status=%s\n", kN, cudaGetErrorString(ce));
    return ce == cudaSuccess;
}

int main(int argc, char** argv) {
    if (argc >= 6 && std::string(argv[1]) == "--block-parity") {
        const std::string pack = argv[2];
        const int layer = std::atoi(argv[3]);
        const std::string in_bin = argv[4];
        const std::string out_bin = argv[5];
        return run_block_parity_cli(pack, layer, in_bin, out_bin) ? 0 : 1;
    }
    if (!test_mhc_ops()) return 1;
    if (!test_flash_gqa_sink()) return 1;
    if (!test_rope_and_swiglu()) return 1;
    if (!test_grid_limit_70k()) return 1;
    std::printf("ALL MAGI-2 DiT ops parity checks PASSED\n");
    return 0;
}
