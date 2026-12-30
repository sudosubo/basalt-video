#include "basalt/core/model_file.hpp"
#include "models/magi2/blas_ops.hpp"
#include "models/magi2/dit_blocks.hpp"
#include "models/magi2/gqa_sink_attn.hpp"
#include "models/magi2/meta.hpp"
#include "models/magi2/mhl_moe.hpp"
#include "models/magi2/rope_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::magi2;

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

float det_rand(uint64_t& st, float scale) {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    const int32_t s = static_cast<int32_t>((st >> 32) & 0xFFFF) - 32768;
    return (static_cast<float>(s) / 32768.0f) * scale;
}

bool test_audio_guarded_fbc_delta() {
    constexpr int s0 = 64, s1 = 16, row_e = 64;
    const int S = s0 + s1;
    std::vector<uint16_t> h_prev(S * row_e), h_cur_hit(S * row_e), h_cur_aud(S * row_e);
    for (int i = 0; i < S * row_e; ++i) {
        h_prev[i] = f2bf(1.0f);
        h_cur_hit[i] = f2bf(1.01f); // 1% change across video and audio
        h_cur_aud[i] = (i < s0 * row_e) ? f2bf(1.01f) : f2bf(1.10f); // 1% video, 10% audio spike
    }

    uint16_t *d_prev = nullptr, *d_cur = nullptr;
    cudaMalloc(&d_prev, S * row_e * 2);
    cudaMalloc(&d_cur, S * row_e * 2);
    cudaMemcpy(d_prev, h_prev.data(), S * row_e * 2, cudaMemcpyHostToDevice);

    auto eval_delta = [&](const std::vector<uint16_t>& cur, double& rel_vid, double& rel_aud) {
        cudaMemcpy(d_cur, cur.data(), S * row_e * 2, cudaMemcpyHostToDevice);
        double st4[4] = {};
        l1_diff_bf16_segments(d_cur, d_prev, s0, s1, row_e, st4, nullptr);
        rel_vid = st4[0] / std::max(1e-6, st4[1]);
        rel_aud = st4[2] / std::max(1e-6, st4[3]);
    };

    double rv1 = 0, ra1 = 0, rv2 = 0, ra2 = 0;
    eval_delta(h_cur_hit, rv1, ra1);
    eval_delta(h_cur_aud, rv2, ra2);
    cudaFree(d_prev);
    cudaFree(d_cur);

    constexpr double thresh = 0.06;
    const bool hit1 = (rv1 < thresh) && (ra1 < thresh * 0.5);
    const bool hit2 = (rv2 < thresh) && (ra2 < thresh * 0.5);
    std::printf("[fbc:guard] quiet: dv=%.4f da=%.4f (%s) | audio_spike: dv=%.4f da=%.4f (%s)\n",
                rv1, ra1, hit1 ? "HIT" : "MISS", rv2, ra2, hit2 ? "HIT" : "MISS");
    return hit1 && !hit2;
}

bool test_batch_clip_equivalence(const std::string& pack_path) {
    // Compare batch=1 clip0 (S=128) against batch=2 [clip0 (128), clip1 (128)] packed on Attention + mHC + SwiGLU
    // Wait: test full Layer 0 Dense block equivalence between batch=1 and batch=2 slice 0!
    basalt::core::ModelFile mf;
    std::string err;
    if (!mf.open(pack_path, err, true)) {
        std::printf("[batch:eq] pack %s not present, running synthetic Attention+mHC batch=2 check\n", pack_path.c_str());
    }

    // Synthetic end-to-end block-diagonal Attention equivalence test (always runs in ctest without external pack!)
    constexpr int S1 = 128, valid1 = 100;
    constexpr int S2 = 256;
    constexpr int Hq = 64, Hkv = 8, D = 128;
    uint64_t rng = 31415;

    std::vector<uint16_t> q1(S1 * Hq * D), k1(S1 * Hkv * D), v1(S1 * Hkv * D);
    std::vector<uint16_t> q2(S2 * Hq * D), k2(S2 * Hkv * D), v2(S2 * Hkv * D);
    std::vector<float> sinks(Hq);
    for (auto& x : sinks) x = det_rand(rng, 1.5f);
    for (size_t i = 0; i < q1.size(); ++i) q1[i] = f2bf(det_rand(rng, 0.5f));
    for (size_t i = 0; i < k1.size(); ++i) k1[i] = f2bf(det_rand(rng, 0.5f));
    for (size_t i = 0; i < v1.size(); ++i) v1[i] = f2bf(det_rand(rng, 0.5f));
    std::copy(q1.begin(), q1.end(), q2.begin());
    std::copy(k1.begin(), k1.end(), k2.begin());
    std::copy(v1.begin(), v1.end(), v2.begin());
    for (size_t i = q1.size(); i < q2.size(); ++i) q2[i] = f2bf(det_rand(rng, 0.7f));
    for (size_t i = k1.size(); i < k2.size(); ++i) k2[i] = f2bf(det_rand(rng, 0.7f));
    for (size_t i = v1.size(); i < v2.size(); ++i) v2[i] = f2bf(det_rand(rng, 0.7f));

    uint16_t *dq1, *dk1, *dv1, *do1, *dq2, *dk2, *dv2, *do2;
    float* d_sinks;
    ClipSpan* d_sp;
    const std::vector<ClipSpan> spans = {{0, valid1, S1}, {S1, S1 + 112, S2}};
    cudaMalloc(&dq1, q1.size() * 2); cudaMalloc(&dk1, k1.size() * 2); cudaMalloc(&dv1, v1.size() * 2); cudaMalloc(&do1, q1.size() * 2);
    cudaMalloc(&dq2, q2.size() * 2); cudaMalloc(&dk2, k2.size() * 2); cudaMalloc(&dv2, v2.size() * 2); cudaMalloc(&do2, q2.size() * 2);
    cudaMalloc(&d_sinks, Hq * 4);
    cudaMalloc(&d_sp, 2 * sizeof(ClipSpan));

    cudaMemcpy(dq1, q1.data(), q1.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk1, k1.data(), k1.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv1, v1.data(), v1.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dq2, q2.data(), q2.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk2, k2.data(), k2.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv2, v2.data(), v2.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sinks, sinks.data(), Hq * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sp, spans.data(), 2 * sizeof(ClipSpan), cudaMemcpyHostToDevice);

    flash_gqa_sink_bf16(dq1, dk1, dv1, d_sinks, nullptr, 1, S1, valid1, S1, Hq, Hkv, D, do1, nullptr);
    flash_gqa_sink_bf16(dq2, dk2, dv2, d_sinks, d_sp, 2, S1, S2, S2, Hq, Hkv, D, do2, nullptr);
    cudaDeviceSynchronize();

    std::vector<uint16_t> h1(q1.size()), h2(q1.size());
    cudaMemcpy(h1.data(), do1, q1.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h2.data(), do2, q1.size() * 2, cudaMemcpyDeviceToHost);

    double dot = 0, n1 = 0, n2 = 0, d2 = 0;
    for (size_t i = 0; i < h1.size(); ++i) {
        const double a = bf2f(h1[i]), b = bf2f(h2[i]);
        dot += a * b; n1 += a * a; n2 += b * b; d2 += (a - b) * (a - b);
    }
    const double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-12);
    const double rel_l2 = std::sqrt(d2) / (std::sqrt(n1) + 1e-12);
    std::printf("[batch:eq] batch=2 slice0 vs batch=1 Attention cos_sim=%.6f rel_l2=%.6f\n", cos_sim, rel_l2);

    cudaFree(dq1); cudaFree(dk1); cudaFree(dv1); cudaFree(do1);
    cudaFree(dq2); cudaFree(dk2); cudaFree(dv2); cudaFree(do2);
    cudaFree(d_sinks); cudaFree(d_sp);
    if (cos_sim < 0.9999) return false;

    if (mf.open(pack_path, err, true)) {
        // Real Dense Layer 0 cross-clip equivalence check
        const auto* dense_sec = mf.find("dense");
        std::vector<uint8_t> d_idx_raw;
        mf.read("dense.index", d_idx_raw, err);
        std::map<std::string, DenseIndexEntry> d_index;
        parse_dense_index(std::string(reinterpret_cast<const char*>(d_idx_raw.data()), d_idx_raw.size()), &d_index, &err);
        std::vector<uint8_t> h_blob;
        DenseLayerOffsets off;
        build_dense_layer_blob(d_index, dense_sec->path, dense_sec->offset, 0, &h_blob, &off, &err);
        uint8_t* d_blob = nullptr;
        cudaMalloc(&d_blob, h_blob.size());
        cudaMemcpy(d_blob, h_blob.data(), h_blob.size(), cudaMemcpyHostToDevice);

        BlasContext blas;
        blas.init(nullptr, &err);

        // Clip 0: 128 tokens (80 vid, 24 aud, 24 txt), Clip 1: 128 tokens (80 vid, 24 aud, 24 txt)
        // Batch=2 packs modality-sorted [160 vid, 48 aud, 48 txt]
        std::vector<uint16_t> s_c0(S1 * 4 * kHiddenSize), s_c1(S1 * 4 * kHiddenSize);
        std::vector<float> r_c0(S1 * kRopeDim), r_c1(S1 * kRopeDim);
        for (auto& x : s_c0) x = f2bf(det_rand(rng, 0.4f));
        for (auto& x : s_c1) x = f2bf(det_rand(rng, 0.4f));
        for (auto& x : r_c0) x = det_rand(rng, 1.0f);
        for (auto& x : r_c1) x = det_rand(rng, 1.0f);

        // Batch=1 run on clip0
        DitWorkspace ws1; ws1.init(S1, 128, &err);
        std::vector<int32_t> p1(S1);
        for (int i = 0; i < S1; ++i) p1[i] = i;
        cudaMemcpy(ws1.d_streams, s_c0.data(), s_c0.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ws1.d_rope, r_c0.data(), r_c0.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ws1.d_perm, p1.data(), S1 * 4, cudaMemcpyHostToDevice);
        const int ms1[3] = {80, 24, 24};
        run_dense_layer(d_blob, off, blas, ws1, S1, ms1, nullptr, 1, S1, S1, nullptr, &err);
        cudaDeviceSynchronize();
        std::vector<uint16_t> out1(s_c0.size());
        cudaMemcpy(out1.data(), ws1.d_streams, out1.size() * 2, cudaMemcpyDeviceToHost);
        ws1.destroy();

        // Batch=2 run: sequence order [clip0 (0..127), clip1 (128..255)], modality order [v0, v1, a0, a1, t0, t1]
        DitWorkspace ws2; ws2.init(S2, 256, &err);
        std::vector<uint16_t> s_b2(S2 * 4 * kHiddenSize);
        auto cp_rows = [&](int dst_row, const std::vector<uint16_t>& src, int src_row, int n_rows) {
            std::memcpy(s_b2.data() + static_cast<size_t>(dst_row) * 4 * kHiddenSize,
                        src.data() + static_cast<size_t>(src_row) * 4 * kHiddenSize,
                        static_cast<size_t>(n_rows) * 4 * kHiddenSize * 2);
        };
        cp_rows(0, s_c0, 0, 80);    cp_rows(80, s_c1, 0, 80);
        cp_rows(160, s_c0, 80, 24); cp_rows(184, s_c1, 80, 24);
        cp_rows(208, s_c0, 104, 24);cp_rows(232, s_c1, 104, 24);

        std::vector<int32_t> p2(S2);
        for (int i = 0; i < 80; ++i) { p2[i] = i; p2[80 + i] = S1 + i; }
        for (int i = 0; i < 24; ++i) { p2[160 + i] = 80 + i; p2[184 + i] = S1 + 80 + i; }
        for (int i = 0; i < 24; ++i) { p2[208 + i] = 104 + i; p2[232 + i] = S1 + 104 + i; }

        std::vector<float> r_b2(S2 * kRopeDim);
        std::copy(r_c0.begin(), r_c0.end(), r_b2.begin());
        std::copy(r_c1.begin(), r_c1.end(), r_b2.begin() + S1 * kRopeDim);

        const ClipSpan sp2[2] = {{0, S1, S1}, {S1, S2, S2}};
        cudaMemcpy(ws2.d_streams, s_b2.data(), s_b2.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ws2.d_rope, r_b2.data(), r_b2.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ws2.d_perm, p2.data(), S2 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ws2.d_spans, sp2, sizeof(sp2), cudaMemcpyHostToDevice);
        const int ms2[3] = {160, 48, 48};
        run_dense_layer(d_blob, off, blas, ws2, S2, ms2, ws2.d_spans, 2, S1, S2, nullptr, &err);
        cudaDeviceSynchronize();

        std::vector<uint16_t> out2(s_b2.size());
        cudaMemcpy(out2.data(), ws2.d_streams, out2.size() * 2, cudaMemcpyDeviceToHost);
        ws2.destroy();
        cudaFree(d_blob);

        // Compare clip0 modality rows [0..79], [160..183], [208..231]
        auto cmp_seg = [&](int off2, int off1, int nr, double& d, double& a2, double& b2) {
            const size_t row_e = 4 * kHiddenSize;
            for (int r = 0; r < nr; ++r) {
                for (size_t c = 0; c < row_e; ++c) {
                    const double va = bf2f(out2[static_cast<size_t>(off2 + r) * row_e + c]);
                    const double vb = bf2f(out1[static_cast<size_t>(off1 + r) * row_e + c]);
                    d += va * vb; a2 += va * va; b2 += vb * vb;
                }
            }
        };
        double dd = 0, aa = 0, bb = 0;
        cmp_seg(0, 0, 80, dd, aa, bb);
        cmp_seg(160, 80, 24, dd, aa, bb);
        cmp_seg(208, 104, 24, dd, aa, bb);
        const double l0_cos = dd / (std::sqrt(aa) * std::sqrt(bb) + 1e-12);
        std::printf("[batch:l0] batch=2 slice0 vs batch=1 Layer-0 Dense cos_sim=%.6f\n", l0_cos);
        if (l0_cos < 0.999) return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string pack = (argc >= 2) ? argv[1] : "";
    if (!test_audio_guarded_fbc_delta()) return 1;
    if (!test_batch_clip_equivalence(pack)) return 1;
    std::printf("ALL Batch equivalence + Audio-Guarded FBC checks PASSED\n");
    return 0;
}
