#include "diffusion/lora_manager.hpp"
#include "models/magi2/dit_blocks.hpp"
#include "models/magi2/mhl_moe.hpp"
#include "streaming/tier_planner.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

using basalt::diffusion::LoraManager;
using basalt::streaming::TierPlanRequest;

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

bool test_tier_planner() {
    for (int batch : {1, 2, 4}) {
        TierPlanRequest req;
        req.batch_size = batch;
        req.seq_len_per_clip = 17000;
        req.has_lora = true;
        // Activation budget scales roughly ~2.1 GiB base + 0.85 GiB per clip stream/attn
        req.workspace_bytes = (batch == 1) ? (2900ULL << 20)
                            : (batch == 2) ? (4400ULL << 20)
                                           : (7300ULL << 20);
        const auto plan = basalt::streaming::plan_magi2_tiers(req);
        std::printf("%s", basalt::streaming::format_tier_plan(plan, req).c_str());
        if (plan.vram_total_planned_bytes > plan.vram_budget_mib * 1024ULL * 1024ULL) {
            std::fprintf(stderr, "VRAM budget exceeded for batch=%d!\n", batch);
            return false;
        }
        if (plan.vram_safety_margin_bytes < 1024ULL * 1024ULL * 1024ULL && plan.gpu_total_mib >= 10000) {
            std::fprintf(stderr, "Insufficient safety margin for batch=%d!\n", batch);
            return false;
        }
    }
    return true;
}

bool test_synthetic_lora() {
    constexpr int M = 192;
    constexpr int K = 512;
    constexpr int N = 384;
    constexpr int R = 32;
    constexpr float scale = 1.0f;
    uint64_t rng = 999;

    std::vector<uint16_t> h_x(static_cast<size_t>(M) * K);
    std::vector<uint16_t> h_a(static_cast<size_t>(R) * K);
    std::vector<uint16_t> h_b(static_cast<size_t>(N) * R);
    std::vector<float> h_base(static_cast<size_t>(M) * N);
    for (auto& v : h_x) v = f2bf(det_rand(rng, 1.0f));
    for (auto& v : h_a) v = f2bf(det_rand(rng, 0.25f));
    for (auto& v : h_b) v = f2bf(det_rand(rng, 0.25f));
    for (auto& v : h_base) v = det_rand(rng, 0.5f);

    // CPU reference: tmp = X @ A^T (BF16), out = base + scale * (tmp @ B^T)
    std::vector<uint16_t> ref_tmp(static_cast<size_t>(M) * R);
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(bf2f(h_x[static_cast<size_t>(m) * K + k])) *
                       static_cast<double>(bf2f(h_a[static_cast<size_t>(r) * K + k]));
            }
            ref_tmp[static_cast<size_t>(m) * R + r] = f2bf(static_cast<float>(acc));
        }
    }
    std::vector<float> ref_out(static_cast<size_t>(M) * N);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int r = 0; r < R; ++r) {
                acc += static_cast<double>(bf2f(ref_tmp[static_cast<size_t>(m) * R + r])) *
                       static_cast<double>(bf2f(h_b[static_cast<size_t>(n) * R + r]));
            }
            ref_out[static_cast<size_t>(m) * N + n] = h_base[static_cast<size_t>(m) * N + n] + scale * static_cast<float>(acc);
        }
    }

    LoraManager lm;
    std::string err;
    if (!lm.init_single_test(2, 0, R, K, N, scale, h_a.data(), h_b.data(), &err)) {
        std::fprintf(stderr, "init_single_test failed: %s\n", err.c_str());
        return false;
    }

    uint16_t* d_x = nullptr;
    float* d_out = nullptr;
    cudaMalloc(&d_x, h_x.size() * 2);
    cudaMalloc(&d_out, h_base.size() * 4);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_out, h_base.data(), h_base.size() * 4, cudaMemcpyHostToDevice);

    if (!lm.apply(2, 0, d_x, M, N, K, d_out, nullptr, &err)) {
        std::fprintf(stderr, "LoraManager::apply failed: %s\n", err.c_str());
        return false;
    }
    cudaDeviceSynchronize();

    std::vector<float> got(h_base.size());
    cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost);

    double dot = 0.0, ng = 0.0, nr = 0.0, d2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        dot += double(got[i]) * ref_out[i];
        ng += double(got[i]) * got[i];
        nr += double(ref_out[i]) * ref_out[i];
        double df = double(got[i]) - ref_out[i];
        d2 += df * df;
    }
    const double cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr));
    const double rel_l2 = std::sqrt(d2) / std::sqrt(nr);
    std::printf("[lora:synth] cos_sim=%.6f rel_l2=%.6f\n", cos_sim, rel_l2);

    cudaFree(d_x);
    cudaFree(d_out);
    lm.destroy();
    return cos_sim >= 0.9999;
}

bool run_real_lora_cli(const std::string& lora_path, int layer, int mod_id,
                       const std::string& in_bin, const std::string& out_bin) {
    LoraManager lm;
    std::string err;
    if (!lm.load_safetensors(lora_path, 1.0f, 4096, &err)) {
        std::fprintf(stderr, "load_safetensors failed: %s\n", err.c_str());
        return false;
    }
    std::printf("[lora:load] pairs=%zu rank=%d scale=%.3f vram=%.2f MiB\n",
                lm.pair_count(), lm.rank(), lm.scale(),
                static_cast<double>(lm.vram_bytes()) / (1024.0 * 1024.0));

    std::ifstream ifs(in_bin, std::ios::binary);
    int32_t dims[3] = {};
    ifs.read(reinterpret_cast<char*>(dims), sizeof(dims));
    const int M = dims[0], K = dims[1], N = dims[2];
    std::vector<uint16_t> h_x(static_cast<size_t>(M) * K);
    ifs.read(reinterpret_cast<char*>(h_x.data()), static_cast<std::streamsize>(h_x.size() * 2));

    uint16_t* d_x = nullptr;
    float* d_out = nullptr;
    cudaMalloc(&d_x, h_x.size() * 2);
    cudaMalloc(&d_out, static_cast<size_t>(M) * N * 4);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, static_cast<size_t>(M) * N * 4);

    if (!lm.apply(layer, mod_id, d_x, M, N, K, d_out, nullptr, &err)) {
        std::fprintf(stderr, "apply failed: %s\n", err.c_str());
        return false;
    }
    cudaDeviceSynchronize();
    std::vector<float> got(static_cast<size_t>(M) * N);
    cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost);
    std::ofstream ofs(out_bin, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(got.data()), static_cast<std::streamsize>(got.size() * 4));
    cudaFree(d_x);
    cudaFree(d_out);
    lm.destroy();
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 7 && std::string(argv[1]) == "--lora-parity") {
        return run_real_lora_cli(argv[2], std::atoi(argv[3]), std::atoi(argv[4]), argv[5], argv[6]) ? 0 : 1;
    }
    if (!test_tier_planner()) return 1;
    if (!test_synthetic_lora()) return 1;
    std::printf("ALL tier planner + LoRA tests PASSED\n");
    return 0;
}
