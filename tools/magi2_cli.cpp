#include "diffusion/euler_sampler.hpp"
#include "models/magi2/magi2_engine.hpp"
#include "models/magi2/meta.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::magi2;

void build_synthetic_cond(int batch_size, int seq_len, uint64_t seed, Magi2Conditioning* out) {
    out->n_tokens = batch_size * seq_len;
    out->valid_tokens = out->n_tokens;
    out->latents.resize(static_cast<size_t>(out->n_tokens) * 64);
    out->coords.resize(static_cast<size_t>(out->n_tokens) * 10);
    out->modality.resize(static_cast<size_t>(out->n_tokens));
    out->hold_mask.assign(static_cast<size_t>(out->n_tokens), 0);
    out->spans.clear();

    std::mt19937_64 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    for (float& v : out->latents) v = norm(rng);

    int n_text_total = 0;
    for (int b = 0; b < batch_size; ++b) {
        const int base = b * seq_len;
        const int valid = seq_len - 32;
        const int s_vid = (seq_len * 9) / 10;
        const int s_aud = (seq_len * 6) / 100;
        for (int i = 0; i < seq_len; ++i) {
            const int g = base + i;
            uint8_t m = 2;
            if (i < s_vid) m = 0;
            else if (i < s_vid + s_aud) m = 1;
            else n_text_total++;
            out->modality[static_cast<size_t>(g)] = m;
            float* c = out->coords.data() + static_cast<size_t>(g) * 10;
            c[0] = static_cast<float>(i);
            c[1] = static_cast<float>(i % 24);
            c[2] = static_cast<float>((i / 24) % 32);
            c[3] = static_cast<float>((i / 768) % 32);
            c[4] = 24.0f; c[5] = 32.0f; c[6] = 32.0f;
            c[7] = 24.0f; c[8] = 32.0f; c[9] = 32.0f;
        }
        out->spans.push_back(ClipSpan{base, base + valid, base + seq_len});
    }
    out->text.assign(static_cast<size_t>(n_text_total) * 5120, 0.01f);
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s --pack PATH [options]\n"
        "  --lora PATH                Optional DMD2 Turbo LoRA (.safetensors)\n"
        "  --lora-strength F          LoRA multiplier (default 1.0)\n"
        "  --cond-in PATH             Input conditioning (.safetensors)\n"
        "  --latents-out PATH         Output denoised latents (.safetensors)\n"
        "  --steps N                  Denoising steps (default 6)\n"
        "  --video-shift F            Video flow-matching shift (default 7.0)\n"
        "  --audio-shift F            Audio flow-matching shift (default 3.0)\n"
        "  --seed N                   Deterministic RNG seed (default 42)\n"
        "  --batch N                  Clips per batch 1..4 (default 1)\n"
        "  --seq-len N                Tokens per clip in bench mode (default 17000)\n"
        "  --vram-budget-mib N        VRAM cap in MiB (0 = auto total - 1024)\n"
        "  --ram-budget-gib F         Host RAM cap in GiB (0 = auto avail - 8)\n"
        "  --pinned-heads N           Override pinned MoE heads (-1 = auto)\n"
        "  --bench-40layer-cyclic     Cycle L0/L1/L2 pack across 40 layers with real O_DIRECT reads\n"
        "  --fbc                      Enable Audio-Guarded First-Block Cache\n"
        "  --fbc-threshold F          FBC relative L1 threshold (default 0.06)\n"
        "  --profile                  Print detailed step/stage timings\n",
        prog);
}

}  // namespace

int main(int argc, char** argv) {
    Magi2EngineConfig cfg;
    basalt::diffusion::DualEulerConfig euler;
    std::string cond_in, latents_out;
    int seq_len = 17000;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) cfg.pack_path = argv[++i];
        else if (a == "--lora" && i + 1 < argc) cfg.lora_path = argv[++i];
        else if (a == "--lora-strength" && i + 1 < argc) cfg.lora_strength = std::strtof(argv[++i], nullptr);
        else if (a == "--cond-in" && i + 1 < argc) cond_in = argv[++i];
        else if (a == "--latents-out" && i + 1 < argc) latents_out = argv[++i];
        else if (a == "--steps" && i + 1 < argc) euler.steps = std::atoi(argv[++i]);
        else if (a == "--video-shift" && i + 1 < argc) euler.video_shift = std::strtof(argv[++i], nullptr);
        else if (a == "--audio-shift" && i + 1 < argc) euler.audio_shift = std::strtof(argv[++i], nullptr);
        else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--batch" && i + 1 < argc) cfg.batch_size = std::atoi(argv[++i]);
        else if (a == "--seq-len" && i + 1 < argc) seq_len = std::atoi(argv[++i]);
        else if (a == "--vram-budget-mib" && i + 1 < argc) cfg.vram_budget_mib = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--ram-budget-gib" && i + 1 < argc) cfg.ram_budget_gib = std::strtod(argv[++i], nullptr);
        else if (a == "--pinned-heads" && i + 1 < argc) cfg.pinned_moe_heads_override = std::atoi(argv[++i]);
        else if (a == "--bench-40layer-cyclic") cfg.bench_40layer_cyclic = true;
        else if (a == "--fbc") cfg.fbc_enabled = true;
        else if (a == "--fbc-threshold" && i + 1 < argc) cfg.fbc_threshold = std::strtof(argv[++i], nullptr);
        else if (a == "--dense-terms" && i + 1 < argc) cfg.dense_terms = std::clamp(std::atoi(argv[++i]), 2, 3);
        else if (a == "--profile") cfg.profile = true;
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
    }

    if (cfg.pack_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    Magi2Conditioning cond;
    std::string err;
    if (!cond_in.empty()) {
        if (!load_conditioning_safetensors(cond_in, &cond, &err)) {
            std::fprintf(stderr, "Error: %s\n", err.c_str());
            return 1;
        }
        cfg.max_tokens = std::max(cfg.max_tokens, cond.n_tokens / std::max(1, cfg.batch_size) + 64);
    } else {
        cfg.max_tokens = seq_len;
        build_synthetic_cond(cfg.batch_size, seq_len, seed, &cond);
    }

    Magi2Engine engine;
    if (!engine.init(cfg, &err)) {
        std::fprintf(stderr, "Engine init failed: %s\n", err.c_str());
        return 1;
    }

    std::vector<Magi2StepMetrics> metrics;
    if (!engine.sample(cond, euler, &metrics, &err)) {
        std::fprintf(stderr, "Sampling failed: %s\n", err.c_str());
        return 1;
    }

    double sum_ms = 0.0, sum_dense = 0.0, sum_moe = 0.0, sum_nvme = 0.0, sum_h2d = 0.0, peak_vram = 0.0;
    for (const auto& sm : metrics) {
        sum_ms += sm.total_ms;
        sum_dense += sm.dense_ms;
        sum_moe += sm.moe_routed_wall_ms;
        sum_nvme += sm.moe_nvme_ms;
        sum_h2d += sm.moe_h2d_ms;
        peak_vram = std::max(peak_vram, sm.peak_vram_gib);
    }
    const double n = std::max(1.0, static_cast<double>(metrics.size()));
    std::printf("[basalt-magi2] steps=%d batch=%d tokens=%d | avg_step=%.2f ms (%.2f s) | total=%.2f s (%.2f s/clip) | "
                "dense=%.1f ms moe=%.1f ms nvme=%.1f ms h2d=%.1f ms | peak_vram=%.2f GiB\n",
                euler.steps, cfg.batch_size, cond.n_tokens,
                sum_ms / n, (sum_ms / n) / 1000.0, sum_ms / 1000.0,
                (sum_ms / 1000.0) / std::max(1, cfg.batch_size),
                sum_dense / n, sum_moe / n, sum_nvme / n, sum_h2d / n, peak_vram);

    if (!latents_out.empty()) {
        if (!save_latents_safetensors(latents_out, cond.latents, cond.n_tokens, 64, &err)) {
            std::fprintf(stderr, "Save latents failed: %s\n", err.c_str());
            return 1;
        }
    }
    engine.shutdown();
    return 0;
}
