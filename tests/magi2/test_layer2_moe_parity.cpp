#include "basalt/core/model_file.hpp"
#include "basalt/platform/direct_file.hpp"
#include "models/magi2/meta.hpp"
#include "models/magi2/mhl_moe.hpp"
#include "streaming/cyclic_streamer.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::magi2;

// Pack deterministic unit/small block_nvfp4 weights for CPU reference test (E2M1 code 2 = 1.0, UE4M3 0x38 = 1.0)
void fill_unit_expert(uint8_t* blob, int d_head, int d_expert, float s_gu, float s_dn) {
    const size_t gu_row = static_cast<size_t>(d_head) / 64 * 36;
    const size_t dn_row = static_cast<size_t>(d_expert) / 64 * 36;
    auto fill_mat = [](uint8_t* dst, int rows, int cols, uint8_t code) {
        const size_t nb = static_cast<size_t>(cols) / 64;
        const uint8_t byte_val = static_cast<uint8_t>(code | (code << 4));
        for (int r = 0; r < rows; ++r) {
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* blk = dst + (static_cast<size_t>(r) * nb + b) * 36;
                std::memset(blk, 0x38, 4); // UE4M3 1.0
                std::memset(blk + 4, byte_val, 32);
            }
        }
    };
    fill_mat(blob, d_expert, d_head, 2);                                   // gate = +1.0
    fill_mat(blob + static_cast<size_t>(d_expert) * gu_row, d_expert, d_head, 1); // up = +0.5
    fill_mat(blob + static_cast<size_t>(2 * d_expert) * gu_row, d_head, d_expert, 2); // down = +1.0
    float* tail = reinterpret_cast<float*>(blob + static_cast<size_t>(2 * d_expert) * gu_row +
                                           static_cast<size_t>(d_head) * dn_row);
    tail[0] = s_gu;
    tail[1] = s_gu;
    tail[2] = s_dn;
    tail[3] = 0.0f;
}

bool run_synthetic_parity() {
    constexpr int S = 64;
    constexpr int E = 256;
    constexpr int H = 16;
    MhlMoeConfig cfg;
    cfg.two_term = true;

    const size_t exp_b = expert_blob_bytes(kMoeHeadDim, kMoeExpertFf);
    const size_t head_b = head_blob_bytes(E, kMoeHeadDim, kMoeExpertFf);

    std::vector<uint8_t> h_blob(head_b, 0);
    for (int e = 0; e < E; ++e) {
        fill_unit_expert(h_blob.data() + static_cast<size_t>(e) * exp_b, kMoeHeadDim, kMoeExpertFf, 0.01f, 0.01f);
    }
    std::vector<float> h_rw(E * kMoeHeadDim, 0.0f);
    std::vector<float> h_rb(E, 0.0f);
    for (int e = 0; e < 8; ++e) h_rb[e] = 10.0f - static_cast<float>(e);

    std::vector<float> h_x(S * H * kMoeHeadDim, 0.0f);
    for (int s = 0; s < S; ++s) {
        for (int d = 0; d < kMoeHeadDim; ++d) {
            h_x[static_cast<size_t>(s) * H * kMoeHeadDim + d] = ((s + d) % 5 == 0) ? 0.5f : -0.25f;
        }
    }

    // Reference for head 0
    std::vector<float> ref(S * kMoeHeadDim, 0.0f);
    for (int s = 0; s < S; ++s) {
        double dot_x = 0.0;
        for (int d = 0; d < kMoeHeadDim; ++d) dot_x += h_x[static_cast<size_t>(s) * H * kMoeHeadDim + d];
        const double g = std::min(dot_x * 1.0 * 0.01, 7.0);
        const double u = std::clamp(dot_x * 0.5 * 0.01, -7.0, 7.0);
        const double h_val = (g / (1.0 + std::exp(-1.702 * g))) * (u + 1.0);
        const double y_val = h_val * kMoeExpertFf * 0.01 * kRouteScale;
        for (int d = 0; d < kMoeHeadDim; ++d) ref[static_cast<size_t>(s) * kMoeHeadDim + d] = static_cast<float>(y_val);
    }

    float *d_x = nullptr, *d_rw = nullptr, *d_rb = nullptr, *d_out = nullptr;
    uint8_t* d_blob = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_rw, h_rw.size() * sizeof(float));
    cudaMalloc(&d_rb, h_rb.size() * sizeof(float));
    cudaMalloc(&d_out, h_x.size() * sizeof(float));
    cudaMalloc(&d_blob, head_b);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rb, h_rb.data(), h_rb.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, h_x.size() * sizeof(float));
    cudaMemcpy(d_blob, h_blob.data(), head_b, cudaMemcpyHostToDevice);

    MhlMoeRunner runner;
    std::string err;
    if (!runner.init(cfg, S, err)) {
        std::printf("runner init failed: %s\n", err.c_str());
        return false;
    }
    cudaStream_t cs = nullptr;
    cudaStreamCreate(&cs);
    if (!runner.run_head(0, S, d_x, d_rw, d_rb, d_blob, d_out, cs, err)) {
        std::printf("run_head failed: %s\n", err.c_str());
        return false;
    }
    cudaStreamSynchronize(cs);

    std::vector<float> got(S * H * kMoeHeadDim);
    cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);

    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int s = 0; s < S; ++s) {
        for (int d = 0; d < kMoeHeadDim; ++d) {
            const double a = got[static_cast<size_t>(s) * H * kMoeHeadDim + d];
            const double b = ref[static_cast<size_t>(s) * kMoeHeadDim + d];
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    cudaStreamDestroy(cs);
    runner.shutdown();
    cudaFree(d_x); cudaFree(d_rw); cudaFree(d_rb); cudaFree(d_out); cudaFree(d_blob);
    std::printf("test_layer2_moe_parity (synthetic): cos_sim=%.6f\n", cos_sim);
    return cos_sim >= 0.995;
}

bool read_dense_tensor(const basalt::core::ModelFile& mf, const basalt::core::Json& dense_idx,
                       const std::string& name, std::vector<float>& out, std::string& err) {
    const auto* sec = mf.find("dense");
    if (!sec) { err = "missing dense section"; return false; }
    for (const auto& item : dense_idx.items) {
        const auto* nm = item.get("name");
        if (nm && nm->s == name) {
            const uint64_t off = item.get("offset")->u64();
            const uint64_t nb = item.get("bytes")->u64();
            out.resize(nb / sizeof(float));
            basalt::core::FileRange r(sec->path, sec->offset + off, nb, mf.file());
            return basalt::core::read_range_at(r, 0, out.data(), nb, err);
        }
    }
    err = "tensor not found in dense.index: " + name;
    return false;
}

bool run_pack_parity(const std::string& pack_path, int n_tokens, const std::string& in_path,
                     const std::string& out_path, bool two_term, size_t pinned_heads) {
    basalt::core::ModelFile mf;
    std::string err;
    if (!mf.open(pack_path, err, true)) {
        std::printf("ModelFile open failed: %s\n", err.c_str());
        return false;
    }
    std::vector<uint8_t> d_idx_raw, e_lay_raw;
    if (!mf.read("dense.index", d_idx_raw, err) || !mf.read("experts.layout", e_lay_raw, err)) {
        std::printf("read index/layout failed: %s\n", err.c_str());
        return false;
    }
    basalt::core::Json d_idx, e_lay;
    if (!basalt::core::parse_json(reinterpret_cast<const char*>(d_idx_raw.data()), d_idx_raw.size(), d_idx, err) ||
        !basalt::core::parse_json(reinterpret_cast<const char*>(e_lay_raw.data()), e_lay_raw.size(), e_lay, err)) {
        std::printf("parse index/layout failed: %s\n", err.c_str());
        return false;
    }

    std::vector<float> h_rw, h_rb;
    if (!read_dense_tensor(mf, d_idx, "block.layers.2.mlp.moe_mlp.router.weight", h_rw, err) ||
        !read_dense_tensor(mf, d_idx, "block.layers.2.mlp.moe_mlp.router.expert_bias", h_rb, err)) {
        std::printf("read router failed: %s\n", err.c_str());
        return false;
    }

    const size_t x_elems = static_cast<size_t>(n_tokens) * kSplitMergeSize;
    std::vector<float> h_x(x_elems);
    if (!in_path.empty()) {
        std::ifstream ifs(in_path, std::ios::binary);
        if (!ifs.read(reinterpret_cast<char*>(h_x.data()), static_cast<std::streamsize>(x_elems * sizeof(float)))) {
            std::printf("failed reading input %s\n", in_path.c_str());
            return false;
        }
    } else {
        for (size_t i = 0; i < x_elems; ++i) h_x[i] = 0.05f * std::sin(static_cast<float>(i % 997) * 0.13f);
    }

    const auto* exp_sec = mf.find("experts");
    const auto* chunks_j = e_lay.get("chunks");
    const size_t head_bytes = static_cast<size_t>(e_lay.get("head_bytes")->u64());

    basalt::streaming::StreamerConfig scfg;
    scfg.pack_path = exp_sec->path;
    scfg.slot_bytes = head_bytes;
    scfg.pinned_prefix_chunks = pinned_heads;
    scfg.io_workers = 8;
    for (const auto& item : chunks_j->items) {
        scfg.chunks.push_back(basalt::streaming::ChunkSpan{
            exp_sec->offset + item.get("offset")->u64(),
            item.get("bytes")->u64(),
            item.get("aligned_bytes")->u64(),
        });
    }

    basalt::streaming::CyclicStreamer streamer;
    if (!streamer.init(scfg, err)) {
        std::printf("streamer init failed: %s\n", err.c_str());
        return false;
    }

    MhlMoeConfig mcfg;
    mcfg.two_term = two_term;
    MhlMoeRunner runner;
    if (!runner.init(mcfg, n_tokens, err)) {
        std::printf("runner init failed: %s\n", err.c_str());
        return false;
    }

    float *d_x = nullptr, *d_rw = nullptr, *d_rb = nullptr, *d_out = nullptr;
    cudaMalloc(&d_x, x_elems * sizeof(float));
    cudaMalloc(&d_rw, h_rw.size() * sizeof(float));
    cudaMalloc(&d_rb, h_rb.size() * sizeof(float));
    cudaMalloc(&d_out, x_elems * sizeof(float));
    cudaMemcpy(d_x, h_x.data(), x_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rb, h_rb.data(), h_rb.size() * sizeof(float), cudaMemcpyHostToDevice);

    cudaStream_t cs = nullptr;
    cudaStreamCreate(&cs);

    // Warmup 1 run
    cudaMemsetAsync(d_out, 0, x_elems * sizeof(float), cs);
    if (!runner.run_layer(n_tokens, d_x, d_rw, d_rb, streamer, 0, d_out, cs, err)) {
        std::printf("warmup run_layer failed: %s\n", err.c_str());
        return false;
    }
    cudaStreamSynchronize(cs);
    streamer.reset_stats();

    size_t vram_free = 0, vram_total = 0;
    cudaMemGetInfo(&vram_free, &vram_total);
    const double peak_vram_gib = static_cast<double>(vram_total - vram_free) / (1024.0 * 1024.0 * 1024.0);

    // Timed overlap pass
    cudaMemsetAsync(d_out, 0, x_elems * sizeof(float), cs);
    const double t0 = basalt::platform::now_us();
    if (!runner.run_layer(n_tokens, d_x, d_rw, d_rb, streamer, 0, d_out, cs, err)) {
        std::printf("timed run_layer failed: %s\n", err.c_str());
        return false;
    }
    cudaStreamSynchronize(cs);
    const double wall_ms = (basalt::platform::now_us() - t0) * 1e-3;
    const auto st = streamer.stats();

    // Isolated compute-only pass (measure per-head compute without counting H2D wait)
    double compute_ms = 0.0;
    if (!runner.run_layer(n_tokens, d_x, d_rw, d_rb, streamer, 0, d_out, cs, err, &compute_ms)) {
        std::printf("compute_ms run_layer failed: %s\n", err.c_str());
        return false;
    }
    cudaStreamSynchronize(cs);

    std::printf("L2 MHL-MoE (S=%d, two=%d, pinned=%zu/16): wall=%.2f ms, compute=%.2f ms (%.2f ms/head), "
                "nvme=%.2f ms, h2d_q=%.2f ms, vram_used=%.3f GiB\n",
                n_tokens, two_term ? 1 : 0, pinned_heads, wall_ms, compute_ms, compute_ms / 16.0,
                st.nvme_read_ms, st.h2d_copy_ms, peak_vram_gib);

    if (!out_path.empty()) {
        std::vector<float> h_out(x_elems);
        cudaMemcpy(h_out.data(), d_out, x_elems * sizeof(float), cudaMemcpyDeviceToHost);
        std::ofstream ofs(out_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(h_out.data()), static_cast<std::streamsize>(x_elems * sizeof(float)));
    }

    cudaStreamDestroy(cs);
    runner.shutdown();
    streamer.shutdown();
    cudaFree(d_x); cudaFree(d_rw); cudaFree(d_rb); cudaFree(d_out);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        return run_synthetic_parity() ? 0 : 1;
    }
    std::string pack_path, in_path, out_path;
    int n_tokens = 4096;
    bool two_term = false;
    size_t pinned_heads = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) pack_path = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) n_tokens = std::atoi(argv[++i]);
        else if (a == "--in" && i + 1 < argc) in_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--pinned" && i + 1 < argc) pinned_heads = static_cast<size_t>(std::atoi(argv[++i]));
        else if (a == "--two") two_term = true;
    }
    if (pack_path.empty()) {
        std::printf("usage: %s [--pack PATH --tokens N --in X.f32 --out Y.f32 --pinned K --two]\n", argv[0]);
        return 1;
    }
    return run_pack_parity(pack_path, n_tokens, in_path, out_path, two_term, pinned_heads) ? 0 : 1;
}
