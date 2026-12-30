#include "basalt/core/model_file.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/direct_file.hpp"
#include "streaming/cyclic_streamer.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

bool run_synthetic_test() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "basalt_magi2_stream_test.bin";
    constexpr size_t kChunkBytes = 4u * 1024u * 1024u;
    constexpr size_t kChunks = 6;

    basalt::platform::DirectFile wf;
    std::string err;
    if (!wf.create_rw(tmp.string(), err, 2)) {
        std::printf("create_rw failed: %s\n", err.c_str());
        return false;
    }
    uint8_t* buf = static_cast<uint8_t*>(basalt::platform::DirectFile::alloc_aligned(kChunkBytes));
    for (size_t c = 0; c < kChunks; ++c) {
        std::memset(buf, static_cast<int>(0x10 + c), kChunkBytes);
        if (!wf.write_all(c * kChunkBytes, buf, kChunkBytes, err)) {
            std::printf("write_all failed: %s\n", err.c_str());
            basalt::platform::DirectFile::free_aligned(buf);
            fs::remove(tmp);
            return false;
        }
    }
    basalt::platform::DirectFile::free_aligned(buf);
    wf.close();

    basalt::streaming::StreamerConfig cfg;
    cfg.pack_path = tmp.string();
    cfg.slot_bytes = kChunkBytes;
    cfg.pinned_prefix_chunks = 2;
    for (size_t c = 0; c < kChunks; ++c) {
        cfg.chunks.push_back(basalt::streaming::ChunkSpan{c * kChunkBytes, kChunkBytes, kChunkBytes});
    }

    basalt::streaming::CyclicStreamer streamer;
    if (!streamer.init(cfg, err)) {
        std::printf("init failed: %s\n", err.c_str());
        fs::remove(tmp);
        return false;
    }
    cudaStream_t cs = nullptr;
    cudaStreamCreate(&cs);

    std::vector<uint8_t> host_chk(64);
    for (size_t c = 0; c < kChunks; ++c) {
        if (c + 1 < kChunks && !streamer.prefetch(c + 1, err)) {
            std::printf("prefetch failed: %s\n", err.c_str());
            return false;
        }
        const uint8_t* dev = streamer.acquire(c, cs, err);
        if (!dev) {
            std::printf("acquire failed: %s\n", err.c_str());
            return false;
        }
        cudaMemcpyAsync(host_chk.data(), dev + kChunkBytes - 64, 64, cudaMemcpyDeviceToHost, cs);
        cudaStreamSynchronize(cs);
        for (uint8_t v : host_chk) {
            if (v != static_cast<uint8_t>(0x10 + c)) {
                std::printf("data mismatch at chunk %zu: got %u\n", c, v);
                return false;
            }
        }
        streamer.release(c, cs);
    }
    cudaStreamDestroy(cs);
    streamer.shutdown();
    fs::remove(tmp);
    std::printf("test_streaming_bench (synthetic): ok (6 chunks x 4 MiB, 2 pinned + 4 O_DIRECT)\n");
    return true;
}

bool run_pack_bench(const std::string& pack_path) {
    basalt::core::ModelFile mf;
    std::string err;
    if (!mf.open(pack_path, err, true)) {
        std::printf("ModelFile open failed: %s\n", err.c_str());
        return false;
    }
    std::vector<uint8_t> layout_raw;
    if (!mf.read("experts.layout", layout_raw, err)) {
        std::printf("read experts.layout failed: %s\n", err.c_str());
        return false;
    }
    basalt::core::Json layout;
    if (!basalt::core::parse_json(reinterpret_cast<const char*>(layout_raw.data()), layout_raw.size(), layout, err)) {
        std::printf("parse experts.layout failed: %s\n", err.c_str());
        return false;
    }
    const auto* exp_sec = mf.find("experts");
    const auto* chunks_j = layout.get("chunks");
    if (!exp_sec || !chunks_j || !chunks_j->is_array()) {
        std::printf("missing experts section/chunks\n");
        return false;
    }
    const size_t head_bytes = static_cast<size_t>(layout.get("head_bytes")->u64());

    basalt::streaming::StreamerConfig cfg;
    cfg.pack_path = exp_sec->path;
    cfg.slot_bytes = head_bytes;
    cfg.io_workers = 8;
    for (const auto& item : chunks_j->items) {
        const uint64_t rel_off = item.get("offset")->u64();
        const uint64_t bytes = item.get("bytes")->u64();
        const uint64_t aligned = item.get("aligned_bytes")->u64();
        cfg.chunks.push_back(basalt::streaming::ChunkSpan{exp_sec->offset + rel_off, bytes, aligned});
    }

    auto run_mode = [&](size_t pinned_prefix, const char* label) -> bool {
        cfg.pinned_prefix_chunks = pinned_prefix;
        basalt::streaming::CyclicStreamer streamer;
        if (!streamer.init(cfg, err)) {
            std::printf("%s init failed: %s\n", label, err.c_str());
            return false;
        }
        cudaStream_t cs = nullptr;
        cudaStreamCreate(&cs);
        if (!streamer.acquire(0, cs, err)) return false;
        streamer.release(0, cs);
        cudaStreamSynchronize(cs);
        streamer.reset_stats();

        const double t0 = basalt::platform::now_us();
        if (!streamer.prefetch(0, err)) return false;
        for (size_t i = 0; i < cfg.chunks.size(); ++i) {
            if (i + 1 < cfg.chunks.size() && !streamer.prefetch(i + 1, err)) return false;
            const uint8_t* ptr = streamer.acquire(i, cs, err);
            if (!ptr) return false;
            streamer.release(i, cs);
        }
        cudaStreamSynchronize(cs);
        const double total_ms = (basalt::platform::now_us() - t0) * 1e-3;
        const double total_gb = static_cast<double>(cfg.chunks.size() * head_bytes) / 1e9;
        const auto st = streamer.stats();
        std::printf("%s: direct_io=%d chunks=%zu bytes=%.3f GB wall=%.2f ms (%.2f GB/s) nvme_sum=%.2f ms\n",
                    label, streamer.direct_io_active() ? 1 : 0, cfg.chunks.size(), total_gb, total_ms,
                    total_gb / (total_ms * 1e-3), st.nvme_read_ms);
        cudaStreamDestroy(cs);
        return true;
    };

    if (!run_mode(0, "NVMe(O_DIRECT)->PinnedRAM->VRAM")) return false;
    if (!run_mode(cfg.chunks.size(), "PinnedRAM->VRAM")) return false;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (!run_synthetic_test()) return 1;
    if (argc > 1) {
        if (!run_pack_bench(argv[1])) return 1;
    }
    return 0;
}
