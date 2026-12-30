#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::streaming {

struct ChunkSpan {
    uint64_t file_offset = 0;   ///< 4096-byte aligned byte offset in pack
    uint64_t byte_length = 0;   ///< raw payload bytes
    uint64_t aligned_bytes = 0; ///< 4096-byte aligned read length
};

struct StreamerConfig {
    std::string pack_path;
    std::vector<ChunkSpan> chunks;
    size_t slot_bytes = 0;
    size_t pinned_prefix_chunks = 0;
    int io_workers = 4;
};

/// 3-tier cyclic streamer (NVMe O_DIRECT -> pinned RAM -> 2-slot VRAM ring).
class CyclicStreamer {
public:
    CyclicStreamer() = default;
    ~CyclicStreamer();
    CyclicStreamer(const CyclicStreamer&) = delete;
    CyclicStreamer& operator=(const CyclicStreamer&) = delete;

    bool init(const StreamerConfig& cfg, std::string& err);
    void shutdown();

    bool initialized() const noexcept { return initialized_; }
    size_t chunk_count() const noexcept { return cfg_.chunks.size(); }
    size_t pinned_prefix_chunks() const noexcept { return cfg_.pinned_prefix_chunks; }
    size_t slot_bytes() const noexcept { return cfg_.slot_bytes; }

private:
    StreamerConfig cfg_;
    bool initialized_ = false;
};

}  // namespace basalt::streaming
