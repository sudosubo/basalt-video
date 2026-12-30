#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::streaming {

struct ChunkSpan {
    uint64_t file_offset = 0;   ///< 4096-byte aligned byte offset in pack file
    uint64_t byte_length = 0;   ///< raw payload bytes
    uint64_t aligned_bytes = 0; ///< 4096-byte aligned read length
};

struct StreamerConfig {
    std::string pack_path;
    std::vector<ChunkSpan> chunks;
    size_t slot_bytes = 0;
    size_t pinned_prefix_chunks = 0; ///< chunks [0, pinned_prefix_chunks) stay statically in pinned RAM
    int io_workers = 4;
};

struct StreamStats {
    double nvme_read_ms = 0.0;
    double h2d_copy_ms = 0.0;
    uint64_t nvme_bytes = 0;
    uint64_t h2d_bytes = 0;
};

/// 3-tier cyclic streamer: NVMe (O_DIRECT) -> Pinned Host RAM -> 2-slot VRAM ring buffer.
class CyclicStreamer {
public:
    CyclicStreamer();
    ~CyclicStreamer();
    CyclicStreamer(const CyclicStreamer&) = delete;
    CyclicStreamer& operator=(const CyclicStreamer&) = delete;

    bool init(const StreamerConfig& cfg, std::string& err);
    void shutdown();

    /// Asynchronously schedule NVMe read (if >= pinned_prefix_chunks) and H2D copy into slot = chunk_idx & 1.
    bool prefetch(size_t chunk_idx, std::string& err);

    /// Make compute_stream wait for chunk_idx's H2D completion and return its device pointer.
    const uint8_t* acquire(size_t chunk_idx, void* compute_stream, std::string& err);

    /// Mark compute on chunk_idx's VRAM slot finished on compute_stream so the slot can be reused.
    void release(size_t chunk_idx, void* compute_stream);

    bool initialized() const noexcept;
    bool direct_io_active() const noexcept;
    size_t chunk_count() const noexcept;
    size_t pinned_prefix_chunks() const noexcept;
    size_t slot_bytes() const noexcept;
    StreamStats stats() const noexcept;
    void reset_stats() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::streaming
