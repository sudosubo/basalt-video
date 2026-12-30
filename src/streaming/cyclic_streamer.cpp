#include "streaming/cyclic_streamer.hpp"

#include "basalt/platform/clock.hpp"
#include "basalt/platform/direct_file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::streaming {
namespace {

constexpr size_t kAlign = 4096;
constexpr int kRingSlots = 2;
constexpr uint32_t kMaxReadChunk = 16u * 1024u * 1024u;

std::string cuda_err_str(cudaError_t e) {
    const char* s = cudaGetErrorString(e);
    return s ? std::string(s) : "unknown CUDA error";
}

bool read_chunk_direct(platform::DirectFile& df, const ChunkSpan& span, uint8_t* dst, std::string& err) {
    const uint64_t total = span.aligned_bytes;
    if (total == 0) return true;
    uint64_t off = 0;
    uint64_t next_tag = 1;
    std::vector<platform::ReadRequest> reqs;
    while (off < total) {
        const uint32_t len = static_cast<uint32_t>(std::min<uint64_t>(kMaxReadChunk, total - off));
        reqs.push_back(platform::ReadRequest{span.file_offset + off, dst + off, len, next_tag++});
        off += len;
    }
    const size_t n = df.submit_batch(reqs.data(), reqs.size(), err);
    if (n != reqs.size()) {
        if (err.empty()) err = "DirectFile::submit_batch incomplete";
        return false;
    }
    std::vector<platform::Completion> done(n);
    size_t reaped = 0;
    while (reaped < n) {
        const int got = df.wait(done.data(), static_cast<int>(n - reaped), -1);
        if (got <= 0) {
            err = "DirectFile::wait failed";
            return false;
        }
        for (int i = 0; i < got; ++i) {
            if (!done[i].ok) {
                err = "DirectFile read error: " + platform::os_error_text(done[i].os_error);
                return false;
            }
            ++reaped;
        }
    }
    return true;
}

}  // namespace

struct CyclicStreamer::Impl {
    StreamerConfig cfg;
    bool initialized = false;
    platform::DirectFile file;

    std::vector<uint8_t*> pinned_prefix;
    uint8_t* host_stage[kRingSlots]{nullptr, nullptr};
    uint8_t* vram_slot[kRingSlots]{nullptr, nullptr};

    cudaStream_t h2d_stream = nullptr;
    cudaEvent_t h2d_done[kRingSlots]{nullptr, nullptr};
    cudaEvent_t compute_done[kRingSlots]{nullptr, nullptr};

    enum class SlotState { Empty, Pending, Ready };
    struct SlotMeta {
        SlotState state = SlotState::Empty;
        size_t chunk_idx = 0;
        bool has_h2d = false;
        bool ok = true;
        std::string err;
    };
    SlotMeta slot_meta[kRingSlots];

    std::mutex mu;
    std::condition_variable cv_io;
    std::condition_variable cv_done;
    std::deque<size_t> io_queue;
    bool stop_worker = false;
    std::thread io_thread;

    double nvme_read_ms = 0.0;
    double h2d_copy_ms = 0.0;
    uint64_t nvme_bytes = 0;
    uint64_t h2d_bytes = 0;

    void io_worker() {
        for (;;) {
            size_t chunk_idx = 0;
            bool need_sync_prev_h2d = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_io.wait(lk, [&] { return stop_worker || !io_queue.empty(); });
                if (stop_worker) return;
                chunk_idx = io_queue.front();
                io_queue.pop_front();
                need_sync_prev_h2d = slot_meta[chunk_idx & 1u].has_h2d;
            }
            const int slot = static_cast<int>(chunk_idx & 1u);
            if (need_sync_prev_h2d) {
                cudaEventSynchronize(h2d_done[slot]);
            }

            std::string err;
            const double t0 = platform::now_us();
            bool ok = read_chunk_direct(file, cfg.chunks[chunk_idx], host_stage[slot], err);
            const double nvme_dt = (platform::now_us() - t0) * 1e-3;

            double h2d_dt = 0.0;
            const size_t nbytes = cfg.chunks[chunk_idx].byte_length;
            if (ok) {
                const double t1 = platform::now_us();
                cudaError_t ce = cudaStreamWaitEvent(h2d_stream, compute_done[slot], 0);
                if (ce == cudaSuccess) {
                    ce = cudaMemcpyAsync(vram_slot[slot], host_stage[slot], nbytes,
                                         cudaMemcpyHostToDevice, h2d_stream);
                }
                if (ce == cudaSuccess) {
                    ce = cudaEventRecord(h2d_done[slot], h2d_stream);
                }
                if (ce != cudaSuccess) {
                    ok = false;
                    err = "CyclicStreamer H2D failed: " + cuda_err_str(ce);
                }
                h2d_dt = (platform::now_us() - t1) * 1e-3;
            }

            {
                std::lock_guard<std::mutex> lk(mu);
                auto& m = slot_meta[slot];
                if (m.chunk_idx == chunk_idx) {
                    m.ok = ok;
                    m.err = err;
                    m.has_h2d = ok;
                    m.state = SlotState::Ready;
                    if (ok) {
                        nvme_read_ms += nvme_dt;
                        nvme_bytes += cfg.chunks[chunk_idx].aligned_bytes;
                        h2d_copy_ms += h2d_dt;
                        h2d_bytes += nbytes;
                    }
                }
            }
            cv_done.notify_all();
        }
    }
};

CyclicStreamer::CyclicStreamer() : impl_(std::make_unique<Impl>()) {}
CyclicStreamer::~CyclicStreamer() { shutdown(); }

bool CyclicStreamer::init(const StreamerConfig& cfg, std::string& err) {
    shutdown();
    if (cfg.slot_bytes == 0 || cfg.chunks.empty()) {
        err = "CyclicStreamer: empty config";
        return false;
    }
    const size_t aligned_slot = (cfg.slot_bytes + kAlign - 1) / kAlign * kAlign;
    for (size_t i = 0; i < cfg.chunks.size(); ++i) {
        const auto& c = cfg.chunks[i];
        if (c.byte_length > cfg.slot_bytes || c.aligned_bytes > aligned_slot ||
            (c.file_offset % kAlign) != 0 || (c.aligned_bytes % kAlign) != 0) {
            err = "CyclicStreamer: chunk alignment or size error at index " + std::to_string(i);
            return false;
        }
    }

    impl_->cfg = cfg;
    impl_->cfg.pinned_prefix_chunks = std::min(cfg.pinned_prefix_chunks, cfg.chunks.size());

    if (!cfg.pack_path.empty()) {
        if (!impl_->file.open(cfg.pack_path, err, cfg.io_workers, platform::FileCache::Bypass)) {
            shutdown();
            return false;
        }
    }

    if (cudaStreamCreateWithFlags(&impl_->h2d_stream, cudaStreamNonBlocking) != cudaSuccess) {
        err = "CyclicStreamer: cudaStreamCreateWithFlags failed";
        shutdown();
        return false;
    }
    for (int s = 0; s < kRingSlots; ++s) {
        cudaError_t ce = cudaEventCreateWithFlags(&impl_->h2d_done[s], cudaEventDisableTiming);
        if (ce != cudaSuccess) { err = cuda_err_str(ce); shutdown(); return false; }
        ce = cudaEventCreateWithFlags(&impl_->compute_done[s], cudaEventDisableTiming);
        if (ce != cudaSuccess) { err = cuda_err_str(ce); shutdown(); return false; }
        cudaEventRecord(impl_->compute_done[s], impl_->h2d_stream);

        ce = cudaMallocHost(reinterpret_cast<void**>(&impl_->host_stage[s]), aligned_slot);
        if (ce != cudaSuccess) { err = "cudaMallocHost stage: " + cuda_err_str(ce); shutdown(); return false; }

        ce = cudaMalloc(reinterpret_cast<void**>(&impl_->vram_slot[s]), aligned_slot);
        if (ce != cudaSuccess) { err = "cudaMalloc vram slot: " + cuda_err_str(ce); shutdown(); return false; }
    }

    impl_->pinned_prefix.resize(impl_->cfg.pinned_prefix_chunks, nullptr);
    for (size_t i = 0; i < impl_->cfg.pinned_prefix_chunks; ++i) {
        cudaError_t ce = cudaMallocHost(reinterpret_cast<void**>(&impl_->pinned_prefix[i]), aligned_slot);
        if (ce != cudaSuccess) {
            err = "cudaMallocHost pinned prefix: " + cuda_err_str(ce);
            shutdown();
            return false;
        }
        if (impl_->file.is_open()) {
            if (!read_chunk_direct(impl_->file, cfg.chunks[i], impl_->pinned_prefix[i], err)) {
                shutdown();
                return false;
            }
        }
    }

    impl_->stop_worker = false;
    impl_->io_thread = std::thread(&Impl::io_worker, impl_.get());
    impl_->initialized = true;
    return true;
}

void CyclicStreamer::shutdown() {
    if (!impl_) return;
    if (impl_->io_thread.joinable()) {
        {
            std::lock_guard<std::mutex> lk(impl_->mu);
            impl_->stop_worker = true;
        }
        impl_->cv_io.notify_all();
        impl_->io_thread.join();
    }
    if (impl_->h2d_stream) cudaStreamSynchronize(impl_->h2d_stream);
    for (int s = 0; s < kRingSlots; ++s) {
        if (impl_->vram_slot[s]) { cudaFree(impl_->vram_slot[s]); impl_->vram_slot[s] = nullptr; }
        if (impl_->host_stage[s]) { cudaFreeHost(impl_->host_stage[s]); impl_->host_stage[s] = nullptr; }
        if (impl_->h2d_done[s]) { cudaEventDestroy(impl_->h2d_done[s]); impl_->h2d_done[s] = nullptr; }
        if (impl_->compute_done[s]) { cudaEventDestroy(impl_->compute_done[s]); impl_->compute_done[s] = nullptr; }
        impl_->slot_meta[s] = Impl::SlotMeta{};
    }
    for (auto*& p : impl_->pinned_prefix) {
        if (p) { cudaFreeHost(p); p = nullptr; }
    }
    impl_->pinned_prefix.clear();
    if (impl_->h2d_stream) { cudaStreamDestroy(impl_->h2d_stream); impl_->h2d_stream = nullptr; }
    impl_->file.close();
    impl_->io_queue.clear();
    impl_->initialized = false;
}

bool CyclicStreamer::prefetch(size_t chunk_idx, std::string& err) {
    if (!impl_->initialized || chunk_idx >= impl_->cfg.chunks.size()) {
        err = "CyclicStreamer::prefetch: invalid chunk index";
        return false;
    }
    const int slot = static_cast<int>(chunk_idx & 1u);

    if (chunk_idx < impl_->cfg.pinned_prefix_chunks) {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (impl_->slot_meta[slot].state == Impl::SlotState::Ready &&
            impl_->slot_meta[slot].chunk_idx == chunk_idx) {
            return true;
        }
        cudaError_t ce = cudaStreamWaitEvent(impl_->h2d_stream, impl_->compute_done[slot], 0);
        if (ce != cudaSuccess) { err = cuda_err_str(ce); return false; }
        const size_t nbytes = impl_->cfg.chunks[chunk_idx].byte_length;
        const double t0 = platform::now_us();
        ce = cudaMemcpyAsync(impl_->vram_slot[slot], impl_->pinned_prefix[chunk_idx], nbytes,
                             cudaMemcpyHostToDevice, impl_->h2d_stream);
        if (ce != cudaSuccess) { err = cuda_err_str(ce); return false; }
        ce = cudaEventRecord(impl_->h2d_done[slot], impl_->h2d_stream);
        if (ce != cudaSuccess) { err = cuda_err_str(ce); return false; }
        impl_->slot_meta[slot].state = Impl::SlotState::Ready;
        impl_->slot_meta[slot].chunk_idx = chunk_idx;
        impl_->slot_meta[slot].has_h2d = true;
        impl_->slot_meta[slot].ok = true;
        impl_->h2d_copy_ms += (platform::now_us() - t0) * 1e-3;
        impl_->h2d_bytes += nbytes;
        return true;
    }

    {
        std::unique_lock<std::mutex> lk(impl_->mu);
        impl_->cv_done.wait(lk, [&] { return impl_->slot_meta[slot].state != Impl::SlotState::Pending; });
        if (impl_->slot_meta[slot].state == Impl::SlotState::Ready &&
            impl_->slot_meta[slot].chunk_idx == chunk_idx) {
            return true;
        }
        impl_->slot_meta[slot].state = Impl::SlotState::Pending;
        impl_->slot_meta[slot].chunk_idx = chunk_idx;
        impl_->slot_meta[slot].ok = true;
        impl_->slot_meta[slot].err.clear();
        impl_->io_queue.push_back(chunk_idx);
    }
    impl_->cv_io.notify_one();
    return true;
}

const uint8_t* CyclicStreamer::acquire(size_t chunk_idx, void* compute_stream, std::string& err) {
    if (!impl_->initialized || chunk_idx >= impl_->cfg.chunks.size()) {
        err = "CyclicStreamer::acquire: invalid chunk index";
        return nullptr;
    }
    const int slot = static_cast<int>(chunk_idx & 1u);
    const cudaStream_t cs = static_cast<cudaStream_t>(compute_stream);

    if (!prefetch(chunk_idx, err)) return nullptr;

    if (chunk_idx >= impl_->cfg.pinned_prefix_chunks) {
        std::unique_lock<std::mutex> lk(impl_->mu);
        impl_->cv_done.wait(lk, [&] {
            return impl_->slot_meta[slot].chunk_idx == chunk_idx &&
                   impl_->slot_meta[slot].state == Impl::SlotState::Ready;
        });
        if (!impl_->slot_meta[slot].ok) {
            err = impl_->slot_meta[slot].err;
            return nullptr;
        }
    }

    const cudaError_t ce = cudaStreamWaitEvent(cs, impl_->h2d_done[slot], 0);
    if (ce != cudaSuccess) { err = cuda_err_str(ce); return nullptr; }
    return impl_->vram_slot[slot];
}

void CyclicStreamer::release(size_t chunk_idx, void* compute_stream) {
    if (!impl_->initialized || chunk_idx >= impl_->cfg.chunks.size()) return;
    const int slot = static_cast<int>(chunk_idx & 1u);
    cudaEventRecord(impl_->compute_done[slot], static_cast<cudaStream_t>(compute_stream));
}

bool CyclicStreamer::initialized() const noexcept { return impl_->initialized; }
bool CyclicStreamer::direct_io_active() const noexcept { return impl_->file.bypasses_cache(); }
size_t CyclicStreamer::chunk_count() const noexcept { return impl_->cfg.chunks.size(); }
size_t CyclicStreamer::pinned_prefix_chunks() const noexcept { return impl_->cfg.pinned_prefix_chunks; }
size_t CyclicStreamer::slot_bytes() const noexcept { return impl_->cfg.slot_bytes; }
StreamStats CyclicStreamer::stats() const noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return StreamStats{impl_->nvme_read_ms, impl_->h2d_copy_ms, impl_->nvme_bytes, impl_->h2d_bytes};
}
void CyclicStreamer::reset_stats() noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->nvme_read_ms = 0.0;
    impl_->h2d_copy_ms = 0.0;
    impl_->nvme_bytes = 0;
    impl_->h2d_bytes = 0;
}

}  // namespace basalt::streaming
