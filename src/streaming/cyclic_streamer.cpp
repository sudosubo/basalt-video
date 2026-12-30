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
constexpr int kVramSlots = 2;
constexpr int kHostSlots = 8;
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
    uint8_t* host_stage[kHostSlots]{};
    uint8_t* vram_slot[kVramSlots]{};

    cudaStream_t h2d_stream = nullptr;
    cudaEvent_t h2d_done[kVramSlots]{};
    cudaEvent_t compute_done[kVramSlots]{};

    enum class State { Empty, Queued, Ready };

    struct HostSlot {
        State state = State::Empty;
        size_t chunk_idx = 0;
        bool ok = true;
        bool copy_busy = false;
        cudaEvent_t copy_done_ev = nullptr;
        std::string err;
    };
    struct VramSlot {
        State state = State::Empty;
        size_t chunk_idx = 0;
        bool has_h2d = false;
        bool in_use = false;
        bool ok = true;
        std::string err;
    };

    HostSlot host_meta[kHostSlots];
    VramSlot vram_meta[kVramSlots];

    std::mutex mu;
    std::condition_variable cv_nvme;
    std::condition_variable cv_h2d;
    std::condition_variable cv_vram;
    std::condition_variable cv_done;
    std::deque<size_t> nvme_queue;
    std::deque<size_t> h2d_queue;
    bool stop_workers = false;
    std::thread nvme_thread;
    std::thread h2d_thread;

    double nvme_read_ms = 0.0;
    double h2d_copy_ms = 0.0;
    uint64_t nvme_bytes = 0;
    uint64_t h2d_bytes = 0;

    void nvme_worker() {
        for (;;) {
            size_t chunk_idx = 0;
            cudaEvent_t prev_copy_ev = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_nvme.wait(lk, [&] {
                    if (stop_workers) return true;
                    if (nvme_queue.empty()) return false;
                    const size_t cand = nvme_queue.front();
                    return !host_meta[cand & (kHostSlots - 1)].copy_busy;
                });
                if (stop_workers) return;
                chunk_idx = nvme_queue.front();
                nvme_queue.pop_front();
                prev_copy_ev = host_meta[chunk_idx & (kHostSlots - 1)].copy_done_ev;
            }
            const int hslot = static_cast<int>(chunk_idx & (kHostSlots - 1));
            if (prev_copy_ev) {
                cudaEventSynchronize(prev_copy_ev);
            }

            std::string err;
            const double t0 = platform::now_us();
            const bool ok = read_chunk_direct(file, cfg.chunks[chunk_idx], host_stage[hslot], err);
            const double nvme_dt = (platform::now_us() - t0) * 1e-3;

            {
                std::lock_guard<std::mutex> lk(mu);
                auto& hm = host_meta[hslot];
                hm.ok = ok;
                hm.err = err;
                hm.copy_done_ev = nullptr;
                hm.state = State::Ready;
                hm.copy_busy = true;
                if (ok) {
                    nvme_read_ms += nvme_dt;
                    nvme_bytes += cfg.chunks[chunk_idx].aligned_bytes;
                }
                h2d_queue.push_back(chunk_idx);
            }
            cv_h2d.notify_one();
        }
    }

    void h2d_worker() {
        for (;;) {
            size_t chunk_idx = 0;
            bool host_ok = true;
            std::string host_err;
            bool wait_prev_h2d = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_h2d.wait(lk, [&] {
                    if (stop_workers) return true;
                    if (h2d_queue.empty()) return false;
                    const size_t cand = h2d_queue.front();
                    return !vram_meta[cand & (kVramSlots - 1)].in_use;
                });
                if (stop_workers) return;
                chunk_idx = h2d_queue.front();
                h2d_queue.pop_front();
                const int hslot = static_cast<int>(chunk_idx & (kHostSlots - 1));
                const int vslot = static_cast<int>(chunk_idx & (kVramSlots - 1));
                host_ok = host_meta[hslot].ok;
                host_err = host_meta[hslot].err;
                wait_prev_h2d = vram_meta[vslot].has_h2d;
                vram_meta[vslot].state = State::Queued;
                vram_meta[vslot].chunk_idx = chunk_idx;
            }
            const int hslot = static_cast<int>(chunk_idx & (kHostSlots - 1));
            const int vslot = static_cast<int>(chunk_idx & (kVramSlots - 1));
            if (wait_prev_h2d) {
                cudaEventSynchronize(h2d_done[vslot]);
            }

            bool ok = host_ok;
            std::string err = host_err;
            double h2d_dt = 0.0;
            const size_t nbytes = cfg.chunks[chunk_idx].byte_length;
            if (ok) {
                const double t1 = platform::now_us();
                cudaError_t ce = cudaStreamWaitEvent(h2d_stream, compute_done[vslot], 0);
                if (ce == cudaSuccess) {
                    ce = cudaMemcpyAsync(vram_slot[vslot], host_stage[hslot], nbytes,
                                         cudaMemcpyHostToDevice, h2d_stream);
                }
                if (ce == cudaSuccess) {
                    ce = cudaEventRecord(h2d_done[vslot], h2d_stream);
                }
                if (ce != cudaSuccess) {
                    ok = false;
                    err = "CyclicStreamer H2D failed: " + cuda_err_str(ce);
                }
                h2d_dt = (platform::now_us() - t1) * 1e-3;
            }

            {
                std::lock_guard<std::mutex> lk(mu);
                auto& hm = host_meta[hslot];
                if (hm.chunk_idx == chunk_idx) {
                    hm.copy_busy = false;
                    hm.state = State::Empty;
                    hm.copy_done_ev = ok ? h2d_done[vslot] : nullptr;
                }
                auto& vm = vram_meta[vslot];
                if (vm.chunk_idx == chunk_idx) {
                    vm.ok = ok;
                    vm.err = err;
                    vm.has_h2d = ok;
                    vm.state = State::Ready;
                    if (ok) {
                        h2d_copy_ms += h2d_dt;
                        h2d_bytes += nbytes;
                    }
                }
            }
            cv_nvme.notify_one();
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
            err = "CyclicStreamer: unaligned or oversized chunk " + std::to_string(i);
            return false;
        }
    }

    impl_->cfg = cfg;
    impl_->cfg.pinned_prefix_chunks = std::min(cfg.pinned_prefix_chunks, cfg.chunks.size());

    if (impl_->cfg.pinned_prefix_chunks < cfg.chunks.size()) {
        if (!impl_->file.open(cfg.pack_path, err, cfg.io_workers, platform::FileCache::Bypass)) {
            shutdown();
            return false;
        }
    }

    cudaError_t ce = cudaStreamCreateWithFlags(&impl_->h2d_stream, cudaStreamNonBlocking);
    if (ce != cudaSuccess) {
        err = "cudaStreamCreateWithFlags failed: " + cuda_err_str(ce);
        shutdown();
        return false;
    }
    for (int s = 0; s < kVramSlots; ++s) {
        ce = cudaMalloc(reinterpret_cast<void**>(&impl_->vram_slot[s]), aligned_slot);
        if (ce != cudaSuccess) { err = "cudaMalloc vram_slot: " + cuda_err_str(ce); shutdown(); return false; }
        ce = cudaEventCreateWithFlags(&impl_->h2d_done[s], cudaEventDisableTiming);
        if (ce == cudaSuccess) ce = cudaEventCreateWithFlags(&impl_->compute_done[s], cudaEventDisableTiming);
        if (ce != cudaSuccess) { err = "cudaEventCreateWithFlags: " + cuda_err_str(ce); shutdown(); return false; }
        impl_->vram_meta[s] = Impl::VramSlot{};
    }
    for (int s = 0; s < kHostSlots; ++s) {
        ce = cudaMallocHost(reinterpret_cast<void**>(&impl_->host_stage[s]), aligned_slot);
        if (ce != cudaSuccess) { err = "cudaMallocHost host_stage: " + cuda_err_str(ce); shutdown(); return false; }
        impl_->host_meta[s] = Impl::HostSlot{};
    }

    impl_->pinned_prefix.resize(impl_->cfg.pinned_prefix_chunks, nullptr);
    for (size_t i = 0; i < impl_->cfg.pinned_prefix_chunks; ++i) {
        ce = cudaMallocHost(reinterpret_cast<void**>(&impl_->pinned_prefix[i]), aligned_slot);
        if (ce != cudaSuccess) { err = "cudaMallocHost pinned prefix: " + cuda_err_str(ce); shutdown(); return false; }
        if (!impl_->file.is_open()) {
            if (!impl_->file.open(cfg.pack_path, err, cfg.io_workers, platform::FileCache::Bypass)) {
                shutdown();
                return false;
            }
        }
        if (!read_chunk_direct(impl_->file, cfg.chunks[i], impl_->pinned_prefix[i], err)) {
            shutdown();
            return false;
        }
    }

    impl_->stop_workers = false;
    impl_->nvme_thread = std::thread([this] { impl_->nvme_worker(); });
    impl_->h2d_thread = std::thread([this] { impl_->h2d_worker(); });
    impl_->initialized = true;
    return true;
}

void CyclicStreamer::shutdown() {
    if (!impl_) return;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->stop_workers = true;
    }
    impl_->cv_nvme.notify_all();
    impl_->cv_h2d.notify_all();
    impl_->cv_vram.notify_all();
    impl_->cv_done.notify_all();
    if (impl_->nvme_thread.joinable()) impl_->nvme_thread.join();
    if (impl_->h2d_thread.joinable()) impl_->h2d_thread.join();

    for (auto*& p : impl_->pinned_prefix) {
        if (p) { cudaFreeHost(p); p = nullptr; }
    }
    impl_->pinned_prefix.clear();
    for (int s = 0; s < kHostSlots; ++s) {
        if (impl_->host_stage[s]) { cudaFreeHost(impl_->host_stage[s]); impl_->host_stage[s] = nullptr; }
    }
    for (int s = 0; s < kVramSlots; ++s) {
        if (impl_->vram_slot[s]) { cudaFree(impl_->vram_slot[s]); impl_->vram_slot[s] = nullptr; }
        if (impl_->h2d_done[s]) { cudaEventDestroy(impl_->h2d_done[s]); impl_->h2d_done[s] = nullptr; }
        if (impl_->compute_done[s]) { cudaEventDestroy(impl_->compute_done[s]); impl_->compute_done[s] = nullptr; }
    }
    if (impl_->h2d_stream) { cudaStreamDestroy(impl_->h2d_stream); impl_->h2d_stream = nullptr; }
    impl_->file.close();
    impl_->nvme_queue.clear();
    impl_->h2d_queue.clear();
    impl_->initialized = false;
}

bool CyclicStreamer::prefetch(size_t chunk_idx, std::string& err) {
    if (!impl_->initialized || chunk_idx >= impl_->cfg.chunks.size()) {
        err = "CyclicStreamer::prefetch: invalid chunk index";
        return false;
    }
    const int vslot = static_cast<int>(chunk_idx & (kVramSlots - 1));
    const int hslot = static_cast<int>(chunk_idx & (kHostSlots - 1));

    if (chunk_idx < impl_->cfg.pinned_prefix_chunks) {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (impl_->vram_meta[vslot].state == Impl::State::Ready &&
            impl_->vram_meta[vslot].chunk_idx == chunk_idx) {
            return true;
        }
        cudaError_t ce = cudaStreamWaitEvent(impl_->h2d_stream, impl_->compute_done[vslot], 0);
        if (ce != cudaSuccess) { err = cuda_err_str(ce); return false; }
        const size_t nbytes = impl_->cfg.chunks[chunk_idx].byte_length;
        const double t0 = platform::now_us();
        ce = cudaMemcpyAsync(impl_->vram_slot[vslot], impl_->pinned_prefix[chunk_idx], nbytes,
                             cudaMemcpyHostToDevice, impl_->h2d_stream);
        if (ce != cudaSuccess) { err = cuda_err_str(ce); return false; }
        ce = cudaEventRecord(impl_->h2d_done[vslot], impl_->h2d_stream);
        if (ce != cudaSuccess) { err = cuda_err_str(ce); return false; }
        impl_->vram_meta[vslot].state = Impl::State::Ready;
        impl_->vram_meta[vslot].chunk_idx = chunk_idx;
        impl_->vram_meta[vslot].has_h2d = true;
        impl_->vram_meta[vslot].ok = true;
        impl_->h2d_copy_ms += (platform::now_us() - t0) * 1e-3;
        impl_->h2d_bytes += nbytes;
        return true;
    }

    {
        std::unique_lock<std::mutex> lk(impl_->mu);
        if ((impl_->host_meta[hslot].state != Impl::State::Empty &&
             impl_->host_meta[hslot].chunk_idx == chunk_idx) ||
            (impl_->vram_meta[vslot].state == Impl::State::Ready &&
             impl_->vram_meta[vslot].chunk_idx == chunk_idx)) {
            return true;
        }
        impl_->cv_nvme.wait(lk, [&] {
            return impl_->host_meta[hslot].state != Impl::State::Queued &&
                   !impl_->host_meta[hslot].copy_busy;
        });
        if (impl_->host_meta[hslot].state == Impl::State::Ready &&
            impl_->host_meta[hslot].chunk_idx == chunk_idx) {
            return true;
        }
        impl_->host_meta[hslot].state = Impl::State::Queued;
        impl_->host_meta[hslot].chunk_idx = chunk_idx;
        impl_->host_meta[hslot].ok = true;
        impl_->host_meta[hslot].err.clear();
        impl_->nvme_queue.push_back(chunk_idx);
    }
    impl_->cv_nvme.notify_one();
    return true;
}

const uint8_t* CyclicStreamer::acquire(size_t chunk_idx, void* compute_stream, std::string& err) {
    if (!impl_->initialized || chunk_idx >= impl_->cfg.chunks.size()) {
        err = "CyclicStreamer::acquire: invalid chunk index";
        return nullptr;
    }
    const int vslot = static_cast<int>(chunk_idx & (kVramSlots - 1));
    const cudaStream_t cs = static_cast<cudaStream_t>(compute_stream);

    if (!prefetch(chunk_idx, err)) return nullptr;

    if (chunk_idx >= impl_->cfg.pinned_prefix_chunks) {
        std::unique_lock<std::mutex> lk(impl_->mu);
        impl_->cv_done.wait(lk, [&] {
            return impl_->vram_meta[vslot].chunk_idx == chunk_idx &&
                   impl_->vram_meta[vslot].state == Impl::State::Ready;
        });
        if (!impl_->vram_meta[vslot].ok) {
            err = impl_->vram_meta[vslot].err;
            return nullptr;
        }
        impl_->vram_meta[vslot].in_use = true;
    } else {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->vram_meta[vslot].in_use = true;
    }

    const cudaError_t ce = cudaStreamWaitEvent(cs, impl_->h2d_done[vslot], 0);
    if (ce != cudaSuccess) { err = cuda_err_str(ce); return nullptr; }
    return impl_->vram_slot[vslot];
}

void CyclicStreamer::release(size_t chunk_idx, void* compute_stream) {
    if (!impl_->initialized || chunk_idx >= impl_->cfg.chunks.size()) return;
    const int vslot = static_cast<int>(chunk_idx & (kVramSlots - 1));
    cudaEventRecord(impl_->compute_done[vslot], static_cast<cudaStream_t>(compute_stream));
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->vram_meta[vslot].in_use = false;
    }
    impl_->cv_h2d.notify_all();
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
