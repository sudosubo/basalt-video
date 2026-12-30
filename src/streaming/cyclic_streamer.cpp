#include "streaming/cyclic_streamer.hpp"

namespace basalt::streaming {

CyclicStreamer::~CyclicStreamer() { shutdown(); }

bool CyclicStreamer::init(const StreamerConfig& cfg, std::string& err) {
    shutdown();
    if (cfg.slot_bytes == 0 || cfg.chunks.empty()) {
        err = "CyclicStreamer: empty config";
        return false;
    }
    cfg_ = cfg;
    if (cfg_.pinned_prefix_chunks > cfg_.chunks.size()) {
        cfg_.pinned_prefix_chunks = cfg_.chunks.size();
    }
    initialized_ = true;
    return true;
}

void CyclicStreamer::shutdown() { initialized_ = false; }

}  // namespace basalt::streaming
