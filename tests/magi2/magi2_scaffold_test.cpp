#include "models/magi2/meta.hpp"
#include "models/magi2/mhl_moe.hpp"
#include "streaming/cyclic_streamer.hpp"

#include <cstdio>
#include <string>

int main() {
    using namespace basalt::models::magi2;
    const size_t exp_b = expert_blob_bytes(kMoeHeadDim, kMoeExpertFf);
    const size_t head_b = head_blob_bytes(kMoeExpertsPerHead, kMoeHeadDim, kMoeExpertFf);
    if (exp_b != 1769616 || head_b != 453021696) {
        std::printf("unexpected sizes: expert=%zu head=%zu\n", exp_b, head_b);
        return 1;
    }
    basalt::streaming::CyclicStreamer streamer;
    basalt::streaming::StreamerConfig cfg;
    cfg.slot_bytes = head_b;
    cfg.chunks.push_back({0, head_b, (head_b + 4095) / 4096 * 4096});
    std::string err;
    if (!streamer.init(cfg, err) || !streamer.initialized()) {
        std::printf("streamer init failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("magi2_scaffold_test: ok (expert=%zu B, head=%zu B)\n", exp_b, head_b);
    return 0;
}
