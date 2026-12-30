#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace basalt::streaming {
class CyclicStreamer;
}

namespace basalt::models::magi2 {

struct MhlMoeConfig {
    int num_heads = 16;
    int num_experts = 256;
    int top_k = 8;
    int d_head = 512;
    int d_expert = 2048;
    float route_scale = 5.16f;
    bool two_term = true;
};

size_t expert_blob_bytes(int d_head, int d_expert);
size_t head_blob_bytes(int num_experts, int d_head, int d_expert);

class MhlMoeRunner {
public:
    MhlMoeRunner();
    ~MhlMoeRunner();
    MhlMoeRunner(const MhlMoeRunner&) = delete;
    MhlMoeRunner& operator=(const MhlMoeRunner&) = delete;

    bool init(const MhlMoeConfig& cfg, int max_tokens, std::string& err);
    void shutdown();

    /// Run a single head [0, num_heads) using device pointers for x [S, num_heads * d_head],
    /// head router_w [num_experts, d_head], head router_bias [num_experts], head_blobs [num_experts * stride],
    /// and write head slice into out [S, num_heads * d_head].
    bool run_head(int head_idx, int n_tokens, const float* d_x, const float* d_router_w,
                  const float* d_router_bias, const uint8_t* d_head_blobs, float* d_out, void* stream,
                  std::string& err);

    /// Stream all 16 heads of one layer via CyclicStreamer (double-buffered prefetch/acquire/release).
    bool run_layer(int n_tokens, const float* d_x, const float* d_router_w_all, const float* d_router_bias_all,
                   basalt::streaming::CyclicStreamer& streamer, size_t chunk_base, float* d_out, void* stream,
                   std::string& err, double* out_compute_ms = nullptr, int next_layer_chunk_base = -1);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::magi2
