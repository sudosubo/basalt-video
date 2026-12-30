#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::magi2 {

struct MhlMoeConfig {
    int num_heads = 16;
    int num_experts = 256;
    int top_k = 8;
    int d_head = 512;
    int d_expert = 2048;
    float route_scale = 5.16f;
};

size_t expert_blob_bytes(int d_head, int d_expert);
size_t head_blob_bytes(int num_experts, int d_head, int d_expert);

}  // namespace basalt::models::magi2
