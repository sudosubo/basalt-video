#include "models/magi2/mhl_moe.hpp"

#include "basalt/prefill/moe_fp4.hpp"

namespace basalt::models::magi2 {

size_t expert_blob_bytes(int d_head, int d_expert) {
    const size_t gu_row = static_cast<size_t>(d_head) / 64 * 36;
    const size_t dn_row = static_cast<size_t>(d_expert) / 64 * 36;
    const size_t raw = static_cast<size_t>(2 * d_expert) * gu_row + static_cast<size_t>(d_head) * dn_row + 16;
    return (raw + 143) / 144 * 144;
}

size_t head_blob_bytes(int num_experts, int d_head, int d_expert) {
    return static_cast<size_t>(num_experts) * expert_blob_bytes(d_head, d_expert);
}

}  // namespace basalt::models::magi2
