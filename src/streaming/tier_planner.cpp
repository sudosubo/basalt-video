#include "streaming/tier_planner.hpp"

#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <sstream>

namespace basalt::streaming {

namespace {
constexpr size_t kMiB = 1024ULL * 1024ULL;
constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
}

TierPlan plan_magi2_tiers(const TierPlanRequest& req) {
    TierPlan p{};

    size_t vfree = 0, vtotal = 0;
    if (cudaMemGetInfo(&vfree, &vtotal) != cudaSuccess || vtotal == 0) {
        vtotal = 12ULL * kGiB;
    }
    p.gpu_total_mib = vtotal / kMiB;
    const size_t default_vram_mib = (p.gpu_total_mib > 1024) ? (p.gpu_total_mib - 1024) : (p.gpu_total_mib * 3 / 4);
    p.vram_budget_mib = (req.vram_budget_mib > 0) ? std::min(req.vram_budget_mib, p.gpu_total_mib - 256) : default_vram_mib;

    const auto pmem = basalt::platform::process_memory();
    p.host_avail_gib = (pmem.avail_mib > 0) ? (static_cast<double>(pmem.avail_mib) / 1024.0) : 56.0;
    const double default_ram_gib = std::max(2.0, p.host_avail_gib - 8.0);
    p.ram_budget_gib = (req.ram_budget_gib > 0.0) ? req.ram_budget_gib : default_ram_gib;

    // 1. Priority (a): persistent essentials & peak activations first (prevent 12 GB OOM)
    p.vram_context_bytes = 1024ULL * kMiB;
    p.vram_adapters_bytes = req.adapters_bytes;
    p.vram_lora_bytes = req.has_lora ? req.lora_bytes : 0;
    p.vram_activations_bytes = req.workspace_bytes;

    // 2. Priority (b): double-buffered streaming ring slots
    p.vram_moe_head_ring_bytes = (req.num_moe_layers > 0) ? (2ULL * req.moe_head_bytes) : 0;

    const size_t vram_budget_bytes = p.vram_budget_mib * kMiB;
    const size_t base_essentials = p.vram_context_bytes + p.vram_adapters_bytes + p.vram_lora_bytes +
                                   p.vram_activations_bytes + p.vram_moe_head_ring_bytes;

    // Determine non-expert ring size needed before pinning anything
    const size_t moe_only_ring = (req.num_moe_layers > 0) ? (2ULL * req.moe_non_expert_bytes) : 0;
    const size_t dense_ring = (req.num_dense_layers > 0)
                                  ? (2ULL * std::max(req.dense_layer_bytes, req.moe_non_expert_bytes))
                                  : moe_only_ring;

    // 3. Priority (c): opportunistic pinning ONLY if free budget remains after (a) and (b)
    size_t avail_for_weights = 0;
    if (vram_budget_bytes > base_essentials + moe_only_ring) {
        // Check if all dense layers can be pinned while still keeping 2-slot MoE non-expert ring
        const size_t all_dense_bytes = static_cast<size_t>(req.num_dense_layers) * req.dense_layer_bytes;
        if (req.num_dense_layers > 0 && base_essentials + moe_only_ring + all_dense_bytes <= vram_budget_bytes) {
            p.vram_pinned_dense_count = req.num_dense_layers;
            p.vram_pinned_dense_bytes = all_dense_bytes;
            p.vram_non_expert_ring_bytes = moe_only_ring;
            avail_for_weights = vram_budget_bytes - base_essentials - moe_only_ring - all_dense_bytes;
        } else {
            p.vram_non_expert_ring_bytes = dense_ring;
            if (vram_budget_bytes > base_essentials + dense_ring) {
                avail_for_weights = vram_budget_bytes - base_essentials - dense_ring;
                // Pin individual dense layers first if room remains
                while (p.vram_pinned_dense_count < req.num_dense_layers &&
                       avail_for_weights >= req.dense_layer_bytes) {
                    p.vram_pinned_dense_count++;
                    p.vram_pinned_dense_bytes += req.dense_layer_bytes;
                    avail_for_weights -= req.dense_layer_bytes;
                }
            }
        }
        // Opportunistically pin MoE non-expert bundles with remaining VRAM budget
        if (req.num_moe_layers > 0 && avail_for_weights >= req.moe_non_expert_bytes) {
            const int can_pin = static_cast<int>(avail_for_weights / req.moe_non_expert_bytes);
            p.vram_pinned_moe_non_expert_count = std::min(req.num_moe_layers, can_pin);
            p.vram_pinned_moe_non_expert_bytes =
                static_cast<size_t>(p.vram_pinned_moe_non_expert_count) * req.moe_non_expert_bytes;
            if (p.vram_pinned_moe_non_expert_count == req.num_moe_layers &&
                p.vram_pinned_dense_count == req.num_dense_layers) {
                p.vram_non_expert_ring_bytes = 0;
            }
        }
    } else {
        p.vram_non_expert_ring_bytes = dense_ring;
    }

    p.vram_total_planned_bytes = base_essentials + p.vram_non_expert_ring_bytes +
                                 p.vram_pinned_dense_bytes + p.vram_pinned_moe_non_expert_bytes;
    p.vram_safety_margin_bytes = (vtotal > p.vram_total_planned_bytes) ? (vtotal - p.vram_total_planned_bytes) : 0;

    // Host pinned RAM plan: remaining dense/MoE non-experts + 2-slot host ring + static prefix of MoE heads
    const int host_dense = req.num_dense_layers - p.vram_pinned_dense_count;
    const int host_moe_non = req.num_moe_layers - p.vram_pinned_moe_non_expert_count;
    p.ram_pinned_non_expert_bytes = static_cast<size_t>(host_dense) * req.dense_layer_bytes +
                                    static_cast<size_t>(host_moe_non) * req.moe_non_expert_bytes;
    p.ram_host_staging_ring_bytes = (req.num_moe_layers > 0) ? (8ULL * req.moe_head_bytes) : 0;

    p.total_moe_heads = req.num_moe_layers * req.heads_per_moe_layer;
    const size_t ram_budget_bytes = static_cast<size_t>(p.ram_budget_gib * static_cast<double>(kGiB));
    const size_t ram_fixed = p.ram_pinned_non_expert_bytes + p.ram_host_staging_ring_bytes;
    if (ram_budget_bytes > ram_fixed && req.moe_head_bytes > 0) {
        const int max_heads = static_cast<int>((ram_budget_bytes - ram_fixed) / req.moe_head_bytes);
        p.ram_pinned_moe_heads = std::min(p.total_moe_heads, max_heads);
    }
    p.ram_pinned_moe_heads_bytes = static_cast<size_t>(p.ram_pinned_moe_heads) * req.moe_head_bytes;
    p.ram_total_pinned_bytes = ram_fixed + p.ram_pinned_moe_heads_bytes;
    p.nvme_streamed_moe_heads = p.total_moe_heads - p.ram_pinned_moe_heads;
    p.nvme_gb_per_step = static_cast<double>(p.nvme_streamed_moe_heads) *
                         static_cast<double>(req.moe_head_bytes) / 1e9;
    return p;
}

std::string format_tier_plan(const TierPlan& p, const TierPlanRequest& req) {
    auto mib = [](size_t b) { return static_cast<double>(b) / static_cast<double>(kMiB); };
    auto gib = [](size_t b) { return static_cast<double>(b) / static_cast<double>(kGiB); };
    std::ostringstream os;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "=== Activation-First Memory Tier Plan (batch=%d, S=%d/clip) ===\n",
                  req.batch_size, req.seq_len_per_clip);
    os << buf;
    std::snprintf(buf, sizeof(buf),
                  "  VRAM Total: %.2f GiB | Budget: %zu MiB | Planned: %.2f GiB | Safety Reserve: %.2f GiB\n",
                  static_cast<double>(p.gpu_total_mib) / 1024.0, p.vram_budget_mib,
                  gib(p.vram_total_planned_bytes), gib(p.vram_safety_margin_bytes));
    os << buf;
    std::snprintf(buf, sizeof(buf),
                  "    [VRAM a] Ctx/Adapters/LoRA: %.1f + %.1f + %.1f MiB | Activations: %.2f GiB\n",
                  mib(p.vram_context_bytes), mib(p.vram_adapters_bytes), mib(p.vram_lora_bytes),
                  gib(p.vram_activations_bytes));
    os << buf;
    std::snprintf(buf, sizeof(buf),
                  "    [VRAM b] Streaming Rings: MoE-head 2-slot=%.1f MiB | Non-expert 2-slot=%.1f MiB\n",
                  mib(p.vram_moe_head_ring_bytes), mib(p.vram_non_expert_ring_bytes));
    os << buf;
    std::snprintf(buf, sizeof(buf),
                  "    [VRAM c] Opportunistic Pin: Dense %d/%d (%.2f GiB) | MoE non-exp %d/%d (%.2f GiB)\n",
                  p.vram_pinned_dense_count, req.num_dense_layers, gib(p.vram_pinned_dense_bytes),
                  p.vram_pinned_moe_non_expert_count, req.num_moe_layers, gib(p.vram_pinned_moe_non_expert_bytes));
    os << buf;
    std::snprintf(buf, sizeof(buf),
                  "  RAM Avail: %.2f GiB | Budget: %.2f GiB | Pinned Host Total: %.2f GiB\n",
                  p.host_avail_gib, p.ram_budget_gib, gib(p.ram_total_pinned_bytes));
    os << buf;
    std::snprintf(buf, sizeof(buf),
                  "    [RAM] Non-experts=%.2f GiB | Staging=%.1f MiB | Pinned MoE heads=%d/%d (%.2f GiB)\n",
                  gib(p.ram_pinned_non_expert_bytes), mib(p.ram_host_staging_ring_bytes),
                  p.ram_pinned_moe_heads, p.total_moe_heads, gib(p.ram_pinned_moe_heads_bytes));
    os << buf;
    std::snprintf(buf, sizeof(buf),
                  "  NVMe Streamed MoE heads: %d/%d (%.2f GB / step)\n",
                  p.nvme_streamed_moe_heads, p.total_moe_heads, p.nvme_gb_per_step);
    os << buf;
    return os.str();
}

}  // namespace basalt::streaming
