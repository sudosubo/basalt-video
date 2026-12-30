#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::streaming {

struct TierPlanRequest {
    size_t vram_budget_mib = 0;         ///< 0 = auto (total_vram_mib - 1024)
    double ram_budget_gib = 0.0;        ///< 0.0 = auto (avail_ram_gib - 8.0)
    int batch_size = 1;
    int seq_len_per_clip = 17000;
    bool has_lora = true;

    int num_dense_layers = 4;           ///< e.g. L0, L1, L38, L39
    int num_moe_layers = 36;            ///< e.g. L2..L37
    int heads_per_moe_layer = 16;

    size_t adapters_bytes = 22315008;          ///< post_adapter + audio/video embedders
    size_t lora_bytes = 113262592;             ///< 108 MiB DMD2 LoRA
    size_t workspace_bytes = 0;                ///< Exact DitWorkspace + MhlMoeRunner bytes
    size_t dense_layer_bytes = 719736348;      ///< ~686 MiB per dense mm_layer
    size_t moe_non_expert_bytes = 220055160;   ///< ~210 MiB per MoE non-expert bundle
    size_t moe_head_bytes = 453021696;         ///< ~432 MiB per MoE head (256 experts)
};

struct TierPlan {
    // Hardware limits
    size_t gpu_total_mib = 0;
    size_t vram_budget_mib = 0;
    double host_avail_gib = 0.0;
    double ram_budget_gib = 0.0;

    // VRAM allocation breakdown (bytes)
    size_t vram_context_bytes = 384ULL * 1024 * 1024;
    size_t vram_adapters_bytes = 0;
    size_t vram_lora_bytes = 0;
    size_t vram_activations_bytes = 0;
    size_t vram_moe_head_ring_bytes = 0;       ///< 2-slot ring for MoE routed heads
    size_t vram_non_expert_ring_bytes = 0;     ///< 2-slot ring for streamed dense/MoE non-expert
    size_t vram_pinned_dense_bytes = 0;
    size_t vram_pinned_moe_non_expert_bytes = 0;
    size_t vram_total_planned_bytes = 0;
    size_t vram_safety_margin_bytes = 0;

    // Layer residency counts
    int vram_pinned_dense_count = 0;
    int vram_pinned_moe_non_expert_count = 0;

    // Host pinned RAM breakdown (bytes)
    size_t ram_pinned_non_expert_bytes = 0;
    size_t ram_host_staging_ring_bytes = 0;
    size_t ram_pinned_moe_heads_bytes = 0;
    size_t ram_total_pinned_bytes = 0;

    int total_moe_heads = 0;
    int ram_pinned_moe_heads = 0;
    int nvme_streamed_moe_heads = 0;
    double nvme_gb_per_step = 0.0;
};

/// Compute an Activation-First Dynamic Tier Plan without exceeding VRAM or host RAM budgets.
TierPlan plan_magi2_tiers(const TierPlanRequest& req);

/// Format a human-readable memory residency table.
std::string format_tier_plan(const TierPlan& plan, const TierPlanRequest& req);

}  // namespace basalt::streaming
