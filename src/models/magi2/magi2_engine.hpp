#pragma once

#include "diffusion/euler_sampler.hpp"
#include "diffusion/lora_manager.hpp"
#include "models/magi2/blas_ops.hpp"
#include "models/magi2/dit_blocks.hpp"
#include "models/magi2/mhl_moe.hpp"
#include "streaming/cyclic_streamer.hpp"
#include "streaming/tier_planner.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::magi2 {

struct Magi2EngineConfig {
    std::string pack_path;
    std::string lora_path;
    float lora_strength = 1.0f;
    size_t vram_budget_mib = 0;
    double ram_budget_gib = 0.0;
    int pinned_moe_heads_override = -1;
    int max_tokens = 17000;
    int chunk_tokens = 2048;
    int batch_size = 1;
    bool bench_40layer_cyclic = false;
    bool fbc_enabled = false;
    float fbc_threshold = 0.06f;
    int dense_terms = 3;
    bool profile = false;
    int io_workers = 12;
};

struct Magi2Conditioning {
    int n_tokens = 0;
    int valid_tokens = 0;
    std::vector<float> latents;      ///< [n_tokens, 64] FP32
    std::vector<float> text;         ///< [n_text, 5120] FP32
    std::vector<float> coords;       ///< [n_tokens, 10] FP32
    std::vector<uint8_t> modality;   ///< [n_tokens] (0=video, 1=audio, 2=text)
    std::vector<uint8_t> hold_mask;  ///< [n_tokens] (1=held clean at t=0 for I2V)
    std::vector<ClipSpan> spans;     ///< Block-diagonal clip boundaries
};

struct Magi2StepMetrics {
    double pre_ms = 0.0;
    double dense_ms = 0.0;
    double moe_nonexp_ms = 0.0;
    double moe_routed_wall_ms = 0.0;
    double moe_routed_compute_ms = 0.0;
    double moe_nvme_ms = 0.0;
    double moe_h2d_ms = 0.0;
    double post_ms = 0.0;
    double total_ms = 0.0;
    double peak_vram_gib = 0.0;
    bool fbc_hit = false;
};

class Magi2Engine {
  public:
    Magi2Engine() = default;
    ~Magi2Engine();

    Magi2Engine(const Magi2Engine&) = delete;
    Magi2Engine& operator=(const Magi2Engine&) = delete;

    bool init(const Magi2EngineConfig& cfg, std::string* err = nullptr);
    void shutdown();

    const basalt::streaming::TierPlan& tier_plan() const { return plan_; }
    bool has_lora() const { return lora_.loaded(); }

    /// Run one 40-layer transformer forward pass: inputs x_f32 [S, 64], precomputed text_emb [n_text, 24576] BF16,
    /// raw_t [S] FP32 -> velocity prediction v_out_f32 [S, 64].
    bool forward_step(const Magi2Conditioning& cond, const std::vector<uint16_t>& text_emb_bf16,
                      const float* raw_t, float* v_out_f32, Magi2StepMetrics* metrics, std::string* err,
                      int step_idx = 0, int total_steps = 1);

    /// Embed text conditioning [n_text, 5120] FP32 once using text_embedder streamed through scratch arena.
    bool embed_text_once(const std::vector<float>& text_f32, std::vector<uint16_t>* out_bf16, std::string* err);

    /// Run full dual-schedule Euler denoising trajectory over `cond`.
    bool sample(Magi2Conditioning& cond, const basalt::diffusion::DualEulerConfig& euler,
                std::vector<Magi2StepMetrics>* step_metrics, std::string* err);

  private:
    struct LayerSlot {
        int source_layer = -1;
        bool is_dense = false;
        DenseLayerOffsets dense_off;
        MoeLayerOffsets moe_off;
        uint8_t* d_pinned = nullptr;   // non-null if statically pinned in VRAM
        uint8_t* h_pinned = nullptr;   // cudaHostAlloc pinned RAM copy if streamed
        size_t blob_bytes = 0;
        bool owns_alloc = false;
    };

    Magi2EngineConfig cfg_;
    basalt::streaming::TierPlan plan_;
    BlasContext blas_;
    DitWorkspace ws_;
    MhlMoeRunner moe_runner_;
    basalt::streaming::CyclicStreamer streamer_;
    basalt::diffusion::LoraManager lora_;

    void* compute_stream_ = nullptr;
    void* h2d_stream_ = nullptr;
    void* ev_h2d_done_[2] = {nullptr, nullptr};
    void* ev_comp_done_[2] = {nullptr, nullptr};

    uint8_t* d_adapters_ = nullptr;
    const float* d_vid_emb_w_ = nullptr;
    const float* d_vid_emb_b_ = nullptr;
    const float* d_aud_emb_w_ = nullptr;
    const float* d_aud_emb_b_ = nullptr;
    const float* d_vid_fin_w_ = nullptr;
    const float* d_aud_fin_w_ = nullptr;

    std::string pack_dense_path_;
    uint64_t pack_dense_offset_ = 0;
    DenseIndexEntry text_emb_w_entry_;
    DenseIndexEntry text_emb_b_entry_;
    bool has_text_emb_ = false;

    uint8_t* d_nonexp_ring_[2] = {nullptr, nullptr};
    size_t nonexp_ring_slot_bytes_ = 0;
    std::vector<LayerSlot> layers_;
    std::vector<int> moe_head_base_;  // per logical layer 0..39: chunk base in CyclicStreamer
    LoraDeltaFn lora_hook_;
    std::vector<uint16_t> fbc_prev_l1_res_;
    std::vector<uint16_t> fbc_cached_moe_res_;
    std::vector<uint16_t> fbc_snap_pre_;
    bool fbc_has_prev_ = false;
};

/// Safetensors conditioning reader & latent writer for isolated Python sidecar.
bool load_conditioning_safetensors(const std::string& path, Magi2Conditioning* out, std::string* err);
bool save_latents_safetensors(const std::string& path, const std::vector<float>& latents,
                              int n_tokens, int channels, std::string* err);

}  // namespace basalt::models::magi2
