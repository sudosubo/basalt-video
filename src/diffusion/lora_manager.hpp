#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

namespace basalt::diffusion {

/// Module identifiers matching MAGI-2 DMD2 Turbo LoRA targets in MoE layers (L2..L37).
enum class LoraModule : int {
    AttnQkv = 0,       ///< attention.linear_qkv
    AttnProj = 1,      ///< attention.linear_proj
    SharedGateUp = 2,  ///< mlp.shared_gate_up_proj
    SharedDown = 3,    ///< mlp.shared_down_proj
};

struct LoraPairEntry {
    const uint16_t* d_a_bf16 = nullptr;  ///< [rank, in_features] BF16 on GPU
    const uint16_t* d_b_bf16 = nullptr;  ///< [out_features, rank] BF16 on GPU
    int rank = 0;
    int in_features = 0;
    int out_features = 0;
};

/// Loads a BF16 LoRA safetensors checkpoint directly into VRAM and applies low-rank deltas
/// y[M, N] += scale * (x[M, K] @ A^T @ B^T) via Tensor Core cublasGemmEx.
class LoraManager {
  public:
    LoraManager() = default;
    ~LoraManager();

    LoraManager(const LoraManager&) = delete;
    LoraManager& operator=(const LoraManager&) = delete;

    /// Stream BF16 LoRA tensors from a .safetensors file into a single contiguous VRAM allocation.
    bool load_safetensors(const std::string& path, float strength = 1.0f,
                          int max_chunk_tokens = 4096, std::string* err = nullptr);

    /// Register an in-memory BF16 LoRA pair on GPU (intended for unit/parity tests).
    bool init_single_test(int layer_idx, int mod_id, int rank, int in_features, int out_features,
                          float scale, const uint16_t* h_a_bf16, const uint16_t* h_b_bf16,
                          std::string* err = nullptr);

    void destroy();

    bool loaded() const { return total_vram_bytes_ > 0; }
    float scale() const { return scale_; }
    int rank() const { return rank_; }
    size_t vram_bytes() const { return total_vram_bytes_; }
    size_t pair_count() const { return pairs_.size(); }

    bool has_module(int layer_idx, int mod_id) const;

    /// Accumulate LoRA delta onto existing d_out_f32 [M, N]. No-op if (layer_idx, mod_id) has no adapter.
    bool apply(int layer_idx, int mod_id, const uint16_t* d_x_bf16, int M, int N, int K,
               float* d_out_f32, void* stream, std::string* err) const;

  private:
    bool init_blas(int scratch_rows, int rank, std::string* err);

    static uint64_t make_key(int layer_idx, int mod_id) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layer_idx)) << 32) |
               static_cast<uint32_t>(mod_id);
    }

    void* d_weights_ = nullptr;
    size_t total_vram_bytes_ = 0;
    mutable void* cublas_ = nullptr;
    void* d_blas_ws_ = nullptr;
    uint16_t* d_tmp_bf16_ = nullptr;
    int tmp_rows_ = 0;
    int rank_ = 0;
    float scale_ = 1.0f;
    std::map<uint64_t, LoraPairEntry> pairs_;
};

}  // namespace basalt::diffusion
