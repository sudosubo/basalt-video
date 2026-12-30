#pragma once

#include "models/magi2/blas_ops.hpp"
#include "models/magi2/gqa_sink_attn.hpp"
#include "models/magi2/mhl_moe.hpp"
#include "streaming/cyclic_streamer.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::magi2 {

struct DenseIndexEntry {
    std::string name;
    std::string dtype;  ///< "F32" or "NVFP4_PLANES"
    std::vector<int64_t> shape;
    uint64_t offset = 0;  ///< Relative to dense section start
    uint64_t bytes = 0;
    float scale = 0.0f;
    bool has_scale = false;
};

/// Relative byte offsets (from layer blob base) for a single Dense mm_layer (L0, L1, L38, L39).
struct DenseLayerOffsets {
    size_t total_bytes = 0;
    size_t scales_off = 0;  // float[4]: qkv, proj, gate_up, down
    size_t attn_pre_norm = 0;
    size_t attn_q_norm = 0;
    size_t attn_k_norm = 0;
    size_t attn_sinks = 0;
    size_t attn_linear_g = 0;
    size_t attn_qkv[3] = {};
    size_t attn_proj[3] = {};
    size_t mhc_attn_bias = 0;
    size_t mhc_attn_proj = 0;
    size_t mlp_pre_norm = 0;
    size_t mlp_gate_up[3] = {};
    size_t mlp_down[3] = {};
    size_t mhc_mlp_bias = 0;
    size_t mhc_mlp_proj = 0;
};

/// Relative byte offsets (from layer blob base) for MoE layer non-expert weights (L2..L37).
struct MoeLayerOffsets {
    size_t total_bytes = 0;
    size_t scales_off = 0;  // float[8]: qkv, proj, split, merge, shared_gu, shared_dn, mod_gu, mod_dn
    size_t attn_pre_norm = 0;
    size_t attn_q_norm = 0;
    size_t attn_k_norm = 0;
    size_t attn_sinks = 0;
    size_t attn_linear_g = 0;
    size_t attn_qkv = 0;
    size_t attn_proj = 0;
    size_t mhc_attn_bias = 0;
    size_t mhc_attn_proj = 0;
    size_t mlp_pre_norm = 0;
    size_t mlp_split = 0;
    size_t mlp_merge = 0;
    size_t moe_router_w = 0;
    size_t moe_router_bias = 0;
    size_t shared_gate_up = 0;
    size_t shared_down = 0;
    size_t mod_gate_up[3] = {};
    size_t mod_down[3] = {};
    size_t mhc_mlp_bias = 0;
    size_t mhc_mlp_proj = 0;
};

/// Optional callback invoked after linear projection to accumulate BF16 LoRA delta into d_out_f32 [M, N].
/// Module index: 0 = attn.qkv, 1 = attn.proj, 2 = shared_gate_up, 3 = shared_down.
using LoraDeltaFn = std::function<bool(int layer_idx, int mod_id, const uint16_t* d_x_bf16, int M, int N, int K,
                                       float* d_out_f32, std::string* err)>;

/// Reusable activation & scratch arena sized for max_tokens (e.g. 17,000 * batch) and chunk_tokens (<= 4096).
class DitWorkspace {
  public:
    DitWorkspace() = default;
    ~DitWorkspace();

    DitWorkspace(const DitWorkspace&) = delete;
    DitWorkspace& operator=(const DitWorkspace&) = delete;

    bool init(int max_tokens, int chunk_tokens = 2048, std::string* err = nullptr);
    void destroy();

    size_t allocated_bytes() const { return total_bytes_; }
    int max_tokens() const { return max_tokens_; }
    int chunk_tokens() const { return chunk_tokens_; }

    // Persistent across layers within one step:
    uint16_t* d_streams = nullptr;  // [max_tokens, 4, 6144] BF16 (updated in place)
    float* d_rope = nullptr;        // [max_tokens, kRopeDim=96] FP32
    int32_t* d_perm = nullptr;      // [max_tokens] int32
    ClipSpan* d_spans = nullptr;    // up to 32 ClipSpan entries

    // Per-branch scratch (shared between attn and mlp branches):
    uint16_t* d_hp = nullptr;         // [max_tokens, 4] BF16
    uint16_t* d_hr = nullptr;         // [max_tokens, 16] BF16
    uint16_t* d_branch_out = nullptr; // [max_tokens, 6144] BF16 (also aliases d_shared_spec)

    // Full-sequence attention / MoE / Pre-Post adapter buffers (aliased inside 49,152*S d_arena_a):
    uint16_t* d_q_seq = nullptr;      // [max_tokens, 64, 128] BF16
    uint16_t* d_k_seq = nullptr;      // [max_tokens, 8, 128] BF16
    uint16_t* d_v_seq = nullptr;      // [max_tokens, 8, 128] BF16
    uint16_t* d_attn_seq = nullptr;   // [max_tokens, 64, 128] BF16
    uint16_t* d_inp = nullptr;        // [max_tokens, 6144] BF16 (offset 36,864*S)
    uint16_t* d_hidden_seq = nullptr; // [max_tokens, 24576] BF16 (full 49,152*S during Pre/PostAdapter)
    float* d_x_split = nullptr;       // [max_tokens, 8192] FP32 (for MhlMoeRunner)
    float* d_moe_out = nullptr;       // [max_tokens, 8192] FP32 (in-place over d_x_split)
    uint16_t* d_shared_spec = nullptr;// [max_tokens, 6144] BF16 (aliases d_branch_out)

    // Pointwise chunk arena (sized for chunk_tokens <= 4096):
    void* d_chunk_a = nullptr;        // [chunk_tokens, 32768] FP32 (536 MB at 4096) — mhc_normed, qkv_f32, gate_up_f32, etc.
    void* d_chunk_b = nullptr;        // [chunk_tokens, 16384] FP32 (268 MB at 4096) — x_norm_f32, swiglu, attn_mod_out, logits, g
    void* d_fp4_act = nullptr;        // fp4_dense::act_bytes(chunk_tokens, 16384)
    float* d_fp4_gs = nullptr;        // [chunk_tokens] FP32
    uint16_t* d_chunk_bf16 = nullptr; // [chunk_tokens, 16384] BF16 (for LoRA input cast & quantize)
    float* d_res_f32 = nullptr;       // [chunk_tokens, 16384] FP32 (for 2-term W4A8 activation residual)

  private:
    int max_tokens_ = 0;
    int chunk_tokens_ = 0;
    size_t total_bytes_ = 0;
    void* d_arena_a_ = nullptr;
    size_t arena_a_bytes_ = 0;
};

/// Parse `dense.index` JSON from a `.basalt` pack into name -> entry map.
bool parse_dense_index(const std::string& json_text, std::map<std::string, DenseIndexEntry>* out, std::string* err);

/// Build a self-contained host buffer (suitable for 1-shot cudaMemcpy into VRAM) for a Dense layer.
bool build_dense_layer_blob(const std::map<std::string, DenseIndexEntry>& index, const std::string& pack_path,
                            uint64_t dense_section_file_offset, int layer_idx,
                            std::vector<uint8_t>* host_blob, DenseLayerOffsets* offsets, std::string* err);

/// Build a self-contained host buffer for a MoE layer's non-expert bundle.
bool build_moe_layer_blob(const std::map<std::string, DenseIndexEntry>& index, const std::string& pack_path,
                          uint64_t dense_section_file_offset, int layer_idx,
                          std::vector<uint8_t>* host_blob, MoeLayerOffsets* offsets, std::string* err);

/// Execute one Dense mm_layer (L0, L1, L38, L39) in-place on ws.d_streams.
bool run_dense_layer(const uint8_t* d_layer_blob, const DenseLayerOffsets& off,
                     const BlasContext& blas, DitWorkspace& ws,
                     int n_tokens, const int mod_sizes[3], const ClipSpan* d_spans, int n_clips,
                     int max_clip_len, int single_valid_tokens, void* stream, std::string* err, int dense_terms = 3);

/// Execute one MoE layer (L2..L37) in-place on ws.d_streams, streaming routed experts via MhlMoeRunner.
bool run_moe_layer(int layer_idx, const uint8_t* d_layer_blob, const MoeLayerOffsets& off,
                   const BlasContext& blas, MhlMoeRunner& moe_runner,
                   basalt::streaming::CyclicStreamer& streamer, int head_slot_base,
                   DitWorkspace& ws, int n_tokens, const int mod_sizes[3],
                   const ClipSpan* d_spans, int n_clips, int max_clip_len, int single_valid_tokens,
                   const LoraDeltaFn* lora_fn, void* stream, std::string* err,
                   int next_layer_head0 = -1, int dense_terms = 3);

}  // namespace basalt::models::magi2
