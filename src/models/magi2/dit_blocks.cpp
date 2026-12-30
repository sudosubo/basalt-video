#include "models/magi2/dit_blocks.hpp"

#include "basalt/log.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "models/magi2/meta.hpp"
#include "models/magi2/mhc_ops.hpp"
#include "models/magi2/rope_ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace basalt::models::magi2 {

namespace {

constexpr size_t kAlign = 256;
size_t align_up(size_t n, size_t a = kAlign) { return (n + a - 1) / a * a; }

bool ck_cuda(cudaError_t err, const char* what, std::string* msg) {
    if (err == cudaSuccess) return true;
    if (msg) *msg = std::string(what) + ": " + cudaGetErrorString(err);
    return false;
}

void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
}

bool parse_string(const std::string& s, size_t& i, std::string* out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out->clear();
    while (i < s.size()) {
        const char c = s[i++];
        if (c == '"') return true;
        if (c == '\\' && i < s.size()) {
            out->push_back(s[i++]);
        } else {
            out->push_back(c);
        }
    }
    return false;
}

bool parse_number_str(const std::string& s, size_t& i, std::string* tok) {
    skip_ws(s, i);
    const size_t start = i;
    while (i < s.size()) {
        const char c = s[i];
        if (std::isdigit(static_cast<unsigned char>(c)) || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E') {
            ++i;
        } else {
            break;
        }
    }
    if (i == start) return false;
    *tok = s.substr(start, i - start);
    return true;
}

const DenseIndexEntry* find_entry(const std::map<std::string, DenseIndexEntry>& index,
                                  const std::string& name, std::string* err) {
    auto it = index.find(name);
    if (it == index.end()) {
        if (err) *err = "missing tensor in dense.index: " + name;
        return nullptr;
    }
    return &it->second;
}

bool read_file_range(std::ifstream& f, uint64_t abs_offset, uint64_t bytes, void* dst, std::string* err) {
    f.seekg(static_cast<std::streamoff>(abs_offset), std::ios::beg);
    if (!f || !f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes))) {
        if (err) *err = "failed reading bytes at offset " + std::to_string(abs_offset);
        return false;
    }
    return true;
}

bool append_f32_entry(std::ifstream& f, uint64_t section_off, const DenseIndexEntry& e,
                      std::vector<uint8_t>* blob, size_t* out_off, std::string* err) {
    const size_t off = align_up(blob->size(), 16);
    blob->resize(off + e.bytes);
    *out_off = off;
    return read_file_range(f, section_off + e.offset, e.bytes, blob->data() + off, err);
}

bool append_nvfp4_slices(std::ifstream& f, uint64_t section_off, const DenseIndexEntry& e,
                         int num_modality, std::vector<uint8_t>* blob, size_t* slice_offs,
                         float* out_scale, std::string* err) {
    if (e.shape.size() != 2) {
        if (err) *err = "expected 2D NVFP4_PLANES tensor: " + e.name;
        return false;
    }
    const int64_t total_rows = e.shape[0];
    const int64_t cols = e.shape[1];
    if (total_rows % num_modality != 0) {
        if (err) *err = "NVFP4 rows not divisible by num_modality: " + e.name;
        return false;
    }
    const int64_t rows = total_rows / num_modality;
    if (rows % 128 != 0 || cols % 256 != 0) {
        if (err) *err = "NVFP4 dims unaligned for fp4_dense: " + e.name;
        return false;
    }
    const uint64_t codes_slice_bytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols / 2);
    const uint64_t scales_slice_bytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols / 16);
    const uint64_t all_codes_bytes = static_cast<uint64_t>(num_modality) * codes_slice_bytes;
    if (all_codes_bytes + static_cast<uint64_t>(num_modality) * scales_slice_bytes != e.bytes) {
        if (err) *err = "NVFP4_PLANES byte count mismatch: " + e.name;
        return false;
    }
    *out_scale = e.scale;

    if (num_modality == 1) {
        const size_t off = align_up(blob->size(), 16);
        blob->resize(off + e.bytes);
        slice_offs[0] = off;
        return read_file_range(f, section_off + e.offset, e.bytes, blob->data() + off, err);
    }

    const uint64_t base_file_off = section_off + e.offset;
    for (int m = 0; m < num_modality; ++m) {
        const size_t off = align_up(blob->size(), 16);
        blob->resize(off + codes_slice_bytes + scales_slice_bytes);
        slice_offs[m] = off;
        if (!read_file_range(f, base_file_off + static_cast<uint64_t>(m) * codes_slice_bytes,
                             codes_slice_bytes, blob->data() + off, err)) {
            return false;
        }
        if (!read_file_range(f, base_file_off + all_codes_bytes + static_cast<uint64_t>(m) * scales_slice_bytes,
                             scales_slice_bytes, blob->data() + off + codes_slice_bytes, err)) {
            return false;
        }
    }
    return true;
}


void product_w4a8(const void* w, const float* d_w_scale, int64_t rows, int64_t K,
                  const float* d_x_f32, int64_t tokens, float* d_dst, int64_t ld, bool add,
                  DitWorkspace& ws, void* stream, bool two_term_only = false) {
    basalt::prefill::fp4_dense::quantize(d_x_f32, tokens, K, K, ws.d_fp4_act, ws.d_fp4_gs, stream);
    basalt::prefill::fp4_dense::product(w, d_w_scale, rows, K, ws.d_fp4_act, ws.d_fp4_gs, tokens, d_dst, ld, add, stream);
    nvfp4_residual_f32(d_x_f32, ws.d_fp4_act, ws.d_fp4_gs, static_cast<int>(tokens), static_cast<int>(K),
                       ws.d_res_f32, stream);
    basalt::prefill::fp4_dense::quantize(ws.d_res_f32, tokens, K, K, ws.d_fp4_act, ws.d_fp4_gs, stream);
    basalt::prefill::fp4_dense::product(w, d_w_scale, rows, K, ws.d_fp4_act, ws.d_fp4_gs, tokens, d_dst, ld, true, stream);
    if (!two_term_only) {
        nvfp4_residual_f32(ws.d_res_f32, ws.d_fp4_act, ws.d_fp4_gs, static_cast<int>(tokens), static_cast<int>(K), ws.d_res_f32, stream);
        basalt::prefill::fp4_dense::quantize(ws.d_res_f32, tokens, K, K, ws.d_fp4_act, ws.d_fp4_gs, stream);
        basalt::prefill::fp4_dense::product(w, d_w_scale, rows, K, ws.d_fp4_act, ws.d_fp4_gs, tokens, d_dst, ld, true, stream);
    }
}

template <typename T>
const T* ptr_at(const uint8_t* base, size_t off) {
    return reinterpret_cast<const T*>(base + off);
}

bool run_mhc_pre_chunked(const uint8_t* blob, size_t proj_off, size_t bias_off,
                         int num_modality, const int mod_sizes[3], int n_tokens,
                         const BlasContext& blas, DitWorkspace& ws, void* stream, std::string* err) {
    const float* d_proj_base = ptr_at<float>(blob, proj_off);
    const float* d_bias = ptr_at<float>(blob, bias_off);
    float* d_normed = static_cast<float*>(ws.d_chunk_a);
    float* d_logits = static_cast<float*>(ws.d_chunk_b);

    int row = 0;
    const int loops = (num_modality == 3) ? 3 : 1;
    for (int m = 0; m < loops; ++m) {
        const int seg_len = (num_modality == 3) ? mod_sizes[m] : n_tokens;
        const float* d_proj = d_proj_base + static_cast<size_t>(m) * 24 * (4 * kHiddenSize);
        for (int off = 0; off < seg_len; off += ws.chunk_tokens()) {
            const int len = std::min(ws.chunk_tokens(), seg_len - off);
            const int cur = row + off;
            mhc_rms_norm_f32(ws.d_streams + static_cast<size_t>(cur) * 4 * kHiddenSize,
                             len, kHiddenSize, 1e-6f, d_normed, stream);
            if (!blas.gemm_f32_tn(len, 24, 4 * kHiddenSize, 1.0f, d_normed, d_proj, 0.0f, d_logits, err)) {
                return false;
            }
            mhc_sinkhorn_pre_bf16(d_logits, d_bias,
                                  ws.d_streams + static_cast<size_t>(cur) * 4 * kHiddenSize,
                                  len, kHiddenSize,
                                  ws.d_hp + static_cast<size_t>(cur) * 4,
                                  ws.d_hr + static_cast<size_t>(cur) * 16,
                                  ws.d_inp + static_cast<size_t>(cur) * kHiddenSize,
                                  stream);
        }
        row += seg_len;
    }
    return true;
}

bool run_attention_common(int layer_idx, const uint8_t* blob,
                          size_t pre_norm_off, size_t q_norm_off, size_t k_norm_off,
                          size_t sinks_off, size_t linear_g_off,
                          const size_t qkv_offs[3], const float* d_qkv_scale,
                          const size_t proj_offs[3], const float* d_proj_scale,
                          int num_modality, const BlasContext& blas, DitWorkspace& ws,
                          int n_tokens, const int mod_sizes[3],
                          const ClipSpan* d_spans, int n_clips, int max_clip_len, int single_valid_tokens,
                          const LoraDeltaFn* lora_fn, void* stream, std::string* err, int dense_terms = 3) {
    const float* d_pre_w = ptr_at<float>(blob, pre_norm_off);
    const float* d_qn_w = ptr_at<float>(blob, q_norm_off);
    const float* d_kn_w = ptr_at<float>(blob, k_norm_off);
    const float* d_g_w = ptr_at<float>(blob, linear_g_off);
    const float* d_sinks = ptr_at<float>(blob, sinks_off);

    float* d_qkv_chunk = static_cast<float*>(ws.d_chunk_a);                    // [chunk, 10240]
    float* d_xnorm = static_cast<float*>(ws.d_chunk_b);                        // [chunk, 6144]

    const int loops = (num_modality == 3) ? 3 : 1;
    int row = 0;
    for (int m = 0; m < loops; ++m) {
        const int seg_len = (num_modality == 3) ? mod_sizes[m] : n_tokens;
        const float* pw = d_pre_w + static_cast<size_t>(m) * kHiddenSize;
        const float* qw = d_qn_w + static_cast<size_t>(m) * kHeadDim;
        const float* kw = d_kn_w + static_cast<size_t>(m) * kHeadDim;
        const void* w_qkv = ptr_at<uint8_t>(blob, qkv_offs[m]);

        for (int off = 0; off < seg_len; off += ws.chunk_tokens()) {
            const int len = std::min(ws.chunk_tokens(), seg_len - off);
            const int cur = row + off;
            rms_norm_bf16_to_f32(ws.d_inp + static_cast<size_t>(cur) * kHiddenSize,
                                 pw, len, kHiddenSize, 1, len, 0, 0, 1e-6f, d_xnorm, stream);
            product_w4a8(w_qkv, d_qkv_scale, 10240, kHiddenSize, d_xnorm, len, d_qkv_chunk, 10240, false, ws, stream, dense_terms <= 2);
            if (lora_fn && *lora_fn) {
                f32_to_bf16(d_xnorm, len * kHiddenSize, ws.d_chunk_bf16, stream);
                if (!(*lora_fn)(layer_idx, 0, ws.d_chunk_bf16, len, 10240, kHiddenSize, d_qkv_chunk, err)) {
                    return false;
                }
            }
            qkv_norm_rope_scatter(d_qkv_chunk, qw, kw, ws.d_rope, ws.d_perm + cur,
                                  len, kNumHeadsQ, kNumHeadsKV, kHeadDim, kRopeDim, 1, len, 0, 0, 1e-6f,
                                  ws.d_q_seq, ws.d_k_seq, ws.d_v_seq, stream);
        }
        row += seg_len;
    }

    // Wait: avoid stashing 4.3 MB by computing linear_g + proj together below!
    flash_gqa_sink_bf16(ws.d_q_seq, ws.d_k_seq, ws.d_v_seq, d_sinks,
                        d_spans, n_clips, max_clip_len, single_valid_tokens, n_tokens,
                        kNumHeadsQ, kNumHeadsKV, kHeadDim, ws.d_attn_seq, stream);

    float* d_mod_out = static_cast<float*>(ws.d_chunk_a);       // [chunk, 8192]
    float* d_proj_out = static_cast<float*>(ws.d_chunk_b);      // [chunk, 6144]
    float* d_xnorm2 = d_proj_out + static_cast<size_t>(ws.chunk_tokens()) * kHiddenSize; // [chunk, 6144]
    float* d_g2 = d_xnorm2 + static_cast<size_t>(ws.chunk_tokens()) * kHiddenSize;       // [chunk, 64]

    row = 0;
    for (int m = 0; m < loops; ++m) {
        const int seg_len = (num_modality == 3) ? mod_sizes[m] : n_tokens;
        const float* pw = d_pre_w + static_cast<size_t>(m) * kHiddenSize;
        const float* gw = d_g_w + static_cast<size_t>(m) * kNumHeadsQ * kHiddenSize;
        const void* w_proj = ptr_at<uint8_t>(blob, proj_offs[m]);

        for (int off = 0; off < seg_len; off += ws.chunk_tokens()) {
            const int len = std::min(ws.chunk_tokens(), seg_len - off);
            const int cur = row + off;
            rms_norm_bf16_to_f32(ws.d_inp + static_cast<size_t>(cur) * kHiddenSize,
                                 pw, len, kHiddenSize, 1, len, 0, 0, 1e-6f, d_xnorm2, stream);
            if (!blas.gemm_f32_tn(len, kNumHeadsQ, kHiddenSize, 1.0f, d_xnorm2, gw, 0.0f, d_g2, err)) {
                return false;
            }
            attn_gate_gather_f32(ws.d_attn_seq, d_g2, ws.d_perm + cur, len, kNumHeadsQ, kHeadDim, d_mod_out, stream);
            product_w4a8(w_proj, d_proj_scale, kHiddenSize, kSplitMergeSize, d_mod_out, len, d_proj_out, kHiddenSize, false, ws, stream, dense_terms <= 2);
            if (lora_fn && *lora_fn) {
                f32_to_bf16(d_mod_out, len * kSplitMergeSize, ws.d_chunk_bf16, stream);
                if (!(*lora_fn)(layer_idx, 1, ws.d_chunk_bf16, len, kHiddenSize, kSplitMergeSize, d_proj_out, err)) {
                    return false;
                }
            }
            f32_to_bf16(d_proj_out, len * kHiddenSize,
                        ws.d_branch_out + static_cast<size_t>(cur) * kHiddenSize, stream);
        }
        row += seg_len;
    }
    return true;
}

}  // namespace

DitWorkspace::~DitWorkspace() { destroy(); }

void DitWorkspace::destroy() {
    auto free_ptr = [](auto*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    };
    free_ptr(d_streams);
    free_ptr(d_rope);
    free_ptr(d_perm);
    free_ptr(d_spans);
    free_ptr(d_hp);
    free_ptr(d_hr);
    free_ptr(d_branch_out);
    free_ptr(d_arena_a_);
    free_ptr(d_chunk_a);
    free_ptr(d_chunk_b);
    free_ptr(d_fp4_act);
    free_ptr(d_fp4_gs);
    free_ptr(d_chunk_bf16);
    free_ptr(d_res_f32);
    d_q_seq = d_k_seq = d_v_seq = d_attn_seq = d_inp = d_hidden_seq = d_shared_spec = nullptr;
    d_x_split = d_moe_out = nullptr;
    max_tokens_ = 0;
    chunk_tokens_ = 0;
    total_bytes_ = 0;
    arena_a_bytes_ = 0;
}

bool DitWorkspace::init(int max_tokens, int chunk_tokens, std::string* err) {
    destroy();
    if (max_tokens <= 0 || chunk_tokens <= 0) {
        if (err) *err = "DitWorkspace::init invalid sizes";
        return false;
    }
    max_tokens_ = max_tokens;
    chunk_tokens_ = std::min(chunk_tokens, max_tokens);

    auto alloc = [&](auto** ptr, size_t bytes, const char* name) -> bool {
        bytes = align_up(bytes);
        total_bytes_ += bytes;
        return ck_cuda(cudaMalloc(reinterpret_cast<void**>(ptr), bytes), name, err);
    };

    const size_t S = static_cast<size_t>(max_tokens_);
    const size_t C = static_cast<size_t>(chunk_tokens_);
    if (!alloc(&d_streams, S * kNumStreams * kHiddenSize * sizeof(uint16_t), "d_streams")) return false;
    if (!alloc(&d_rope, S * kRopeDim * sizeof(float), "d_rope")) return false;
    if (!alloc(&d_perm, S * sizeof(int32_t), "d_perm")) return false;
    if (!alloc(&d_spans, 32 * sizeof(ClipSpan), "d_spans")) return false;
    if (!alloc(&d_hp, S * kNumStreams * sizeof(uint16_t), "d_hp")) return false;
    if (!alloc(&d_hr, S * kNumStreams * kNumStreams * sizeof(uint16_t), "d_hr")) return false;
    if (!alloc(&d_branch_out, S * kHiddenSize * sizeof(uint16_t), "d_branch_out")) return false;

    arena_a_bytes_ = align_up(S * 49152);
    if (!alloc(&d_arena_a_, arena_a_bytes_, "d_arena_a")) return false;
    uint8_t* a = static_cast<uint8_t*>(d_arena_a_);
    d_hidden_seq = reinterpret_cast<uint16_t*>(a);
    d_q_seq = reinterpret_cast<uint16_t*>(a);
    d_attn_seq = reinterpret_cast<uint16_t*>(a + S * 16384);
    d_k_seq = reinterpret_cast<uint16_t*>(a + S * 32768);
    d_v_seq = reinterpret_cast<uint16_t*>(a + S * 34816);
    d_inp = reinterpret_cast<uint16_t*>(a + S * 36864);
    d_x_split = reinterpret_cast<float*>(a);
    d_moe_out = d_x_split;
    d_shared_spec = d_branch_out;

    if (!alloc(&d_chunk_a, C * 32768 * sizeof(float), "d_chunk_a")) return false;
    if (!alloc(&d_chunk_b, C * 16384 * sizeof(float), "d_chunk_b")) return false;
    const size_t act_b = std::max(basalt::prefill::fp4_dense::act_bytes(C, kIntermediateSize),
                                  basalt::prefill::fp4_dense::act_bytes(C, kSplitMergeSize));
    if (!alloc(&d_fp4_act, act_b, "d_fp4_act")) return false;
    if (!alloc(&d_fp4_gs, C * sizeof(float), "d_fp4_gs")) return false;
    if (!alloc(&d_chunk_bf16, C * kIntermediateSize * sizeof(uint16_t), "d_chunk_bf16")) return false;
    if (!alloc(&d_res_f32, C * kIntermediateSize * sizeof(float), "d_res_f32")) return false;
    return true;
}

bool parse_dense_index(const std::string& json_text, std::map<std::string, DenseIndexEntry>* out, std::string* err) {
    out->clear();
    size_t i = 0;
    skip_ws(json_text, i);
    if (i >= json_text.size() || json_text[i] != '[') {
        if (err) *err = "dense.index must be JSON array";
        return false;
    }
    ++i;
    while (i < json_text.size()) {
        skip_ws(json_text, i);
        if (i < json_text.size() && json_text[i] == ']') return true;
        if (i < json_text.size() && json_text[i] == ',') { ++i; continue; }
        if (i >= json_text.size() || json_text[i] != '{') {
            if (err) *err = "unexpected token in dense.index";
            return false;
        }
        ++i;
        DenseIndexEntry e;
        while (i < json_text.size()) {
            skip_ws(json_text, i);
            if (json_text[i] == '}') { ++i; break; }
            if (json_text[i] == ',') { ++i; continue; }
            std::string key;
            if (!parse_string(json_text, i, &key)) {
                if (err) *err = "expected key string in dense.index";
                return false;
            }
            skip_ws(json_text, i);
            if (i >= json_text.size() || json_text[i] != ':') return false;
            ++i;
            skip_ws(json_text, i);
            if (key == "name") {
                if (!parse_string(json_text, i, &e.name)) return false;
            } else if (key == "dtype") {
                if (!parse_string(json_text, i, &e.dtype)) return false;
            } else if (key == "shape") {
                if (json_text[i] != '[') return false;
                ++i;
                while (i < json_text.size()) {
                    skip_ws(json_text, i);
                    if (json_text[i] == ']') { ++i; break; }
                    if (json_text[i] == ',') { ++i; continue; }
                    std::string num;
                    if (!parse_number_str(json_text, i, &num)) return false;
                    e.shape.push_back(std::stoll(num));
                }
            } else if (key == "offset") {
                std::string num;
                if (!parse_number_str(json_text, i, &num)) return false;
                e.offset = std::stoull(num);
            } else if (key == "bytes") {
                std::string num;
                if (!parse_number_str(json_text, i, &num)) return false;
                e.bytes = std::stoull(num);
            } else if (key == "scale") {
                if (json_text.compare(i, 4, "null") == 0) {
                    i += 4;
                    e.has_scale = false;
                } else {
                    std::string num;
                    if (!parse_number_str(json_text, i, &num)) return false;
                    e.scale = std::stof(num);
                    e.has_scale = true;
                }
            } else {
                if (err) *err = "unexpected field in dense.index: " + key;
                return false;
            }
        }
        (*out)[e.name] = std::move(e);
    }
    return true;
}

bool build_dense_layer_blob(const std::map<std::string, DenseIndexEntry>& index, const std::string& pack_path,
                            uint64_t dense_section_file_offset, int layer_idx,
                            std::vector<uint8_t>* host_blob, DenseLayerOffsets* off, std::string* err) {
    std::ifstream f(pack_path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open pack: " + pack_path;
        return false;
    }
    const std::string p = "block.layers." + std::to_string(layer_idx) + ".";
    host_blob->clear();
    *off = DenseLayerOffsets{};
    off->scales_off = 0;
    host_blob->resize(64, 0);
    float scales[4] = {};

    auto req = [&](const std::string& suf) { return find_entry(index, p + suf, err); };
    const auto* e_apn = req("attention.pre_norm.weight");
    const auto* e_aqn = req("attention.q_norm.weight");
    const auto* e_akn = req("attention.k_norm.weight");
    const auto* e_as = req("attention.sinks");
    const auto* e_ag = req("attention.linear_g.weight");
    const auto* e_aqkv = req("attention.linear_qkv.weight");
    const auto* e_aproj = req("attention.linear_proj.weight");
    const auto* e_mab = req("mhc_attn.bias");
    const auto* e_map = req("mhc_attn.proj.weight");
    const auto* e_mpn = req("mlp.pre_norm.weight");
    const auto* e_mgu = req("mlp.gate_up_proj.weight");
    const auto* e_mdn = req("mlp.down_proj.weight");
    const auto* e_mmb = req("mhc_mlp.bias");
    const auto* e_mmp = req("mhc_mlp.proj.weight");
    if (!e_apn || !e_aqn || !e_akn || !e_as || !e_ag || !e_aqkv || !e_aproj ||
        !e_mab || !e_map || !e_mpn || !e_mgu || !e_mdn || !e_mmb || !e_mmp) return false;

    if (!append_f32_entry(f, dense_section_file_offset, *e_apn, host_blob, &off->attn_pre_norm, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_aqn, host_blob, &off->attn_q_norm, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_akn, host_blob, &off->attn_k_norm, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_as, host_blob, &off->attn_sinks, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_ag, host_blob, &off->attn_linear_g, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_mab, host_blob, &off->mhc_attn_bias, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_map, host_blob, &off->mhc_attn_proj, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_mpn, host_blob, &off->mlp_pre_norm, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_mmb, host_blob, &off->mhc_mlp_bias, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_mmp, host_blob, &off->mhc_mlp_proj, err)) return false;

    if (!append_nvfp4_slices(f, dense_section_file_offset, *e_aqkv, 3, host_blob, off->attn_qkv, &scales[0], err)) return false;
    if (!append_nvfp4_slices(f, dense_section_file_offset, *e_aproj, 3, host_blob, off->attn_proj, &scales[1], err)) return false;
    if (!append_nvfp4_slices(f, dense_section_file_offset, *e_mgu, 3, host_blob, off->mlp_gate_up, &scales[2], err)) return false;
    if (!append_nvfp4_slices(f, dense_section_file_offset, *e_mdn, 3, host_blob, off->mlp_down, &scales[3], err)) return false;

    std::memcpy(host_blob->data() + off->scales_off, scales, sizeof(scales));
    off->total_bytes = align_up(host_blob->size(), 256);
    host_blob->resize(off->total_bytes, 0);
    return true;
}

bool build_moe_layer_blob(const std::map<std::string, DenseIndexEntry>& index, const std::string& pack_path,
                          uint64_t dense_section_file_offset, int layer_idx,
                          std::vector<uint8_t>* host_blob, MoeLayerOffsets* off, std::string* err) {
    std::ifstream f(pack_path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open pack: " + pack_path;
        return false;
    }
    const std::string p = "block.layers." + std::to_string(layer_idx) + ".";
    host_blob->clear();
    *off = MoeLayerOffsets{};
    off->scales_off = 0;
    host_blob->resize(64, 0);
    float scales[8] = {};

    auto req = [&](const std::string& suf) { return find_entry(index, p + suf, err); };
    const auto* e_apn = req("attention.pre_norm.weight");
    const auto* e_aqn = req("attention.q_norm.weight");
    const auto* e_akn = req("attention.k_norm.weight");
    const auto* e_as = req("attention.sinks");
    const auto* e_ag = req("attention.linear_g.weight");
    const auto* e_aqkv = req("attention.linear_qkv.weight");
    const auto* e_aproj = req("attention.linear_proj.weight");
    const auto* e_mab = req("mhc_attn.bias");
    const auto* e_map = req("mhc_attn.proj.weight");
    const auto* e_mpn = req("mlp.pre_norm.weight");
    const auto* e_sp = req("mlp.split_linear.weight");
    const auto* e_mg = req("mlp.merge_linear.weight");
    const auto* e_rw = req("mlp.moe_mlp.router.weight");
    const auto* e_rb = req("mlp.moe_mlp.router.expert_bias");
    const auto* e_sgu = req("mlp.shared_gate_up_proj.weight");
    const auto* e_sdn = req("mlp.shared_down_proj.weight");
    const auto* e_mgu = req("mlp.modality_gate_up_proj.weight");
    const auto* e_mdn = req("mlp.modality_down_proj.weight");
    const auto* e_mmb = req("mhc_mlp.bias");
    const auto* e_mmp = req("mhc_mlp.proj.weight");
    if (!e_apn || !e_aqn || !e_akn || !e_as || !e_ag || !e_aqkv || !e_aproj ||
        !e_mab || !e_map || !e_mpn || !e_sp || !e_mg || !e_rw || !e_rb ||
        !e_sgu || !e_sdn || !e_mgu || !e_mdn || !e_mmb || !e_mmp) return false;

    if (!append_f32_entry(f, dense_section_file_offset, *e_apn, host_blob, &off->attn_pre_norm, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_aqn, host_blob, &off->attn_q_norm, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_akn, host_blob, &off->attn_k_norm, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_as, host_blob, &off->attn_sinks, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_ag, host_blob, &off->attn_linear_g, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_mab, host_blob, &off->mhc_attn_bias, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_map, host_blob, &off->mhc_attn_proj, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_mpn, host_blob, &off->mlp_pre_norm, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_rw, host_blob, &off->moe_router_w, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_rb, host_blob, &off->moe_router_bias, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_mmb, host_blob, &off->mhc_mlp_bias, err)) return false;
    if (!append_f32_entry(f, dense_section_file_offset, *e_mmp, host_blob, &off->mhc_mlp_proj, err)) return false;

    if (!append_nvfp4_slices(f, dense_section_file_offset, *e_aqkv, 1, host_blob, &off->attn_qkv, &scales[0], err)) return false;
    if (!append_nvfp4_slices(f, dense_section_file_offset, *e_aproj, 1, host_blob, &off->attn_proj, &scales[1], err)) return false;
    if (!append_nvfp4_slices(f, dense_section_file_offset, *e_sp, 1, host_blob, &off->mlp_split, &scales[2], err)) return false;
    if (!append_nvfp4_slices(f, dense_section_file_offset, *e_mg, 1, host_blob, &off->mlp_merge, &scales[3], err)) return false;
    if (!append_nvfp4_slices(f, dense_section_file_offset, *e_sgu, 1, host_blob, &off->shared_gate_up, &scales[4], err)) return false;
    if (!append_nvfp4_slices(f, dense_section_file_offset, *e_sdn, 1, host_blob, &off->shared_down, &scales[5], err)) return false;
    if (!append_nvfp4_slices(f, dense_section_file_offset, *e_mgu, 3, host_blob, off->mod_gate_up, &scales[6], err)) return false;
    if (!append_nvfp4_slices(f, dense_section_file_offset, *e_mdn, 3, host_blob, off->mod_down, &scales[7], err)) return false;

    std::memcpy(host_blob->data() + off->scales_off, scales, sizeof(scales));
    off->total_bytes = align_up(host_blob->size(), 256);
    host_blob->resize(off->total_bytes, 0);
    return true;
}

bool run_dense_layer(const uint8_t* blob, const DenseLayerOffsets& off,
                     const BlasContext& blas, DitWorkspace& ws,
                     int n_tokens, const int mod_sizes[3], const ClipSpan* d_spans, int n_clips,
                     int max_clip_len, int single_valid_tokens, void* stream, std::string* err, int dense_terms) {
    const float* d_scales = ptr_at<float>(blob, off.scales_off);

    // 1. Attention mHC pre -> Attention -> Attention mHC post
    if (!run_mhc_pre_chunked(blob, off.mhc_attn_proj, off.mhc_attn_bias, 3, mod_sizes, n_tokens, blas, ws, stream, err)) {
        return false;
    }
    if (!run_attention_common(0, blob, off.attn_pre_norm, off.attn_q_norm, off.attn_k_norm,
                              off.attn_sinks, off.attn_linear_g, off.attn_qkv, &d_scales[0],
                              off.attn_proj, &d_scales[1], 3, blas, ws, n_tokens, mod_sizes,
                              d_spans, n_clips, max_clip_len, single_valid_tokens, nullptr, stream, err, dense_terms)) {
        return false;
    }
    mhc_post_bf16(ws.d_streams, ws.d_branch_out, ws.d_hp, ws.d_hr, n_tokens, kHiddenSize, ws.d_streams, stream);

    // 2. Dense MLP mHC pre -> MLP -> MLP mHC post
    if (!run_mhc_pre_chunked(blob, off.mhc_mlp_proj, off.mhc_mlp_bias, 3, mod_sizes, n_tokens, blas, ws, stream, err)) {
        return false;
    }
    const float* d_mlp_pre = ptr_at<float>(blob, off.mlp_pre_norm);
    float* d_gu = static_cast<float*>(ws.d_chunk_a);       // [chunk, 32768]
    float* d_xnorm = static_cast<float*>(ws.d_chunk_b);    // [chunk, 6144]
    float* d_sw = static_cast<float*>(ws.d_chunk_b);       // [chunk, 16384] (overwrites xnorm)
    float* d_dn = static_cast<float*>(ws.d_chunk_a);       // [chunk, 6144] (overwrites d_gu)
    int row = 0;
    for (int m = 0; m < 3; ++m) {
        const int seg_len = mod_sizes[m];
        const float* pw = d_mlp_pre + static_cast<size_t>(m) * kHiddenSize;
        const void* w_gu = ptr_at<uint8_t>(blob, off.mlp_gate_up[m]);
        const void* w_dn = ptr_at<uint8_t>(blob, off.mlp_down[m]);
        for (int off_tok = 0; off_tok < seg_len; off_tok += ws.chunk_tokens()) {
            const int len = std::min(ws.chunk_tokens(), seg_len - off_tok);
            const int cur = row + off_tok;
            rms_norm_bf16_to_f32(ws.d_inp + static_cast<size_t>(cur) * kHiddenSize,
                                 pw, len, kHiddenSize, 1, len, 0, 0, 1e-6f, d_xnorm, stream);
            product_w4a8(w_gu, &d_scales[2], 2 * kIntermediateSize, kHiddenSize, d_xnorm, len, d_gu, 2 * kIntermediateSize, false, ws, stream, dense_terms <= 2);
            swiglu7_f32(d_gu, len, kIntermediateSize, d_sw, stream);
            product_w4a8(w_dn, &d_scales[3], kHiddenSize, kIntermediateSize, d_sw, len, d_dn, kHiddenSize, false, ws, stream, dense_terms <= 2);
            f32_to_bf16(d_dn, len * kHiddenSize, ws.d_branch_out + static_cast<size_t>(cur) * kHiddenSize, stream);
        }
        row += seg_len;
    }
    mhc_post_bf16(ws.d_streams, ws.d_branch_out, ws.d_hp, ws.d_hr, n_tokens, kHiddenSize, ws.d_streams, stream);

    return true;
}

bool run_moe_layer(int layer_idx, const uint8_t* blob, const MoeLayerOffsets& off,
                   const BlasContext& blas, MhlMoeRunner& moe_runner,
                   basalt::streaming::CyclicStreamer& streamer, int head_slot_base,
                   DitWorkspace& ws, int n_tokens, const int mod_sizes[3],
                   const ClipSpan* d_spans, int n_clips, int max_clip_len, int single_valid_tokens,
                   const LoraDeltaFn* lora_fn, void* stream, std::string* err,
                   int next_layer_head0, int dense_terms) {
    const float* d_scales = ptr_at<float>(blob, off.scales_off);

    // 1. Attention mHC pre -> Attention (with optional LoRA on qkv/proj) -> Attention mHC post
    if (!run_mhc_pre_chunked(blob, off.mhc_attn_proj, off.mhc_attn_bias, 1, mod_sizes, n_tokens, blas, ws, stream, err)) {
        return false;
    }
    const size_t qkv_arr[3] = {off.attn_qkv, 0, 0};
    const size_t proj_arr[3] = {off.attn_proj, 0, 0};
    if (!run_attention_common(layer_idx, blob, off.attn_pre_norm, off.attn_q_norm, off.attn_k_norm,
                              off.attn_sinks, off.attn_linear_g, qkv_arr, &d_scales[0],
                              proj_arr, &d_scales[1], 1, blas, ws, n_tokens, mod_sizes,
                              d_spans, n_clips, max_clip_len, single_valid_tokens, lora_fn, stream, err, dense_terms)) {
        return false;
    }
    mhc_post_bf16(ws.d_streams, ws.d_branch_out, ws.d_hp, ws.d_hr, n_tokens, kHiddenSize, ws.d_streams, stream);

    // 2. MoE MLP mHC pre -> Pass 1 (split + shared + modality_specific) -> MHL-MoE -> Pass 2 (merge + add) -> post
    if (!run_mhc_pre_chunked(blob, off.mhc_mlp_proj, off.mhc_mlp_bias, 1, mod_sizes, n_tokens, blas, ws, stream, err)) {
        return false;
    }

    const float* d_mlp_pre = ptr_at<float>(blob, off.mlp_pre_norm);
    const void* w_split = ptr_at<uint8_t>(blob, off.mlp_split);
    const void* w_merge = ptr_at<uint8_t>(blob, off.mlp_merge);
    const void* w_sgu = ptr_at<uint8_t>(blob, off.shared_gate_up);
    const void* w_sdn = ptr_at<uint8_t>(blob, off.shared_down);

    float* d_chunk_a = static_cast<float*>(ws.d_chunk_a);
    const size_t C = static_cast<size_t>(ws.chunk_tokens());
    float* d_xnorm = static_cast<float*>(ws.d_chunk_b);              // [C, 6144]
    float* d_sw = d_xnorm + C * kHiddenSize;                         // [C, 2048]
    float* d_ss_acc = d_sw + C * kMoeExpertFf;                       // [C, 6144] (6144+2048+6144 = 14336 <= 16384!)

    int row = 0;
    for (int m = 0; m < 3; ++m) {
        const int seg_len = mod_sizes[m];
        const float* pw = d_mlp_pre + static_cast<size_t>(m) * kHiddenSize;
        const void* w_mgu = ptr_at<uint8_t>(blob, off.mod_gate_up[m]);
        const void* w_mdn = ptr_at<uint8_t>(blob, off.mod_down[m]);
        for (int off_tok = 0; off_tok < seg_len; off_tok += ws.chunk_tokens()) {
            const int len = std::min(ws.chunk_tokens(), seg_len - off_tok);
            const int cur = row + off_tok;

            rms_norm_bf16_to_f32(ws.d_inp + static_cast<size_t>(cur) * kHiddenSize,
                                 pw, len, kHiddenSize, 1, len, 0, 0, 1e-6f, d_xnorm, stream);
            // split_linear -> d_x_split FP32 (2-term W4A8)
            product_w4a8(w_split, &d_scales[2], kSplitMergeSize, kHiddenSize, d_xnorm, len,
                         ws.d_x_split + static_cast<size_t>(cur) * kSplitMergeSize, kSplitMergeSize, false, ws, stream, dense_terms <= 2);

            // shared expert (+ optional LoRA)
            product_w4a8(w_sgu, &d_scales[4], 2 * kMoeExpertFf, kHiddenSize, d_xnorm, len,
                         d_chunk_a, 2 * kMoeExpertFf, false, ws, stream, true);
            if (lora_fn && *lora_fn) {
                f32_to_bf16(d_xnorm, len * kHiddenSize, ws.d_chunk_bf16, stream);
                if (!(*lora_fn)(layer_idx, 2, ws.d_chunk_bf16, len, 2 * kMoeExpertFf, kHiddenSize, d_chunk_a, err)) {
                    return false;
                }
            }
            swiglu7_f32(d_chunk_a, len, kMoeExpertFf, d_sw, stream);
            product_w4a8(w_sdn, &d_scales[5], kHiddenSize, kMoeExpertFf, d_sw, len, d_ss_acc, kHiddenSize, false, ws, stream, true);
            if (lora_fn && *lora_fn) {
                f32_to_bf16(d_sw, len * kMoeExpertFf, ws.d_chunk_bf16, stream);
                if (!(*lora_fn)(layer_idx, 3, ws.d_chunk_bf16, len, kHiddenSize, kMoeExpertFf, d_ss_acc, err)) {
                    return false;
                }
            }

            // modality-specific expert (accumulated into d_ss_acc)
            product_w4a8(w_mgu, &d_scales[6], 2 * kMoeExpertFf, kHiddenSize, d_xnorm, len, d_chunk_a, 2 * kMoeExpertFf, false, ws, stream, true);
            swiglu7_f32(d_chunk_a, len, kMoeExpertFf, d_sw, stream);
            product_w4a8(w_mdn, &d_scales[7], kHiddenSize, kMoeExpertFf, d_sw, len, d_ss_acc, kHiddenSize, true, ws, stream, true);
            f32_to_bf16(d_ss_acc, len * kHiddenSize,
                        ws.d_shared_spec + static_cast<size_t>(cur) * kHiddenSize, stream);
        }
        row += seg_len;
    }

    // Routed 16-head MHL-MoE (reads d_q_seq as x_split, writes d_attn_seq as moe_out)
    const float* d_router_w = ptr_at<float>(blob, off.moe_router_w);
    const float* d_router_b = ptr_at<float>(blob, off.moe_router_bias);
    std::string moe_err;
    if (!moe_runner.run_layer(n_tokens, ws.d_x_split, d_router_w, d_router_b,
                              streamer, static_cast<size_t>(head_slot_base), ws.d_moe_out,
                              stream, moe_err, nullptr, next_layer_head0)) {
        if (err) *err = moe_err;
        return false;
    }
    if (next_layer_head0 >= 0) {
        // With decoupled 4-slot host staging + in_use VRAM lock, stage next layer Head 1 and Head 2 into host RAM
        // in parallel with Pass 2 (merge_linear) and Layer L+1 Attention + Pass 1.
        std::string pf_err;
        for (int off_h = 1; off_h <= 3; ++off_h) {
            if (!streamer.prefetch(static_cast<size_t>(next_layer_head0 + off_h), pf_err)) {
                if (err) *err = pf_err;
                return false;
            }
        }
    }

    // Pass 2: merge_linear(d_moe_out FP32) + d_shared_spec -> d_branch_out
    float* d_routed = d_chunk_a;               // [C, 6144]
    float* d_ss_f32 = d_xnorm;                 // [C, 6144]
    for (int off_tok = 0; off_tok < n_tokens; off_tok += ws.chunk_tokens()) {
        const int len = std::min(ws.chunk_tokens(), n_tokens - off_tok);
        product_w4a8(w_merge, &d_scales[3], kHiddenSize, kSplitMergeSize,
                     ws.d_moe_out + static_cast<size_t>(off_tok) * kSplitMergeSize, len, d_routed, kHiddenSize, false, ws, stream, true);
        bf16_to_f32(ws.d_shared_spec + static_cast<size_t>(off_tok) * kHiddenSize,
                    len * kHiddenSize, d_ss_f32, stream);
        add_f32_to_bf16(d_routed, d_ss_f32, len * kHiddenSize,
                        ws.d_branch_out + static_cast<size_t>(off_tok) * kHiddenSize, stream);
    }
    mhc_post_bf16(ws.d_streams, ws.d_branch_out, ws.d_hp, ws.d_hr, n_tokens, kHiddenSize, ws.d_streams, stream);

    return true;
}

}  // namespace basalt::models::magi2
