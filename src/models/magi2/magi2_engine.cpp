#include "models/magi2/magi2_engine.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/direct_file.hpp"
#include "models/magi2/meta.hpp"
#include "models/magi2/rope_ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace basalt::models::magi2 {

namespace {

size_t align_up(size_t n, size_t a = 256) { return (n + a - 1) / a * a; }

bool ck_cu(cudaError_t err, const char* what, std::string* msg) {
    if (err == cudaSuccess) return true;
    if (msg) *msg = std::string(what) + ": " + cudaGetErrorString(err);
    return false;
}


bool parse_chunks_full(const std::string& json_text, std::vector<std::tuple<int, uint64_t, uint64_t, uint64_t>>* out) {
    out->clear();
    const size_t pos = json_text.find("\"chunks\"");
    if (pos == std::string::npos) return false;
    size_t i = json_text.find('[', pos);
    if (i == std::string::npos) return false;
    ++i;
    auto read_u64 = [&](const char* obj_s, const char* obj_e, const char* key, uint64_t* val) -> bool {
        const std::string_view sv(obj_s, static_cast<size_t>(obj_e - obj_s));
        const size_t kp = sv.find(key);
        if (kp == std::string_view::npos) return false;
        size_t cp = sv.find(':', kp);
        if (cp == std::string_view::npos) return false;
        ++cp;
        while (cp < sv.size() && (sv[cp] == ' ' || sv[cp] == '\t' || sv[cp] == '\n' || sv[cp] == '\r')) ++cp;
        uint64_t v = 0;
        bool any = false;
        while (cp < sv.size() && sv[cp] >= '0' && sv[cp] <= '9') {
            v = v * 10 + static_cast<uint64_t>(sv[cp] - '0');
            ++cp;
            any = true;
        }
        if (!any) return false;
        *val = v;
        return true;
    };
    while (i < json_text.size()) {
        while (i < json_text.size() && json_text[i] != '{' && json_text[i] != ']') ++i;
        if (i >= json_text.size() || json_text[i] == ']') break;
        const size_t end_obj = json_text.find('}', i);
        if (end_obj == std::string::npos) return false;
        uint64_t layer = 0, off = 0, aligned = 0, nbytes = 0;
        if (!read_u64(json_text.data() + i, json_text.data() + end_obj, "\"layer\"", &layer) ||
            !read_u64(json_text.data() + i, json_text.data() + end_obj, "\"offset\"", &off) ||
            !read_u64(json_text.data() + i, json_text.data() + end_obj, "\"aligned_bytes\"", &aligned) ||
            !read_u64(json_text.data() + i, json_text.data() + end_obj, "\"bytes\"", &nbytes)) {
            return false;
        }
        out->emplace_back(static_cast<int>(layer), off, aligned, nbytes);
        i = end_obj + 1;
    }
    return !out->empty();
}

bool read_f32_entry(const std::map<std::string, DenseIndexEntry>& idx, const std::string& pack_path,
                    uint64_t dense_off, const std::string& name, std::vector<uint8_t>* dst_blob,
                    size_t* out_off, DenseIndexEntry* out_entry, std::string* err) {
    auto it = idx.find(name);
    if (it == idx.end()) {
        if (err) *err = "missing adapter tensor: " + name;
        return false;
    }
    if (out_entry) *out_entry = it->second;
    const size_t off = align_up(dst_blob->size(), 16);
    dst_blob->resize(off + it->second.bytes);
    *out_off = off;
    std::ifstream f(pack_path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open pack for adapter: " + pack_path;
        return false;
    }
    f.seekg(static_cast<std::streamoff>(dense_off + it->second.offset), std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(dst_blob->data() + off), static_cast<std::streamsize>(it->second.bytes))) {
        if (err) *err = "failed reading adapter tensor: " + name;
        return false;
    }
    return true;
}

// Compute argsort(modality, stable=True), inv_perm, mod_sizes[3], and per-modality sequence row indices.
void build_sequence_indices(const std::vector<uint8_t>& modality,
                            std::vector<int32_t>* perm, std::vector<int32_t>* inv_perm,
                            int mod_sizes[3], std::vector<int32_t>* vid_idx,
                            std::vector<int32_t>* aud_idx, std::vector<int32_t>* txt_idx) {
    const int S = static_cast<int>(modality.size());
    perm->resize(S);
    inv_perm->resize(S);
    std::iota(perm->begin(), perm->end(), 0);
    std::stable_sort(perm->begin(), perm->end(), [&](int32_t a, int32_t b) {
        return modality[static_cast<size_t>(a)] < modality[static_cast<size_t>(b)];
    });
    mod_sizes[0] = mod_sizes[1] = mod_sizes[2] = 0;
    vid_idx->clear();
    aud_idx->clear();
    txt_idx->clear();
    for (int r = 0; r < S; ++r) {
        (*inv_perm)[static_cast<size_t>((*perm)[static_cast<size_t>(r)])] = r;
    }
    for (int s = 0; s < S; ++s) {
        const uint8_t m = modality[static_cast<size_t>(s)];
        if (m < 3) mod_sizes[m]++;
        if (m == 0) vid_idx->push_back(s);
        else if (m == 1) aud_idx->push_back(s);
        else if (m == 2) txt_idx->push_back(s);
    }
}

}  // namespace

Magi2Engine::~Magi2Engine() { shutdown(); }

void Magi2Engine::shutdown() {
    auto free_dev = [](auto*& p) {
        if (p) { cudaFree(p); p = nullptr; }
    };
    for (auto& ls : layers_) {
        if (ls.owns_alloc) {
            if (ls.d_pinned) cudaFree(ls.d_pinned);
            if (ls.h_pinned) cudaFreeHost(ls.h_pinned);
        }
        ls.d_pinned = nullptr;
        ls.h_pinned = nullptr;
        ls.owns_alloc = false;
    }
    layers_.clear();
    free_dev(d_nonexp_ring_[0]);
    free_dev(d_nonexp_ring_[1]);
    free_dev(d_adapters_);
    for (int i = 0; i < 2; ++i) {
        if (ev_h2d_done_[i]) { cudaEventDestroy(static_cast<cudaEvent_t>(ev_h2d_done_[i])); ev_h2d_done_[i] = nullptr; }
        if (ev_comp_done_[i]) { cudaEventDestroy(static_cast<cudaEvent_t>(ev_comp_done_[i])); ev_comp_done_[i] = nullptr; }
    }
    if (h2d_stream_) { cudaStreamDestroy(static_cast<cudaStream_t>(h2d_stream_)); h2d_stream_ = nullptr; }
    if (compute_stream_) { cudaStreamDestroy(static_cast<cudaStream_t>(compute_stream_)); compute_stream_ = nullptr; }
    lora_.destroy();
    moe_runner_.shutdown();
    streamer_.shutdown();
    ws_.destroy();
}

bool Magi2Engine::init(const Magi2EngineConfig& cfg, std::string* err) {
    shutdown();
    cfg_ = cfg;

    basalt::core::ModelFile mf;
    std::string merr;
    if (!mf.open(cfg.pack_path, merr, true)) {
        if (err) *err = "ModelFile open failed: " + merr;
        return false;
    }
    const auto* dense_sec = mf.find("dense");
    if (!dense_sec) {
        if (err) *err = "missing dense section in pack";
        return false;
    }
    pack_dense_path_ = dense_sec->path;
    pack_dense_offset_ = dense_sec->offset;

    std::vector<uint8_t> meta_raw, d_idx_raw, e_lay_raw;
    if (!mf.read("meta", meta_raw, merr) || !mf.read("dense.index", d_idx_raw, merr) ||
        !mf.read("experts.layout", e_lay_raw, merr)) {
        if (err) *err = "failed reading pack metadata: " + merr;
        return false;
    }
    basalt::core::Json meta_j, e_lay;
    if (!basalt::core::parse_json(reinterpret_cast<const char*>(meta_raw.data()), meta_raw.size(), meta_j, merr) ||
        !basalt::core::parse_json(reinterpret_cast<const char*>(e_lay_raw.data()), e_lay_raw.size(), e_lay, merr)) {
        if (err) *err = "failed parsing meta/experts.layout: " + merr;
        return false;
    }
    std::map<std::string, DenseIndexEntry> d_index;
    if (!parse_dense_index(std::string(reinterpret_cast<const char*>(d_idx_raw.data()), d_idx_raw.size()),
                           &d_index, err)) {
        return false;
    }

    std::vector<int> packed_layers;
    if (const auto* lj = meta_j.get("layers")) {
        for (const auto& item : lj->items) packed_layers.push_back(static_cast<int>(item.i64()));
    }
    const bool has_full_40 = (packed_layers.size() == 40);
    if (!has_full_40 && !cfg.bench_40layer_cyclic) {
        if (err) *err = "partial pack requires --bench-40layer-cyclic (has " + std::to_string(packed_layers.size()) + " layers)";
        return false;
    }

    cudaStream_t cs = nullptr, hs = nullptr;
    if (!ck_cu(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "cudaStreamCreate compute", err)) return false;
    if (!ck_cu(cudaStreamCreateWithFlags(&hs, cudaStreamNonBlocking), "cudaStreamCreate h2d", err)) {
        cudaStreamDestroy(cs);
        return false;
    }
    compute_stream_ = cs;
    h2d_stream_ = hs;
    for (int i = 0; i < 2; ++i) {
        cudaEvent_t e1 = nullptr, e2 = nullptr;
        if (!ck_cu(cudaEventCreateWithFlags(&e1, cudaEventDisableTiming), "event", err) ||
            !ck_cu(cudaEventCreateWithFlags(&e2, cudaEventDisableTiming), "event", err)) {
            shutdown();
            return false;
        }
        ev_h2d_done_[i] = e1;
        ev_comp_done_[i] = e2;
    }

    if (!blas_.init(compute_stream_, err)) { shutdown(); return false; }

    const int total_tokens = cfg.max_tokens * std::max(1, cfg.batch_size);
    const int eff_chunk = (cfg.batch_size >= 3) ? std::min(cfg.chunk_tokens, 1024) : cfg.chunk_tokens;
    cfg_.chunk_tokens = eff_chunk;
    if (!ws_.init(total_tokens, eff_chunk, err)) { shutdown(); return false; }

    MhlMoeConfig mcfg;
    mcfg.two_term = true;
    const int moe_slice_tokens = std::min(total_tokens, 8500);
    if (!moe_runner_.init(mcfg, moe_slice_tokens, merr)) {
        if (err) *err = "MhlMoeRunner init failed: " + merr;
        shutdown();
        return false;
    }

    if (!cfg.lora_path.empty()) {
        if (!lora_.load_safetensors(cfg.lora_path, cfg.lora_strength, cfg.chunk_tokens, err)) {
            shutdown();
            return false;
        }
        lora_hook_ = [this](int layer_idx, int mod_id, const uint16_t* d_x_bf16, int M, int N, int K,
                            float* d_out_f32, std::string* lerr) -> bool {
            const int src_layer = (layer_idx >= 0 && layer_idx < static_cast<int>(layers_.size()))
                                      ? layers_[static_cast<size_t>(layer_idx)].source_layer
                                      : layer_idx;
            return lora_.apply(src_layer, mod_id, d_x_bf16, M, N, K, d_out_f32, compute_stream_, lerr);
        };
    }

    // Load lightweight adapters onto VRAM (~21.3 MiB); keep 503 MB text_embedder off VRAM
    std::vector<uint8_t> adapter_blob;
    size_t off_vew = 0, off_veb = 0, off_aew = 0, off_aeb = 0, off_vfw = 0, off_afw = 0;
    if (!read_f32_entry(d_index, pack_dense_path_, pack_dense_offset_, "pre_adapter.video_embedder.weight",
                        &adapter_blob, &off_vew, nullptr, err) ||
        !read_f32_entry(d_index, pack_dense_path_, pack_dense_offset_, "pre_adapter.video_embedder.bias",
                        &adapter_blob, &off_veb, nullptr, err) ||
        !read_f32_entry(d_index, pack_dense_path_, pack_dense_offset_, "pre_adapter.audio_embedder.weight",
                        &adapter_blob, &off_aew, nullptr, err) ||
        !read_f32_entry(d_index, pack_dense_path_, pack_dense_offset_, "pre_adapter.audio_embedder.bias",
                        &adapter_blob, &off_aeb, nullptr, err) ||
        !read_f32_entry(d_index, pack_dense_path_, pack_dense_offset_, "post_adapter.final_linear_video.weight",
                        &adapter_blob, &off_vfw, nullptr, err) ||
        !read_f32_entry(d_index, pack_dense_path_, pack_dense_offset_, "post_adapter.final_linear_audio.weight",
                        &adapter_blob, &off_afw, nullptr, err)) {
        shutdown();
        return false;
    }
    if (d_index.count("pre_adapter.text_embedder.weight") && d_index.count("pre_adapter.text_embedder.bias")) {
        text_emb_w_entry_ = d_index.at("pre_adapter.text_embedder.weight");
        text_emb_b_entry_ = d_index.at("pre_adapter.text_embedder.bias");
        has_text_emb_ = true;
    }
    if (!ck_cu(cudaMalloc(&d_adapters_, adapter_blob.size()), "cudaMalloc d_adapters", err) ||
        !ck_cu(cudaMemcpy(d_adapters_, adapter_blob.data(), adapter_blob.size(), cudaMemcpyHostToDevice),
               "cudaMemcpy d_adapters", err)) {
        shutdown();
        return false;
    }
    d_vid_emb_w_ = reinterpret_cast<const float*>(d_adapters_ + off_vew);
    d_vid_emb_b_ = reinterpret_cast<const float*>(d_adapters_ + off_veb);
    d_aud_emb_w_ = reinterpret_cast<const float*>(d_adapters_ + off_aew);
    d_aud_emb_b_ = reinterpret_cast<const float*>(d_adapters_ + off_aeb);
    d_vid_fin_w_ = reinterpret_cast<const float*>(d_adapters_ + off_vfw);
    d_aud_fin_w_ = reinterpret_cast<const float*>(d_adapters_ + off_afw);

    const size_t head_bytes = static_cast<size_t>(e_lay.get("head_bytes")->u64());
    basalt::streaming::TierPlanRequest req;
    req.vram_budget_mib = cfg.vram_budget_mib;
    req.ram_budget_gib = cfg.ram_budget_gib;
    req.batch_size = std::max(1, cfg.batch_size);
    req.seq_len_per_clip = cfg.max_tokens;
    req.has_lora = lora_.loaded();
    req.lora_bytes = lora_.loaded() ? lora_.vram_bytes() : 0;
    req.adapters_bytes = adapter_blob.size();
    req.workspace_bytes = ws_.allocated_bytes() + 740ULL * 1024 * 1024;
    req.moe_head_bytes = head_bytes;
    plan_ = basalt::streaming::plan_magi2_tiers(req);
    basalt::log::info("magi2", "%s", basalt::streaming::format_tier_plan(plan_, req).c_str());

    // Build MoE head chunk table
    const auto* exp_sec = mf.find("experts");
    std::vector<std::tuple<int, uint64_t, uint64_t, uint64_t>> parsed_chunks;
    if (!parse_chunks_full(std::string(reinterpret_cast<const char*>(e_lay_raw.data()), e_lay_raw.size()), &parsed_chunks)) {
        if (err) *err = "failed parsing full chunks table from experts.layout";
        shutdown();
        return false;
    }
    basalt::streaming::StreamerConfig scfg;
    scfg.pack_path = exp_sec->path;
    scfg.slot_bytes = head_bytes;
    scfg.io_workers = cfg.io_workers;
    std::map<int, int> layer_to_chunk_base;
    for (size_t idx = 0; idx < parsed_chunks.size(); ++idx) {
        const auto& [l, off, aligned, nbytes] = parsed_chunks[idx];
        if (layer_to_chunk_base.find(l) == layer_to_chunk_base.end()) {
            layer_to_chunk_base[l] = static_cast<int>(idx);
        }
        scfg.chunks.push_back(basalt::streaming::ChunkSpan{
            exp_sec->offset + off, aligned, nbytes,
        });
    }
    if (cfg.pinned_moe_heads_override >= 0) {
        scfg.pinned_prefix_chunks = static_cast<size_t>(cfg.pinned_moe_heads_override);
    } else if (!has_full_40) {
        scfg.pinned_prefix_chunks = 0; // Cyclic test measures real O_DIRECT NVMe reads across 36 MoE layers
    } else {
        scfg.pinned_prefix_chunks = static_cast<size_t>(plan_.ram_pinned_moe_heads);
    }
    if (!streamer_.init(scfg, merr)) {
        if (err) *err = "CyclicStreamer init failed: " + merr;
        shutdown();
        return false;
    }

    // Load unique source layers into VRAM or pinned RAM according to TierPlan
    layers_.resize(kNumLayers);
    moe_head_base_.assign(kNumLayers, -1);
    std::map<int, LayerSlot> source_cache;
    int pinned_dense_left = plan_.vram_pinned_dense_count;
    int pinned_moe_left = plan_.vram_pinned_moe_non_expert_count;

    auto map_src = [&](int l) -> int {
        if (has_full_40) return l;
        if (l == 0 || l == 38) return 0;
        if (l == 1 || l == 39) return 1;
        return 2;
    };

    for (int l = 0; l < kNumLayers; ++l) {
        const bool is_dense = (l == 0 || l == 1 || l == 38 || l == 39);
        const int src_l = map_src(l);
        if (!is_dense) {
            auto it = layer_to_chunk_base.find(src_l);
            if (it == layer_to_chunk_base.end()) {
                if (err) *err = "missing MoE heads for source layer " + std::to_string(src_l);
                shutdown();
                return false;
            }
            moe_head_base_[l] = it->second;
        }
        auto cached = source_cache.find(src_l);
        if (cached != source_cache.end()) {
            layers_[l].source_layer = src_l;
            layers_[l].is_dense = is_dense;
            layers_[l].dense_off = cached->second.dense_off;
            layers_[l].moe_off = cached->second.moe_off;
            layers_[l].d_pinned = cached->second.d_pinned;
            layers_[l].h_pinned = cached->second.h_pinned;
            layers_[l].blob_bytes = cached->second.blob_bytes;
            continue;
        }
        std::vector<uint8_t> h_blob;
        LayerSlot slot;
        slot.source_layer = src_l;
        slot.is_dense = is_dense;
        if (is_dense) {
            if (!build_dense_layer_blob(d_index, pack_dense_path_, pack_dense_offset_, src_l,
                                        &h_blob, &slot.dense_off, err)) {
                shutdown();
                return false;
            }
        } else {
            if (!build_moe_layer_blob(d_index, pack_dense_path_, pack_dense_offset_, src_l,
                                      &h_blob, &slot.moe_off, err)) {
                shutdown();
                return false;
            }
        }
        slot.blob_bytes = h_blob.size();
        slot.owns_alloc = true;
        const bool pin_vram = is_dense ? (pinned_dense_left-- > 0) : (pinned_moe_left-- > 0);
        if (pin_vram) {
            if (!ck_cu(cudaMalloc(&slot.d_pinned, slot.blob_bytes), "cudaMalloc pinned layer", err) ||
                !ck_cu(cudaMemcpy(slot.d_pinned, h_blob.data(), slot.blob_bytes, cudaMemcpyHostToDevice),
                       "cudaMemcpy pinned layer", err)) {
                shutdown();
                return false;
            }
        } else {
            if (!ck_cu(cudaMallocHost(&slot.h_pinned, slot.blob_bytes), "cudaMallocHost layer", err)) {
                shutdown();
                return false;
            }
            std::memcpy(slot.h_pinned, h_blob.data(), slot.blob_bytes);
        }
        layers_[l] = slot;
        source_cache[src_l] = slot;
    }

    // Track ownership cleanly: only distinct allocations live in source_cache; clear duplicates before shutdown?
    // Even simpler: keep nonexp ring allocated only if needed, and in shutdown free unique pointers!
    // Wait: fix double-free if layers_ shares pointers across cyclic layers!
    // Let us assign ownership cleanly: mark non-first references or check uniqueness in shutdown().
    if (plan_.vram_non_expert_ring_bytes > 0) {
        nonexp_ring_slot_bytes_ = align_up(plan_.vram_non_expert_ring_bytes / 2, 256);
        for (int i = 0; i < 2; ++i) {
            if (!ck_cu(cudaMalloc(&d_nonexp_ring_[i], nonexp_ring_slot_bytes_), "cudaMalloc nonexp_ring", err)) {
                shutdown();
                return false;
            }
        }
    }
    return true;
}

bool Magi2Engine::embed_text_once(const std::vector<float>& text_f32, std::vector<uint16_t>* out_bf16,
                                  std::string* err) {
    out_bf16->clear();
    if (text_f32.empty() || !has_text_emb_) return true;
    const int n_text = static_cast<int>(text_f32.size() / 5120);
    if (n_text <= 0) return true;
    out_bf16->resize(static_cast<size_t>(n_text) * 24576);

    std::ifstream f(pack_dense_path_, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open pack for text_embedder";
        return false;
    }
    std::vector<float> h_bias(24576);
    f.seekg(static_cast<std::streamoff>(pack_dense_offset_ + text_emb_b_entry_.offset), std::ios::beg);
    f.read(reinterpret_cast<char*>(h_bias.data()), 24576 * sizeof(float));

    // Stream text_embedder rows in 4096-row slabs (~84 MB) into ws.d_chunk_a
    const int max_slab_a = static_cast<int>((static_cast<size_t>(ws_.chunk_tokens()) * 32768 - 8192) / 5120);
    const int kRowSlab = std::min(4096, std::max(64, max_slab_a & ~63));
    const int chunk_t = std::min(n_text, std::min(ws_.chunk_tokens(), 1024));
    std::vector<float> h_w_slab(static_cast<size_t>(kRowSlab) * 5120);
    float* d_w = static_cast<float*>(ws_.d_chunk_a);
    float* d_b = d_w + static_cast<size_t>(kRowSlab) * 5120;
    float* d_x = static_cast<float*>(ws_.d_chunk_b);
    float* d_y = d_x + static_cast<size_t>(chunk_t) * 5120;
    uint16_t* d_y_bf = ws_.d_chunk_bf16;
    std::vector<uint16_t> h_slab_bf(static_cast<size_t>(chunk_t) * kRowSlab);

    for (int row0 = 0; row0 < 24576; row0 += kRowSlab) {
        const int rows_cur = std::min(kRowSlab, 24576 - row0);
        f.seekg(static_cast<std::streamoff>(pack_dense_offset_ + text_emb_w_entry_.offset +
                                           static_cast<uint64_t>(row0) * 5120 * 4),
                std::ios::beg);
        f.read(reinterpret_cast<char*>(h_w_slab.data()), static_cast<std::streamsize>(static_cast<size_t>(rows_cur) * 5120 * 4));
        cudaMemcpy(d_w, h_w_slab.data(), static_cast<size_t>(rows_cur) * 5120 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, h_bias.data() + row0, static_cast<size_t>(rows_cur) * 4, cudaMemcpyHostToDevice);

        for (int t0 = 0; t0 < n_text; t0 += chunk_t) {
            const int len = std::min(chunk_t, n_text - t0);
            cudaMemcpy(d_x, text_f32.data() + static_cast<size_t>(t0) * 5120,
                       static_cast<size_t>(len) * 5120 * 4, cudaMemcpyHostToDevice);
            if (!blas_.gemm_f32_tn(len, rows_cur, 5120, 1.0f, d_x, d_w, 0.0f, d_y, err)) return false;
            add_bias_f32(d_y, d_b, len, rows_cur, compute_stream_);
            f32_to_bf16(d_y, len * rows_cur, d_y_bf, compute_stream_);
            cudaStreamSynchronize(static_cast<cudaStream_t>(compute_stream_));
            cudaMemcpy(h_slab_bf.data(), d_y_bf, static_cast<size_t>(len) * rows_cur * 2, cudaMemcpyDeviceToHost);
            for (int i = 0; i < len; ++i) {
                std::memcpy(out_bf16->data() + static_cast<size_t>(t0 + i) * 24576 + row0,
                            h_slab_bf.data() + static_cast<size_t>(i) * rows_cur,
                            static_cast<size_t>(rows_cur) * 2);
            }
        }
    }
    return true;
}

bool Magi2Engine::forward_step(const Magi2Conditioning& cond, const std::vector<uint16_t>& text_emb_bf16,
                               const float* raw_t, float* v_out_f32, Magi2StepMetrics* metrics, std::string* err,
                               int step_idx, int total_steps) {
    const int S = cond.n_tokens;
    if (S <= 0 || S > ws_.max_tokens()) {
        if (err) *err = "forward_step invalid token count";
        return false;
    }

    Magi2StepMetrics m{};
    const auto t_step0 = basalt::platform::now_us();

    std::vector<int32_t> perm, inv_perm, vid_idx, aud_idx, txt_idx;
    int mod_sizes[3] = {};
    build_sequence_indices(cond.modality, &perm, &inv_perm, mod_sizes, &vid_idx, &aud_idx, &txt_idx);
    std::vector<float> time_f32(static_cast<size_t>(S) * 64);
    basalt::diffusion::compute_sinusoidal_time_emb(raw_t, S, 64, time_f32.data());

    cudaStream_t cs = static_cast<cudaStream_t>(compute_stream_);
    cudaStream_t hs = static_cast<cudaStream_t>(h2d_stream_);
    cudaMemcpyAsync(ws_.d_perm, perm.data(), static_cast<size_t>(S) * 4, cudaMemcpyHostToDevice, cs);
    if (!cond.spans.empty()) {
        cudaMemcpyAsync(ws_.d_spans, cond.spans.data(), cond.spans.size() * sizeof(ClipSpan), cudaMemcpyHostToDevice, cs);
    }

    // Build hidden_seq [S, 24576] BF16 inside ws.d_q_seq (d_arena_a_[0..49152*S))
    uint16_t* d_hidden_seq = ws_.d_hidden_seq;
    cudaMemsetAsync(d_hidden_seq, 0, static_cast<size_t>(S) * 24576 * 2, cs);

    auto run_idx_slice = [&](const std::vector<int32_t>& idx_vec, const float* w, const float* b, int in_c) -> bool {
        const int n_m = static_cast<int>(idx_vec.size());
        if (n_m == 0) return true;
        int32_t* d_idx = reinterpret_cast<int32_t*>(ws_.d_chunk_bf16);
        float* d_in_gather = static_cast<float*>(ws_.d_chunk_b);
        float* d_emb_out = static_cast<float*>(ws_.d_chunk_a);
        const int step = std::max(1, std::min(ws_.chunk_tokens() / 2, 512));
        // Upload full latents into ws.d_inp area temporarily? Better: gather on host for small S (< 68k)!
        std::vector<float> h_in(static_cast<size_t>(step) * in_c);
        for (int off = 0; off < n_m; off += step) {
            const int len = std::min(step, n_m - off);
            for (int i = 0; i < len; ++i) {
                std::memcpy(h_in.data() + static_cast<size_t>(i) * in_c,
                            cond.latents.data() + static_cast<size_t>(idx_vec[off + i]) * 64,
                            static_cast<size_t>(in_c) * 4);
            }
            cudaMemcpyAsync(d_idx, idx_vec.data() + off, static_cast<size_t>(len) * 4, cudaMemcpyHostToDevice, cs);
            cudaMemcpyAsync(d_in_gather, h_in.data(), static_cast<size_t>(len) * in_c * 4, cudaMemcpyHostToDevice, cs);
            if (!blas_.gemm_f32_tn(len, 24576, in_c, 1.0f, d_in_gather, w, 0.0f, d_emb_out, err)) return false;
            add_bias_f32(d_emb_out, b, len, 24576, cs);
            scatter_f32_to_bf16(d_emb_out, d_idx, len, 24576, d_hidden_seq, cs);
            cudaStreamSynchronize(cs);
        }
        return true;
    };

    if (!txt_idx.empty() && text_emb_bf16.size() >= txt_idx.size() * 24576) {
        const int n_t = static_cast<int>(txt_idx.size());
        const int step = std::max(1, std::min(ws_.chunk_tokens() / 2, 512));
        for (int off = 0; off < n_t; off += step) {
            const int len = std::min(step, n_t - off);
            int32_t* d_idx = reinterpret_cast<int32_t*>(ws_.d_chunk_a);
            cudaMemcpyAsync(d_idx, txt_idx.data() + off, static_cast<size_t>(len) * 4, cudaMemcpyHostToDevice, cs);
            cudaMemcpyAsync(ws_.d_chunk_bf16, text_emb_bf16.data() + static_cast<size_t>(off) * 24576,
                            static_cast<size_t>(len) * 24576 * 2, cudaMemcpyHostToDevice, cs);
            scatter_rows_bf16(ws_.d_chunk_bf16, d_idx, len, 24576, d_hidden_seq, cs);
            cudaStreamSynchronize(cs);
        }
    }
    if (!run_idx_slice(vid_idx, d_vid_emb_w_, d_vid_emb_b_, 48)) return false;
    if (!run_idx_slice(aud_idx, d_aud_emb_w_, d_aud_emb_b_, 64)) return false;

    cudaMemcpyAsync(ws_.d_chunk_a, time_f32.data(), static_cast<size_t>(S) * 64 * 4, cudaMemcpyHostToDevice, cs);
    overlay_time_bf16(static_cast<const float*>(ws_.d_chunk_a), S, 64, 24576, d_hidden_seq, cs);
    permute_rows_bf16(d_hidden_seq, ws_.d_perm, S, 24576, ws_.d_streams, cs);

    cudaMemcpyAsync(ws_.d_chunk_a, cond.coords.data(), static_cast<size_t>(S) * 10 * 4, cudaMemcpyHostToDevice, cs);
    compute_fourier_rope(static_cast<const float*>(ws_.d_chunk_a), S, kRopeDim, true, ws_.d_rope, cs);
    cudaStreamSynchronize(cs);
    m.pre_ms = static_cast<double>(basalt::platform::now_us() - t_step0) * 1e-3;

    // 40-Layer DiT sweep with 2-slot non-expert VRAM ring
    const ClipSpan* d_sp = cond.spans.empty() ? nullptr : ws_.d_spans;
    const int n_clips = cond.spans.empty() ? 1 : static_cast<int>(cond.spans.size());
    int max_clip_len = S;
    if (!cond.spans.empty()) {
        max_clip_len = 0;
        for (const auto& sp : cond.spans) max_clip_len = std::max(max_clip_len, sp.end - sp.start);
    }

    std::vector<int> layer_ring_slot(kNumLayers, -1);
    int next_ring = 0;
    for (int l = 0; l < kNumLayers; ++l) {
        if (!layers_[static_cast<size_t>(l)].d_pinned) {
            layer_ring_slot[static_cast<size_t>(l)] = (next_ring++) & 1;
        }
    }
    auto enqueue_nonexp = [&](int idx) {
        const int slot = layer_ring_slot[static_cast<size_t>(idx)];
        if (slot < 0) return;
        const auto& lslot = layers_[static_cast<size_t>(idx)];
        cudaStreamWaitEvent(hs, static_cast<cudaEvent_t>(ev_comp_done_[slot]), 0);
        cudaMemcpyAsync(d_nonexp_ring_[slot], lslot.h_pinned, lslot.blob_bytes, cudaMemcpyHostToDevice, hs);
        cudaEventRecord(static_cast<cudaEvent_t>(ev_h2d_done_[slot]), hs);
    };
    for (int l = 0; l < kNumLayers; ++l) {
        if (layer_ring_slot[static_cast<size_t>(l)] >= 0) { enqueue_nonexp(l); break; }
    }

    const size_t stream_elems = static_cast<size_t>(S) * 4 * kHiddenSize;
    auto gpu_sub_to_host = [&](const uint16_t* d_cur, const std::vector<uint16_t>& h_base,
                               std::vector<uint16_t>* h_diff) {
        h_diff->resize(stream_elems);
        const size_t step_e = static_cast<size_t>(ws_.chunk_tokens()) * 4 * kHiddenSize;
        uint16_t* d_tmp_b = static_cast<uint16_t*>(ws_.d_chunk_a);
        uint16_t* d_tmp_out = d_tmp_b + step_e;
        for (size_t off = 0; off < stream_elems; off += step_e) {
            const size_t cnt = std::min(step_e, stream_elems - off);
            cudaMemcpyAsync(d_tmp_b, h_base.data() + off, cnt * 2, cudaMemcpyHostToDevice, cs);
            sub_bf16(d_cur + off, d_tmp_b, cnt, d_tmp_out, cs);
            cudaMemcpyAsync(h_diff->data() + off, d_tmp_out, cnt * 2, cudaMemcpyDeviceToHost, cs);
            cudaStreamSynchronize(cs);
        }
    };
    auto host_add_to_gpu = [&](uint16_t* d_dst, const std::vector<uint16_t>& h_delta) {
        const size_t step_e = static_cast<size_t>(ws_.chunk_tokens()) * 4 * kHiddenSize;
        uint16_t* d_tmp = static_cast<uint16_t*>(ws_.d_chunk_a);
        for (size_t off = 0; off < stream_elems; off += step_e) {
            const size_t cnt = std::min(step_e, stream_elems - off);
            cudaMemcpyAsync(d_tmp, h_delta.data() + off, cnt * 2, cudaMemcpyHostToDevice, cs);
            add_bf16_inplace(d_dst + off, d_tmp, cnt, cs);
            cudaStreamSynchronize(cs);
        }
    };

    if (cfg_.fbc_enabled) {
        fbc_snap_pre_.resize(stream_elems);
        cudaMemcpyAsync(fbc_snap_pre_.data(), ws_.d_streams, stream_elems * 2, cudaMemcpyDeviceToHost, cs);
        cudaStreamSynchronize(cs);
        if (step_idx == 0) fbc_has_prev_ = false;
    }

    const auto* lora_ptr = lora_.loaded() ? &lora_hook_ : nullptr;
    for (int l = 0; l < kNumLayers; ++l) {
        if (cfg_.fbc_enabled && l == 2 && m.fbc_hit) {
            if (layer_ring_slot[38] >= 0) enqueue_nonexp(38);
            l = 37;
            continue;
        }
        const auto& ls = layers_[static_cast<size_t>(l)];
        const int cur_slot = layer_ring_slot[static_cast<size_t>(l)];
        const uint8_t* d_blob = ls.d_pinned;
        if (cur_slot >= 0) {
            cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(ev_h2d_done_[cur_slot]), 0);
            d_blob = d_nonexp_ring_[cur_slot];
        }
        // Overlap next unpinned non-expert H2D on h2d_stream while layer l runs on compute_stream
        for (int ln = l + 1; ln < kNumLayers; ++ln) {
            if (layer_ring_slot[static_cast<size_t>(ln)] >= 0) {
                if (layer_ring_slot[static_cast<size_t>(ln)] != cur_slot) enqueue_nonexp(ln);
                break;
            }
        }
        // Overlap first MoE layer Head 0 NVMe prefetch during Dense L1
        if (l == 1 && kNumLayers > 2 && moe_head_base_[2] >= 0) {
            if (!streamer_.prefetch(static_cast<size_t>(moe_head_base_[2]), *err)) return false;
        }

        const auto tl0 = basalt::platform::now_us();
        if (ls.is_dense) {
            if (!run_dense_layer(d_blob, ls.dense_off, blas_, ws_, S, mod_sizes, d_sp, n_clips,
                                 max_clip_len, cond.valid_tokens, cs, err, cfg_.dense_terms)) {
                return false;
            }
            cudaStreamSynchronize(cs);
            m.dense_ms += static_cast<double>(basalt::platform::now_us() - tl0) * 1e-3;
        } else {
            const int next_head0 = (l + 1 < kNumLayers && !layers_[static_cast<size_t>(l + 1)].is_dense)
                                       ? moe_head_base_[static_cast<size_t>(l + 1)]
                                       : -1;
            streamer_.reset_stats();
            if (!run_moe_layer(l, d_blob, ls.moe_off, blas_, moe_runner_, streamer_, moe_head_base_[l],
                               ws_, S, mod_sizes, d_sp, n_clips, max_clip_len, cond.valid_tokens,
                               lora_ptr, cs, err, next_head0, cfg_.dense_terms)) {
                return false;
            }
            cudaStreamSynchronize(cs);
            const auto st = streamer_.stats();
            m.moe_nvme_ms += st.nvme_read_ms;
            m.moe_h2d_ms += st.h2d_copy_ms;
            m.moe_routed_wall_ms += static_cast<double>(basalt::platform::now_us() - tl0) * 1e-3;
        }
        if (cur_slot >= 0) {
            cudaEventRecord(static_cast<cudaEvent_t>(ev_comp_done_[cur_slot]), cs);
        }
        if (cfg_.fbc_enabled && l == 1) {
            std::vector<uint16_t> cur_l1_res;
            gpu_sub_to_host(ws_.d_streams, fbc_snap_pre_, &cur_l1_res);
            bool hit = false;
            if (fbc_has_prev_ && step_idx >= 1 && step_idx + 1 < total_steps &&
                fbc_prev_l1_res_.size() == stream_elems && fbc_cached_moe_res_.size() == stream_elems) {
                double d_vid = 0.0, n_vid = 0.0, d_aud = 0.0, n_aud = 0.0;
                const size_t step_tok = static_cast<size_t>(ws_.chunk_tokens());
                const size_t row_e = 4 * kHiddenSize;
                for (int off_t = 0; off_t < mod_sizes[0] + mod_sizes[1]; off_t += static_cast<int>(step_tok)) {
                    const int len_t = std::min(static_cast<int>(step_tok), (mod_sizes[0] + mod_sizes[1]) - off_t);
                    const int cur_v = std::max(0, std::min(len_t, mod_sizes[0] - off_t));
                    const int cur_a = len_t - cur_v;
                    uint16_t* d_c = static_cast<uint16_t*>(ws_.d_chunk_a);
                    uint16_t* d_p = d_c + static_cast<size_t>(len_t) * row_e;
                    cudaMemcpyAsync(d_c, cur_l1_res.data() + static_cast<size_t>(off_t) * row_e,
                                    static_cast<size_t>(len_t) * row_e * 2, cudaMemcpyHostToDevice, cs);
                    cudaMemcpyAsync(d_p, fbc_prev_l1_res_.data() + static_cast<size_t>(off_t) * row_e,
                                    static_cast<size_t>(len_t) * row_e * 2, cudaMemcpyHostToDevice, cs);
                    double st4[4] = {};
                    l1_diff_bf16_segments(d_c, d_p, cur_v, cur_a, static_cast<int>(row_e), st4, cs);
                    d_vid += st4[0]; n_vid += st4[1]; d_aud += st4[2]; n_aud += st4[3];
                }
                const double rel_vid = d_vid / std::max(1e-6, n_vid);
                const double rel_aud = (n_aud > 0.0) ? (d_aud / std::max(1e-6, n_aud)) : 0.0;
                hit = (rel_vid < cfg_.fbc_threshold) && (rel_aud < cfg_.fbc_threshold * 0.5);
                basalt::log::info("magi2", "[fbc] step=%d delta_vid=%.4f delta_aud=%.4f (thresh=%.4f) -> %s",
                                  step_idx + 1, rel_vid, rel_aud, cfg_.fbc_threshold, hit ? "HIT" : "MISS");
            }
            if (hit) {
                host_add_to_gpu(ws_.d_streams, fbc_cached_moe_res_);
                m.fbc_hit = true;
            } else {
                fbc_prev_l1_res_ = std::move(cur_l1_res);
                fbc_has_prev_ = true;
                cudaMemcpyAsync(fbc_snap_pre_.data(), ws_.d_streams, stream_elems * 2, cudaMemcpyDeviceToHost, cs);
                cudaStreamSynchronize(cs);
            }
        }
        if (cfg_.fbc_enabled && l == 37 && !m.fbc_hit) {
            gpu_sub_to_host(ws_.d_streams, fbc_snap_pre_, &fbc_cached_moe_res_);
        }
    }

    // PostAdapter: hidden_seq = hidden_mod[inv_perm], unscaled RMSNorm -> final_linear_{video,audio}
    const auto tp0 = basalt::platform::now_us();
    int32_t* d_inv = ws_.d_perm; // reuse ws.d_perm after layers complete
    cudaMemcpyAsync(d_inv, inv_perm.data(), static_cast<size_t>(S) * 4, cudaMemcpyHostToDevice, cs);
    permute_rows_bf16(ws_.d_streams, d_inv, S, 24576, d_hidden_seq, cs);

    std::fill(v_out_f32, v_out_f32 + static_cast<size_t>(S) * 64, 0.0f);
    auto run_post_mod = [&](const std::vector<int32_t>& idx_vec, const float* w, int out_c) -> bool {
        const int n_m = static_cast<int>(idx_vec.size());
        if (n_m == 0) return true;
        const int step = std::max(1, std::min(ws_.chunk_tokens() / 2, 512));
        std::vector<float> h_out(static_cast<size_t>(step) * out_c);
        for (int off = 0; off < n_m; off += step) {
            const int len = std::min(step, n_m - off);
            int32_t* d_idx = reinterpret_cast<int32_t*>(ws_.d_chunk_a) + static_cast<size_t>(step) * 24576;
            float* d_norm = static_cast<float*>(ws_.d_chunk_a);
            float* d_y = static_cast<float*>(ws_.d_chunk_b);
            cudaMemcpyAsync(d_idx, idx_vec.data() + off, static_cast<size_t>(len) * 4, cudaMemcpyHostToDevice, cs);
            gather_rows_bf16(d_hidden_seq, d_idx, len, 24576, ws_.d_chunk_bf16, cs);
            rms_norm_unscaled_bf16_to_f32(ws_.d_chunk_bf16, len, 24576, 1e-6f, d_norm, cs);
            if (!blas_.gemm_f32_tn(len, out_c, 24576, 1.0f, d_norm, w, 0.0f, d_y, err)) return false;
            cudaMemcpyAsync(h_out.data(), d_y, static_cast<size_t>(len) * out_c * 4, cudaMemcpyDeviceToHost, cs);
            cudaStreamSynchronize(cs);
            for (int i = 0; i < len; ++i) {
                std::memcpy(v_out_f32 + static_cast<size_t>(idx_vec[off + i]) * 64,
                            h_out.data() + static_cast<size_t>(i) * out_c,
                            static_cast<size_t>(out_c) * 4);
            }
        }
        return true;
    };
    if (!run_post_mod(vid_idx, d_vid_fin_w_, 48)) return false;
    if (!run_post_mod(aud_idx, d_aud_fin_w_, 64)) return false;
    m.post_ms = static_cast<double>(basalt::platform::now_us() - tp0) * 1e-3;
    m.total_ms = static_cast<double>(basalt::platform::now_us() - t_step0) * 1e-3;

    size_t vfree = 0, vtotal = 0;
    cudaMemGetInfo(&vfree, &vtotal);
    m.peak_vram_gib = static_cast<double>(vtotal - vfree) / (1024.0 * 1024.0 * 1024.0);
    if (metrics) *metrics = m;
    return true;
}

bool Magi2Engine::sample(Magi2Conditioning& cond, const basalt::diffusion::DualEulerConfig& euler,
                         std::vector<Magi2StepMetrics>* step_metrics, std::string* err) {
    std::vector<uint16_t> text_emb_bf16;
    if (!embed_text_once(cond.text, &text_emb_bf16, err)) return false;

    const auto vid_sched = basalt::diffusion::make_shifted_schedule(euler.steps, euler.video_shift);
    const auto aud_sched = basalt::diffusion::make_shifted_schedule(euler.steps, euler.audio_shift);
    std::vector<float> raw_t(static_cast<size_t>(cond.n_tokens), 0.0f);
    std::vector<float> v_pred(static_cast<size_t>(cond.n_tokens) * 64, 0.0f);

    if (step_metrics) step_metrics->clear();
    for (int st = 0; st < euler.steps; ++st) {
        const float tv = vid_sched[static_cast<size_t>(st)];
        const float ta = aud_sched[static_cast<size_t>(st)];
        for (int i = 0; i < cond.n_tokens; ++i) {
            const uint8_t m = cond.modality[static_cast<size_t>(i)];
            if (m == basalt::diffusion::kModVideo) {
                raw_t[static_cast<size_t>(i)] = (!cond.hold_mask.empty() && cond.hold_mask[i]) ? 0.0f : tv;
            } else if (m == basalt::diffusion::kModAudio) {
                raw_t[static_cast<size_t>(i)] = ta;
            } else {
                raw_t[static_cast<size_t>(i)] = 0.0f;
            }
        }
        Magi2StepMetrics sm;
        if (!forward_step(cond, text_emb_bf16, raw_t.data(), v_pred.data(), &sm, err, st, euler.steps)) return false;
        const float dtv = tv - vid_sched[static_cast<size_t>(st + 1)];
        const float dta = ta - aud_sched[static_cast<size_t>(st + 1)];
        basalt::diffusion::euler_step_latents(
            v_pred.data(), cond.modality.data(),
            cond.hold_mask.empty() ? nullptr : cond.hold_mask.data(),
            cond.n_tokens, 64, dtv, dta, cond.latents.data());
        basalt::log::info("magi2", "step %d/%d total=%.1f ms (dense=%.1f moe=%.1f nvme=%.1f vram=%.2f GiB)",
                          st + 1, euler.steps, sm.total_ms, sm.dense_ms, sm.moe_routed_wall_ms,
                          sm.moe_nvme_ms, sm.peak_vram_gib);
        if (step_metrics) step_metrics->push_back(sm);
    }
    return true;
}

bool load_conditioning_safetensors(const std::string& path, Magi2Conditioning* out, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { if (err) *err = "cannot open conditioning: " + path; return false; }
    uint64_t hlen = 0;
    if (!f.read(reinterpret_cast<char*>(&hlen), 8)) { if (err) *err = "bad safetensors header"; return false; }
    std::string hstr(hlen, 0);
    f.read(hstr.data(), static_cast<std::streamsize>(hlen));
    basalt::core::Json root;
    std::string jerr;
    if (!basalt::core::parse_json(hstr.data(), hstr.size(), root, jerr)) { if (err) *err = jerr; return false; }
    const uint64_t base = 8 + hlen;

    auto read_vec = [&](const char* key, auto* vec, std::vector<int64_t>* shape = nullptr) -> bool {
        const auto* e = root.get(key);
        if (!e) return false;
        const auto* offs = e->get("data_offsets");
        const auto* sh = e->get("shape");
        if (shape && sh) {
            shape->clear();
            for (const auto& s : sh->items) shape->push_back(s.i64());
        }
        const uint64_t o0 = offs->items[0].u64();
        const uint64_t nb = offs->items[1].u64() - o0;
        vec->resize(nb / sizeof(typename std::remove_reference_t<decltype(*vec)>::value_type));
        f.seekg(static_cast<std::streamoff>(base + o0), std::ios::beg);
        f.read(reinterpret_cast<char*>(vec->data()), static_cast<std::streamsize>(nb));
        return true;
    };

    std::vector<int64_t> sh_lat;
    if (!read_vec("latents", &out->latents, &sh_lat) || sh_lat.size() != 2) {
        if (err) *err = "missing/invalid latents in " + path;
        return false;
    }
    out->n_tokens = static_cast<int>(sh_lat[0]);
    out->valid_tokens = out->n_tokens;
    read_vec("text", &out->text);
    read_vec("coords", &out->coords);
    read_vec("modality", &out->modality);
    read_vec("hold_mask", &out->hold_mask);
    std::vector<int32_t> meta_v;
    if (read_vec("meta_valid", &meta_v) && !meta_v.empty()) out->valid_tokens = meta_v[0];
    std::vector<int32_t> sp_raw;
    if (read_vec("spans", &sp_raw) && sp_raw.size() % 3 == 0) {
        out->spans.clear();
        for (size_t i = 0; i < sp_raw.size(); i += 3) {
            out->spans.push_back(ClipSpan{sp_raw[i], sp_raw[i + 1], sp_raw[i + 2]});
        }
    }
    return true;
}

bool save_latents_safetensors(const std::string& path, const std::vector<float>& latents,
                              int n_tokens, int channels, std::string* err) {
    const uint64_t nbytes = static_cast<uint64_t>(n_tokens) * channels * 4;
    std::ostringstream js;
    js << "{\"latents\":{\"dtype\":\"F32\",\"shape\":[" << n_tokens << "," << channels
       << "],\"data_offsets\":[0," << nbytes << "]}}";
    std::string h = js.str();
    while (h.size() % 8 != 0) h.push_back(' ');
    const uint64_t hlen = h.size();
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) { if (err) *err = "cannot write latents: " + path; return false; }
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(h.data(), static_cast<std::streamsize>(h.size()));
    ofs.write(reinterpret_cast<const char*>(latents.data()), static_cast<std::streamsize>(nbytes));
    return true;
}

}  // namespace basalt::models::magi2
