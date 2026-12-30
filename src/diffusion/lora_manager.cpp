#include "diffusion/lora_manager.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/platform/cublas_library.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace basalt::diffusion {

namespace {

constexpr size_t kAlign = 256;
size_t align_up(size_t n, size_t a = kAlign) { return (n + a - 1) / a * a; }

bool parse_module_key(const std::string& name, int* layer_idx, int* mod_id, bool* is_a) {
    // Format: block.layers.<L>.<submod>.lora_A or lora_B
    const std::string prefix = "block.layers.";
    if (name.compare(0, prefix.size(), prefix) != 0) return false;
    const size_t dot1 = name.find('.', prefix.size());
    if (dot1 == std::string::npos) return false;
    *layer_idx = std::atoi(name.substr(prefix.size(), dot1 - prefix.size()).c_str());
    const std::string rest = name.substr(dot1 + 1);
    if (rest == "attention.linear_qkv.lora_A") { *mod_id = 0; *is_a = true; return true; }
    if (rest == "attention.linear_qkv.lora_B") { *mod_id = 0; *is_a = false; return true; }
    if (rest == "attention.linear_proj.lora_A") { *mod_id = 1; *is_a = true; return true; }
    if (rest == "attention.linear_proj.lora_B") { *mod_id = 1; *is_a = false; return true; }
    if (rest == "mlp.shared_gate_up_proj.lora_A") { *mod_id = 2; *is_a = true; return true; }
    if (rest == "mlp.shared_gate_up_proj.lora_B") { *mod_id = 2; *is_a = false; return true; }
    if (rest == "mlp.shared_down_proj.lora_A") { *mod_id = 3; *is_a = true; return true; }
    if (rest == "mlp.shared_down_proj.lora_B") { *mod_id = 3; *is_a = false; return true; }
    return false;
}

struct PendingTensor {
    uint64_t off0 = 0;
    uint64_t bytes = 0;
    int rows = 0;
    int cols = 0;
    size_t vram_off = 0;
};

}  // namespace

LoraManager::~LoraManager() { destroy(); }

void LoraManager::destroy() {
    if (d_tmp_bf16_) { cudaFree(d_tmp_bf16_); d_tmp_bf16_ = nullptr; }
    if (d_blas_ws_) { cudaFree(d_blas_ws_); d_blas_ws_ = nullptr; }
    if (cublas_) { cublasDestroy(static_cast<cublasHandle_t>(cublas_)); cublas_ = nullptr; }
    if (d_weights_) { cudaFree(d_weights_); d_weights_ = nullptr; }
    total_vram_bytes_ = 0;
    tmp_rows_ = 0;
    rank_ = 0;
    scale_ = 1.0f;
    pairs_.clear();
}

bool LoraManager::init_blas(int scratch_rows, int rank, std::string* err) {
    const auto& lib = basalt::platform::cublas_library();
    if (!lib.loaded) {
        if (err) *err = basalt::platform::cublas_missing_line(lib);
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        if (err) *err = "LoraManager: cublasCreate failed";
        return false;
    }
    constexpr size_t kWsBytes = 2ULL * 1024 * 1024;
    if (cudaMalloc(&d_blas_ws_, kWsBytes) != cudaSuccess ||
        cublasSetWorkspace(h, d_blas_ws_, kWsBytes) != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(h);
        if (err) *err = "LoraManager: cublasSetWorkspace failed";
        return false;
    }
    cublas_ = h;
    tmp_rows_ = scratch_rows;
    if (cudaMalloc(reinterpret_cast<void**>(&d_tmp_bf16_),
                   static_cast<size_t>(tmp_rows_) * static_cast<size_t>(rank) * sizeof(uint16_t)) != cudaSuccess) {
        if (err) *err = "LoraManager: cudaMalloc d_tmp_bf16 failed";
        return false;
    }
    return true;
}

bool LoraManager::load_safetensors(const std::string& path, float strength, int max_chunk_tokens, std::string* err) {
    destroy();
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err) *err = "cannot open LoRA safetensors: " + path;
        return false;
    }
    uint64_t hlen = 0;
    if (!f.read(reinterpret_cast<char*>(&hlen), 8) || hlen == 0 || hlen > (64ULL << 20)) {
        if (err) *err = "invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr_str(hlen, 0);
    if (!f.read(hdr_str.data(), static_cast<std::streamsize>(hlen))) {
        if (err) *err = "failed reading safetensors header in " + path;
        return false;
    }
    basalt::core::Json root;
    if (!basalt::core::parse_json(hdr_str.data(), hdr_str.size(), root, *err)) return false;

    float alpha = 32.0f;
    int meta_rank = 0;
    if (const auto* meta = root.get("__metadata__")) {
        if (const auto* a = meta->get("lora_alpha")) alpha = std::stof(a->s);
        if (const auto* r = meta->get("lora_rank")) meta_rank = std::atoi(r->s.c_str());
    }

    struct SlotPending {
        PendingTensor a, b;
        bool has_a = false, has_b = false;
    };
    std::map<uint64_t, SlotPending> pending;
    size_t total_bytes = 0;

    for (const auto& [name, info] : root.members) {
        if (name == "__metadata__") continue;
        int layer = 0, mod_id = 0;
        bool is_a = false;
        if (!parse_module_key(name, &layer, &mod_id, &is_a)) continue;
        const auto* dt = info.get("dtype");
        const auto* sh = info.get("shape");
        const auto* offs = info.get("data_offsets");
        if (!dt || dt->s != "BF16" || !sh || sh->items.size() != 2 || !offs || offs->items.size() != 2) {
            if (err) *err = "unsupported LoRA tensor entry: " + name;
            return false;
        }
        PendingTensor pt;
        pt.rows = static_cast<int>(sh->items[0].i64());
        pt.cols = static_cast<int>(sh->items[1].i64());
        pt.off0 = offs->items[0].u64();
        pt.bytes = offs->items[1].u64() - pt.off0;
        pt.vram_off = total_bytes;
        total_bytes += align_up(pt.bytes);

        auto& slot = pending[make_key(layer, mod_id)];
        if (is_a) { slot.a = pt; slot.has_a = true; }
        else { slot.b = pt; slot.has_b = true; }
    }

    if (pending.empty()) {
        if (err) *err = "no MAGI-2 LoRA modules found in " + path;
        return false;
    }

    if (cudaMalloc(&d_weights_, total_bytes) != cudaSuccess) {
        if (err) *err = "cudaMalloc for DMD2 LoRA VRAM failed";
        return false;
    }
    total_vram_bytes_ = total_bytes;

    const uint64_t data_base = 8 + hlen;
    std::vector<uint8_t> staging;
    const uint8_t* base_gpu = static_cast<const uint8_t*>(d_weights_);

    for (const auto& [k, sp] : pending) {
        if (!sp.has_a || !sp.has_b || sp.a.rows != sp.b.cols) {
            if (err) *err = "mismatched lora_A/lora_B pair";
            destroy();
            return false;
        }
        if (rank_ == 0) rank_ = sp.a.rows;
        auto upload = [&](const PendingTensor& pt) -> bool {
            staging.resize(pt.bytes);
            f.seekg(static_cast<std::streamoff>(data_base + pt.off0), std::ios::beg);
            if (!f.read(reinterpret_cast<char*>(staging.data()), static_cast<std::streamsize>(pt.bytes))) {
                if (err) *err = "failed reading LoRA tensor bytes";
                return false;
            }
            return cudaMemcpy(static_cast<uint8_t*>(d_weights_) + pt.vram_off,
                              staging.data(), pt.bytes, cudaMemcpyHostToDevice) == cudaSuccess;
        };
        if (!upload(sp.a) || !upload(sp.b)) { destroy(); return false; }

        LoraPairEntry entry;
        entry.d_a_bf16 = reinterpret_cast<const uint16_t*>(base_gpu + sp.a.vram_off);
        entry.d_b_bf16 = reinterpret_cast<const uint16_t*>(base_gpu + sp.b.vram_off);
        entry.rank = sp.a.rows;
        entry.in_features = sp.a.cols;
        entry.out_features = sp.b.rows;
        pairs_[k] = entry;
    }

    const int eff_rank = (meta_rank > 0) ? meta_rank : rank_;
    scale_ = strength * (alpha / static_cast<float>(eff_rank));
    if (!init_blas(max_chunk_tokens, rank_, err)) { destroy(); return false; }
    return true;
}

bool LoraManager::init_single_test(int layer_idx, int mod_id, int rank, int in_features, int out_features,
                                   float scale, const uint16_t* h_a_bf16, const uint16_t* h_b_bf16,
                                   std::string* err) {
    destroy();
    const size_t a_bytes = align_up(static_cast<size_t>(rank) * in_features * sizeof(uint16_t));
    const size_t b_bytes = align_up(static_cast<size_t>(out_features) * rank * sizeof(uint16_t));
    total_vram_bytes_ = a_bytes + b_bytes;
    if (cudaMalloc(&d_weights_, total_vram_bytes_) != cudaSuccess) {
        if (err) *err = "cudaMalloc test LoRA failed";
        return false;
    }
    uint8_t* base = static_cast<uint8_t*>(d_weights_);
    cudaMemcpy(base, h_a_bf16, static_cast<size_t>(rank) * in_features * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(base + a_bytes, h_b_bf16, static_cast<size_t>(out_features) * rank * sizeof(uint16_t), cudaMemcpyHostToDevice);

    LoraPairEntry entry;
    entry.d_a_bf16 = reinterpret_cast<const uint16_t*>(base);
    entry.d_b_bf16 = reinterpret_cast<const uint16_t*>(base + a_bytes);
    entry.rank = rank;
    entry.in_features = in_features;
    entry.out_features = out_features;
    pairs_[make_key(layer_idx, mod_id)] = entry;
    rank_ = rank;
    scale_ = scale;
    return init_blas(4096, rank, err);
}

bool LoraManager::has_module(int layer_idx, int mod_id) const {
    return pairs_.find(make_key(layer_idx, mod_id)) != pairs_.end();
}

bool LoraManager::apply(int layer_idx, int mod_id, const uint16_t* d_x_bf16, int M, int N, int K,
                        float* d_out_f32, void* stream, std::string* err) const {
    const auto it = pairs_.find(make_key(layer_idx, mod_id));
    if (it == pairs_.end()) return true;
    const auto& p = it->second;
    if (p.in_features != K || p.out_features != N || M > tmp_rows_) {
        if (err) *err = "LoraManager::apply dimension mismatch";
        return false;
    }
    if (M <= 0) return true;

    cublasHandle_t h = static_cast<cublasHandle_t>(cublas_);
    if (stream) cublasSetStream(h, static_cast<cudaStream_t>(stream));

    const float one = 1.0f;
    const float zero = 0.0f;
    if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                     p.rank, M, K,
                     &one,
                     p.d_a_bf16, CUDA_R_16BF, K,
                     d_x_bf16, CUDA_R_16BF, K,
                     &zero,
                     d_tmp_bf16_, CUDA_R_16BF, p.rank,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        if (err) *err = "LoraManager: stage A gemm failed";
        return false;
    }

    if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, p.rank,
                     &scale_,
                     p.d_b_bf16, CUDA_R_16BF, p.rank,
                     d_tmp_bf16_, CUDA_R_16BF, p.rank,
                     &one,
                     d_out_f32, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        if (err) *err = "LoraManager: stage B gemm failed";
        return false;
    }
    return true;
}

}  // namespace basalt::diffusion
