#include "models/magi2/blas_ops.hpp"

#include "basalt/platform/cublas_library.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace basalt::models::magi2 {

namespace {
constexpr size_t kBlasWorkspaceBytes = 4ULL * 1024 * 1024;
}

BlasContext::~BlasContext() {
    if (workspace_) {
        cudaFree(workspace_);
        workspace_ = nullptr;
    }
    if (handle_) {
        cublasDestroy(static_cast<cublasHandle_t>(handle_));
        handle_ = nullptr;
    }
}

bool BlasContext::init(void* stream, std::string* err) {
    if (handle_) {
        if (stream) set_stream(stream);
        return true;
    }
    const auto& lib = basalt::platform::cublas_library();
    if (!lib.loaded) {
        if (err) *err = basalt::platform::cublas_missing_line(lib);
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        if (err) *err = "cublasCreate failed";
        return false;
    }
    if (cudaMalloc(&workspace_, kBlasWorkspaceBytes) != cudaSuccess) {
        cublasDestroy(h);
        if (err) *err = "cudaMalloc for cuBLAS workspace failed";
        return false;
    }
    workspace_bytes_ = kBlasWorkspaceBytes;
    if (cublasSetWorkspace(h, workspace_, workspace_bytes_) != CUBLAS_STATUS_SUCCESS) {
        cudaFree(workspace_);
        workspace_ = nullptr;
        cublasDestroy(h);
        if (err) *err = "cublasSetWorkspace failed";
        return false;
    }
    if (stream) {
        cublasSetStream(h, static_cast<cudaStream_t>(stream));
    }
    handle_ = h;
    return true;
}

void BlasContext::set_stream(void* stream) {
    if (handle_) {
        cublasSetStream(static_cast<cublasHandle_t>(handle_), static_cast<cudaStream_t>(stream));
    }
}

bool BlasContext::gemm_f32_tn(int M, int N, int K, float alpha, const float* d_x, const float* d_w,
                              float beta, float* d_y, std::string* err) const {
    if (M <= 0 || N <= 0 || K <= 0) return true;
    const cublasStatus_t st = cublasGemmEx(
        static_cast<cublasHandle_t>(handle_),
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_w, CUDA_R_32F, K,
        d_x, CUDA_R_32F, K,
        &beta,
        d_y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        if (err) *err = "cublasGemmEx (f32) failed with status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

bool BlasContext::gemm_bf16_f32_tn(int M, int N, int K, float alpha, const uint16_t* d_x, const uint16_t* d_w,
                                   float beta, float* d_y, std::string* err) const {
    if (M <= 0 || N <= 0 || K <= 0) return true;
    const cublasStatus_t st = cublasGemmEx(
        static_cast<cublasHandle_t>(handle_),
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_w, CUDA_R_16BF, K,
        d_x, CUDA_R_16BF, K,
        &beta,
        d_y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        if (err) *err = "cublasGemmEx (bf16->f32) failed with status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

bool BlasContext::gemm_bf16_tn(int M, int N, int K, float alpha, const uint16_t* d_x, const uint16_t* d_w,
                               float beta, uint16_t* d_y, std::string* err) const {
    if (M <= 0 || N <= 0 || K <= 0) return true;
    const cublasStatus_t st = cublasGemmEx(
        static_cast<cublasHandle_t>(handle_),
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_w, CUDA_R_16BF, K,
        d_x, CUDA_R_16BF, K,
        &beta,
        d_y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        if (err) *err = "cublasGemmEx (bf16->bf16) failed with status " + std::to_string(static_cast<int>(st));
        return false;
    }
    return true;
}

}  // namespace basalt::models::magi2
