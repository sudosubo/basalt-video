#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::models::magi2 {

/// Lightweight RAII wrapper around Basalt's dynamically loaded cuBLAS library (cublasGemmEx).
class BlasContext {
  public:
    BlasContext() = default;
    ~BlasContext();

    BlasContext(const BlasContext&) = delete;
    BlasContext& operator=(const BlasContext&) = delete;

    bool init(void* stream = nullptr, std::string* err = nullptr);
    void set_stream(void* stream);

    /// Row-major Y[M, N] = beta * Y[M, N] + alpha * X[M, K] @ W[N, K]^T (FP32).
    bool gemm_f32_tn(int M, int N, int K, float alpha, const float* d_x, const float* d_w,
                     float beta, float* d_y, std::string* err = nullptr) const;

    /// Row-major Y[M, N] = beta * Y[M, N] + alpha * X[M, K] @ W[N, K]^T (BF16 inputs -> FP32 accumulate/out).
    bool gemm_bf16_f32_tn(int M, int N, int K, float alpha, const uint16_t* d_x, const uint16_t* d_w,
                          float beta, float* d_y, std::string* err = nullptr) const;

    /// Row-major Y[M, N] = beta * Y[M, N] + alpha * X[M, K] @ W[N, K]^T (BF16 inputs -> BF16 out, FP32 accumulate).
    bool gemm_bf16_tn(int M, int N, int K, float alpha, const uint16_t* d_x, const uint16_t* d_w,
                      float beta, uint16_t* d_y, std::string* err = nullptr) const;

  private:
    void* handle_ = nullptr;
    void* workspace_ = nullptr;
    size_t workspace_bytes_ = 0;
};

/// Add FP32 bias [N] broadcast over M rows: d_y[m, n] += d_bias[n].
void add_bias_f32(float* d_y, const float* d_bias, int M, int N, void* stream);

}  // namespace basalt::models::magi2
