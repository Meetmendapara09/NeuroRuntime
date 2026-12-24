#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

// C ABI exported by NeuroRuntime (see build/neuroruntime.h from
// `blood build --emit cdylib --emit-header build/neuroruntime.h`).
extern "C" {
int32_t nr_axpy(uint64_t n, float alpha, const float* x_ptr, size_t x_len, float* y_ptr, size_t y_len);
int32_t nr_matvec(uint64_t m, uint64_t n, const float* a_ptr, size_t a_len, const float* x_ptr, size_t x_len, float* y_ptr, size_t y_len);
int32_t nr_sgemm(uint64_t m, uint64_t n, uint64_t k, const float* a_ptr, size_t a_len, const float* b_ptr, size_t b_len, float* c_ptr, size_t c_len);
uint32_t nr_version(void);
}

namespace nr {

constexpr uint32_t ABI_VERSION = 1;

inline uint32_t version() { return nr_version(); }

inline std::vector<float> axpy(const std::vector<float>& x, std::vector<float> y, float alpha) {
    if (x.size() != y.size()) throw std::invalid_argument("axpy requires equal-length vectors");
    int32_t status = nr_axpy(x.size(), alpha, x.data(), x.size(), y.data(), y.size());
    if (status != 0) throw std::runtime_error("nr_axpy failed with status " + std::to_string(status));
    return y;
}

// Row-major a (m x k) times b (k x n) -> c (m x n).
inline std::vector<float> sgemm(const std::vector<float>& a, const std::vector<float>& b,
                                uint64_t m, uint64_t n, uint64_t k) {
    if (a.size() != m * k || b.size() != k * n) throw std::invalid_argument("sgemm dimension mismatch");
    std::vector<float> c(m * n, 0.0f);
    int32_t status = nr_sgemm(m, n, k, a.data(), a.size(), b.data(), b.size(), c.data(), c.size());
    if (status != 0) throw std::runtime_error("nr_sgemm failed with status " + std::to_string(status));
    return c;
}

// Row-major a (m x n) times x (n) -> y (m).
inline std::vector<float> matvec(const std::vector<float>& a, const std::vector<float>& x,
                                 uint64_t m, uint64_t n) {
    if (a.size() != m * n || x.size() != n) throw std::invalid_argument("matvec dimension mismatch");
    std::vector<float> y(m, 0.0f);
    int32_t status = nr_matvec(m, n, a.data(), a.size(), x.data(), x.size(), y.data(), y.size());
    if (status != 0) throw std::runtime_error("nr_matvec failed with status " + std::to_string(status));
    return y;
}

}  // namespace nr
