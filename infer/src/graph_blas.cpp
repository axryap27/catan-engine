// The GraphNet's matrix product on Apple's Accelerate (cblas_sgemm, which runs on the AMX
// units), where the build has it (CATAN_HAVE_ACCELERATE); elsewhere a stub that refuses.

#include <cstddef>
#include <stdexcept>

#include "graph_kernels.h"

#ifdef CATAN_HAVE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

namespace catan::graph_detail {

#ifdef CATAN_HAVE_ACCELERATE

bool blas_available() {
    return true;
}

void blas_single_threaded() {
    if (__builtin_available(macOS 15.0, *)) BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
}

void gemm_blas(int rows, int cols, int depth, const float* x, size_t ldx, const float* w,
               size_t ldw, const float* bias, bool accumulate, float* y, size_t ldy) {
    if (rows == 0 || cols == 0) return;
    float beta = accumulate ? 1.0f : 0.0f;
    if (bias) {
        for (int r = 0; r < rows; ++r) {
            float* yr = y + r * ldy;
            if (accumulate) {
                add_to(yr, bias, cols);
            } else {
                for (int j = 0; j < cols; ++j) yr[j] = bias[j];
            }
        }
        beta = 1.0f;
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, cols, depth, 1.0f, x,
                static_cast<int>(ldx), w, static_cast<int>(ldw), beta, y, static_cast<int>(ldy));
}

#else

bool blas_available() {
    return false;
}

void blas_single_threaded() {}

void gemm_blas(int, int, int, const float*, size_t, const float*, size_t, const float*, bool,
               float*, size_t) {
    throw std::logic_error("GraphNet: this build has no BLAS backend (Accelerate)");
}

#endif

}  // namespace catan::graph_detail
