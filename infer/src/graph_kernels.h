#pragma once
// Internal to infer/: the GraphNet's numeric kernels (matrix products, GELU, norms, softmax),
// on 4-lane GCC/Clang vector extensions (NEON on arm64, SSE on x86-64), plus the optional
// Accelerate (cblas_sgemm) matrix product.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace catan::graph_detail {

typedef float f32x4 __attribute__((vector_size(16)));
typedef int32_t i32x4 __attribute__((vector_size(16)));

inline f32x4 load4(const float* p) {
    f32x4 v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
inline void store4(float* p, f32x4 v) {
    std::memcpy(p, &v, sizeof v);
}
inline f32x4 splat(float x) {
    return f32x4{x, x, x, x};
}
inline f32x4 vmin(f32x4 a, f32x4 b) {
    const i32x4 lt = a < b;
    return std::bit_cast<f32x4>((std::bit_cast<i32x4>(a) & lt) | (std::bit_cast<i32x4>(b) & ~lt));
}
inline f32x4 vmax(f32x4 a, f32x4 b) {
    const i32x4 gt = a > b;
    return std::bit_cast<f32x4>((std::bit_cast<i32x4>(a) & gt) | (std::bit_cast<i32x4>(b) & ~gt));
}

// ---- matrix product ----------------------------------------------------------------------------

// R rows x 4V columns of y = (accumulate ? y : 0) + bias + x w, each output a running sum over
// k in order (x: R x depth, stride ldx; w: depth x cols, stride ldw; bias may be null).
template <int R, int V>
inline void gemm_block(const float* x, size_t ldx, int depth, const float* w, size_t ldw,
                       const float* bias, bool accumulate, float* y, size_t ldy) {
    f32x4 acc[R][V];
    for (int v = 0; v < V; ++v) {
        const f32x4 b = bias ? load4(bias + 4 * v) : f32x4{};
        for (int r = 0; r < R; ++r) acc[r][v] = accumulate ? load4(y + r * ldy + 4 * v) + b : b;
    }
    for (int k = 0; k < depth; ++k) {
        const float* wk = w + static_cast<size_t>(k) * ldw;
        f32x4 wv[V];
        for (int v = 0; v < V; ++v) wv[v] = load4(wk + 4 * v);
        for (int r = 0; r < R; ++r) {
            const f32x4 xr = splat(x[r * ldx + k]);
            for (int v = 0; v < V; ++v) acc[r][v] += xr * wv[v];
        }
    }
    for (int r = 0; r < R; ++r) {
        for (int v = 0; v < V; ++v) store4(y + r * ldy + 4 * v, acc[r][v]);
    }
}

template <int R>
inline void gemm_tail(const float* x, size_t ldx, int depth, const float* w, size_t ldw,
                      const float* bias, bool accumulate, int n, float* y, size_t ldy) {
    for (int j = 0; j < n; ++j) {
        float acc[R];
        for (int r = 0; r < R; ++r) {
            const float b = bias ? bias[j] : 0.0f;
            acc[r] = accumulate ? y[r * ldy + j] + b : b;
        }
        for (int k = 0; k < depth; ++k) {
            const float wk = w[static_cast<size_t>(k) * ldw + j];
            for (int r = 0; r < R; ++r) acc[r] += x[r * ldx + k] * wk;
        }
        for (int r = 0; r < R; ++r) y[r * ldy + j] = acc[r];
    }
}

template <int R>
inline void gemm_rows(const float* x, size_t ldx, int depth, const float* w, size_t ldw,
                      const float* bias, bool accumulate, int cols, float* y, size_t ldy) {
    const auto b = [&](int j) { return bias ? bias + j : nullptr; };
    int j = 0;
    for (; j + 16 <= cols; j += 16)
        gemm_block<R, 4>(x, ldx, depth, w + j, ldw, b(j), accumulate, y + j, ldy);
    for (; j + 4 <= cols; j += 4)
        gemm_block<R, 1>(x, ldx, depth, w + j, ldw, b(j), accumulate, y + j, ldy);
    if (j < cols) gemm_tail<R>(x, ldx, depth, w + j, ldw, b(j), accumulate, cols - j, y + j, ldy);
}

// y (rows x cols) = (accumulate ? y : 0) + bias + x (rows x depth) w (depth x cols).
inline void gemm_portable(int rows, int cols, int depth, const float* x, size_t ldx,
                          const float* w, size_t ldw, const float* bias, bool accumulate, float* y,
                          size_t ldy) {
    constexpr int R = 4;
    int r = 0;
    for (; r + R <= rows; r += R)
        gemm_rows<R>(x + r * ldx, ldx, depth, w, ldw, bias, accumulate, cols, y + r * ldy, ldy);
    const int left = rows - r;
    const float* xr = x + r * ldx;
    float* yr = y + r * ldy;
    if (left == 3) gemm_rows<3>(xr, ldx, depth, w, ldw, bias, accumulate, cols, yr, ldy);
    if (left == 2) gemm_rows<2>(xr, ldx, depth, w, ldw, bias, accumulate, cols, yr, ldy);
    if (left == 1) gemm_rows<1>(xr, ldx, depth, w, ldw, bias, accumulate, cols, yr, ldy);
}

// The same on Accelerate's cblas_sgemm (graph_blas.cpp); only where CATAN_HAVE_ACCELERATE.
void gemm_blas(int rows, int cols, int depth, const float* x, size_t ldx, const float* w,
               size_t ldw, const float* bias, bool accumulate, float* y, size_t ldy);
bool blas_available();
void blas_single_threaded();

// ---- elementwise -----------------------------------------------------------------------------

// erf to 3.5e-7 absolute (a few float ulps near 1): Eigen's rational approximation x p(x^2) / q(x^2) on [-4, 4]
// (erf(4) rounds to 1 in float).
constexpr float ERF_A[7] = {-2.72614225801306e-10f, 2.77068142495902e-08f,
                            -2.10102402082508e-06f, -5.69250639462346e-05f,
                            -7.34990630326855e-04f, -2.95459980854025e-03f,
                            -1.60960333262415e-02f};
constexpr float ERF_B[5] = {-1.45660718464996e-05f, -2.13374055278905e-04f,
                            -1.68282697438203e-03f, -7.37332916720468e-03f,
                            -1.42647390514189e-02f};

inline f32x4 erf4(f32x4 x) {
    x = vmax(vmin(x, splat(4.0f)), splat(-4.0f));
    const f32x4 x2 = x * x;
    f32x4 p = splat(ERF_A[0]);
    for (int i = 1; i < 7; ++i) p = p * x2 + splat(ERF_A[i]);
    f32x4 q = splat(ERF_B[0]);
    for (int i = 1; i < 5; ++i) q = q * x2 + splat(ERF_B[i]);
    return x * p / q;
}
inline float erf1(float x) {
    x = std::max(std::min(x, 4.0f), -4.0f);
    const float x2 = x * x;
    float p = ERF_A[0];
    for (int i = 1; i < 7; ++i) p = p * x2 + ERF_A[i];
    float q = ERF_B[0];
    for (int i = 1; i < 5; ++i) q = q * x2 + ERF_B[i];
    return x * p / q;
}

constexpr float INV_SQRT2 = 0.70710678118654752f;

// torch's exact GELU, 0.5 x (1 + erf(x / sqrt 2)), in place on x[0..n).
inline void gelu(float* x, int n) {
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        const f32x4 v = load4(x + j);
        store4(x + j, splat(0.5f) * v * (splat(1.0f) + erf4(v * splat(INV_SQRT2))));
    }
    for (; j < n; ++j) x[j] = 0.5f * x[j] * (1.0f + erf1(x[j] * INV_SQRT2));
}

// gelu() on `rows` rows of n floats, stride ld.
inline void gelu_rows(float* x, int rows, int n, size_t ld) {
    for (int r = 0; r < rows; ++r) gelu(x + r * ld, n);
}

// u[j] += GELU(a[j] + b[j]), j < n (a message added to a corner's sum).
inline void add_gelu_of_sum(float* u, const float* a, const float* b, int n) {
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        const f32x4 v = load4(a + j) + load4(b + j);
        store4(u + j, load4(u + j) + splat(0.5f) * v * (splat(1.0f) + erf4(v * splat(INV_SQRT2))));
    }
    for (; j < n; ++j) {
        const float v = a[j] + b[j];
        u[j] += 0.5f * v * (1.0f + erf1(v * INV_SQRT2));
    }
}

// e^x for x <= 0, four at a time, to about 1 ulp (Cephes's expf; below -87, e^-87).
inline f32x4 exp4(f32x4 x) {
    x = vmax(x, splat(-87.0f));
    const f32x4 t = x * splat(1.44269504088896341f) + splat(0.5f);
    i32x4 n = __builtin_convertvector(t, i32x4);
    const i32x4 up = __builtin_convertvector(n, f32x4) > t;
    n += up;  // -1 where truncation rounded up: n = floor(t)
    const f32x4 fn = __builtin_convertvector(n, f32x4);
    const f32x4 r = x - fn * splat(0.693359375f) - fn * splat(-2.12194440e-4f);
    f32x4 p = splat(1.9875691500e-4f);
    p = p * r + splat(1.3981999507e-3f);
    p = p * r + splat(8.3334519073e-3f);
    p = p * r + splat(4.1665795894e-2f);
    p = p * r + splat(1.6666665459e-1f);
    p = p * r + splat(5.0000001201e-1f);
    p = p * (r * r) + r + splat(1.0f);
    return p * std::bit_cast<f32x4>((n + 127) << 23);
}

// x[i] += y[i], i < n.
inline void add_to(float* x, const float* y, int n) {
    int j = 0;
    for (; j + 4 <= n; j += 4) store4(x + j, load4(x + j) + load4(y + j));
    for (; j < n; ++j) x[j] += y[j];
}

// ---- norms -------------------------------------------------------------------------------------

// Sum of x[0..n): four float lanes, added up in double.
inline double sum4(const float* x, int n) {
    f32x4 acc{}, a1{}, a2{}, a3{};
    int j = 0;
    for (; j + 16 <= n; j += 16) {
        acc += load4(x + j);
        a1 += load4(x + j + 4);
        a2 += load4(x + j + 8);
        a3 += load4(x + j + 12);
    }
    acc = (acc + a1) + (a2 + a3);
    for (; j + 4 <= n; j += 4) acc += load4(x + j);
    double s = (static_cast<double>(acc[0]) + acc[1]) + (static_cast<double>(acc[2]) + acc[3]);
    for (; j < n; ++j) s += x[j];
    return s;
}

// Sum of (x[j] - c)^2, likewise.
inline double sum_sq4(const float* x, int n, float c) {
    f32x4 acc{}, a1{}, a2{}, a3{};
    const f32x4 cv = splat(c);
    int j = 0;
    for (; j + 16 <= n; j += 16) {
        const f32x4 d0 = load4(x + j) - cv, d1 = load4(x + j + 4) - cv;
        const f32x4 d2 = load4(x + j + 8) - cv, d3 = load4(x + j + 12) - cv;
        acc += d0 * d0;
        a1 += d1 * d1;
        a2 += d2 * d2;
        a3 += d3 * d3;
    }
    acc = (acc + a1) + (a2 + a3);
    for (; j + 4 <= n; j += 4) {
        const f32x4 d = load4(x + j) - cv;
        acc += d * d;
    }
    double s = (static_cast<double>(acc[0]) + acc[1]) + (static_cast<double>(acc[2]) + acc[3]);
    for (; j < n; ++j) s += static_cast<double>(x[j] - c) * (x[j] - c);
    return s;
}

// out = Norm(x) over n floats: LayerNorm (shift non-null: (x - mean) / sqrt(var + eps) * gain +
// shift, biased variance, two passes) or RMSNorm (shift null: x / sqrt(mean(x^2) + eps) * gain),
// as torch computes them in float32. out may be x.
inline void norm_row(const float* x, int n, const float* gain, const float* shift, double eps,
                     float* out) {
    const float mean = shift ? static_cast<float>(sum4(x, n) / n) : 0.0f;
    const float inv = static_cast<float>(1.0 / std::sqrt(sum_sq4(x, n, mean) / n + eps));
    const f32x4 mv = splat(mean), iv = splat(inv);
    int j = 0;
    if (shift) {
        for (; j + 4 <= n; j += 4)
            store4(out + j, (load4(x + j) - mv) * iv * load4(gain + j) + load4(shift + j));
        for (; j < n; ++j) out[j] = (x[j] - mean) * inv * gain[j] + shift[j];
    } else {
        for (; j + 4 <= n; j += 4) store4(out + j, load4(x + j) * iv * load4(gain + j));
        for (; j < n; ++j) out[j] = x[j] * inv * gain[j];
    }
}

}  // namespace catan::graph_detail
