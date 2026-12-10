#pragma once
// Internal to infer/: what the networks' weights-file readers and forward passes share.

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace catan::infer_detail {

// log1p of every byte value, as torch.log1p computes it on a float32 input (to the float
// nearest the true value).
struct Log1pTable {
    float v[256];
    Log1pTable() {
        for (int i = 0; i < 256; ++i) v[i] = static_cast<float>(std::log1p(static_cast<double>(i)));
    }
};
inline const Log1pTable LOG1P;

// Little-endian fields of a weights file, front to back. `kind` names the file in error
// messages ("MLP weights: ...").
class Reader {
public:
    Reader(const uint8_t* p, size_t size, const char* kind) : p_(p), end_(p + size), kind_(kind) {}

    [[noreturn]] void bad(const std::string& why) const {
        throw std::invalid_argument(std::string(kind_) + " weights: " + why);
    }

    uint32_t u32() {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p_[i]) << (8 * i);
        p_ += 4;
        return v;
    }

    // `rows` x `cols` floats in torch's row-major layout, written transposed into `out`
    // (out[c * out_cols + r]); std::invalid_argument naming `what` for a value that is not
    // finite.
    void matrix_t(int rows, int cols, float* out, int out_cols, const char* what) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) out[static_cast<size_t>(c) * out_cols + r] = f32(what);
        }
    }

    void vector(int n, float* out, const char* what) {
        for (int i = 0; i < n; ++i) out[i] = f32(what);
    }

    size_t left() const { return static_cast<size_t>(end_ - p_); }

private:
    float f32(const char* what) {
        const float v = std::bit_cast<float>(u32());
        if (!std::isfinite(v)) bad(std::string("a weight of ") + what + " is not finite");
        return v;
    }

    const uint8_t* p_;
    const uint8_t* end_;
    const char* kind_;
};

}  // namespace catan::infer_detail
