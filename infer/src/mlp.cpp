// The MLP policy network's forward pass and its weights file (see mlp.h).
//
// Every layer is y = W x + b followed by LayerNorm and ReLU, except the head. W is kept
// transposed, so the work is: for each input k, add x[k] times row k of W^T into the outputs.
// Outputs go in blocks of BLOCK floats held in registers while the inputs stream past; each
// output is a running sum in input order, the same order in every call, which is what makes the
// results independent of threads and of which other observations are being evaluated.

#include "catan/mlp.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

using namespace std;

namespace catan {

namespace {

// Outputs accumulated together: 16 NEON registers. (On an M3 Pro: with the prefetch below, the
// sparse first layer takes 3 us instead of 4.3 us at 32; the dense layers are about the same.)
constexpr int BLOCK = 64;
// The sparse first layer jumps between rows of a 2.4 MB matrix, which the hardware prefetcher
// cannot predict; asking for the row PREFETCH nonzero inputs ahead hides most of the wait.
constexpr int PREFETCH = 8;

int round_up(int n) {
    return (n + BLOCK - 1) / BLOCK * BLOCK;
}

// log1p of every byte value, as torch.log1p computes it on a float32 input (to the float
// nearest the true value).
struct Log1pTable {
    float v[256];
    Log1pTable() {
        for (int i = 0; i < 256; ++i) v[i] = static_cast<float>(log1p(static_cast<double>(i)));
    }
};
const Log1pTable LOG1P;

// acc[j] += x * w[j] for one block. Both first-layer kernels and the dense layers use this one
// statement, so they round identically.
inline void accumulate(float* acc, float x, const float* w) {
    for (int j = 0; j < BLOCK; ++j) acc[j] += x * w[j];
}

// y[j] = bias[j] + sum over k < in, in order, of x[k] * wt[k * width + j]; width % BLOCK == 0.
void affine(const float* x, int in, const float* wt, const float* bias, int width, float* y) {
    for (int j0 = 0; j0 < width; j0 += BLOCK) {
        float acc[BLOCK];
        memcpy(acc, bias + j0, sizeof acc);
        for (int k = 0; k < in; ++k)
            accumulate(acc, x[k], wt + static_cast<size_t>(k) * width + j0);
        memcpy(y + j0, acc, sizeof acc);
    }
}

// affine() over only the inputs idx[0..count) (ascending), whose values are x[0..count). With
// the zero inputs left out this is the same sum: x * w is 0 for them, and adding 0 changes no
// running total.
void affine_sparse(const uint16_t* idx, const float* x, int count, const float* wt,
                   const float* bias, int width, float* y) {
    for (int j0 = 0; j0 < width; j0 += BLOCK) {
        float acc[BLOCK];
        memcpy(acc, bias + j0, sizeof acc);
        for (int t = 0; t < count; ++t) {
            if (t + PREFETCH < count) {
                const auto* ahead = reinterpret_cast<const char*>(
                    wt + static_cast<size_t>(idx[t + PREFETCH]) * width + j0);
                for (size_t b = 0; b < BLOCK * sizeof(float); b += 64)
                    __builtin_prefetch(ahead + b);
            }
            accumulate(acc, x[t], wt + static_cast<size_t>(idx[t]) * width + j0);
        }
        memcpy(y + j0, acc, sizeof acc);
    }
}

// x[j] = ReLU(LayerNorm(y)[j]) for j < n, zero up to `width`. The mean and variance (biased, as
// torch's) are taken in double, which is at least as close to the exact value as torch's float.
void layer_norm_relu(const float* y, int n, const float* gain, const float* shift, int width,
                     float* x) {
    double mean = 0;
    for (int j = 0; j < n; ++j) mean += y[j];
    mean /= n;
    double var = 0;
    for (int j = 0; j < n; ++j) {
        const double d = y[j] - mean;
        var += d * d;
    }
    var /= n;
    const double inv_std = 1.0 / sqrt(var + static_cast<double>(LAYER_NORM_EPS));
    for (int j = 0; j < n; ++j) {
        const float v = static_cast<float>((y[j] - mean) * inv_std) * gain[j] + shift[j];
        x[j] = v > 0 ? v : 0;
    }
    for (int j = n; j < width; ++j) x[j] = 0;
}

// ---- reading the file ------------------------------------------------------------------------

[[noreturn]] void bad(const string& why) {
    throw invalid_argument("MLP weights: " + why);
}

class Reader {
public:
    Reader(const uint8_t* p, size_t size) : p_(p), end_(p + size) {}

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
        const float v = bit_cast<float>(u32());
        if (!isfinite(v)) bad(string("a weight of ") + what + " is not finite");
        return v;
    }

    const uint8_t* p_;
    const uint8_t* end_;
};

}  // namespace

Mlp Mlp::parse(const void* data, size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    if (size < MLP_HEADER_BYTES) {
        bad(to_string(size) + " bytes is too short for the " + to_string(MLP_HEADER_BYTES) +
            "-byte header");
    }
    if (memcmp(bytes, MLP_MAGIC, sizeof MLP_MAGIC) != 0) {
        bad("not a weights file (it does not start with \"CATANMLP\")");
    }
    Reader in(bytes + sizeof MLP_MAGIC, size - sizeof MLP_MAGIC);
    const uint32_t version = in.u32();
    const uint32_t encode_version = in.u32();
    const uint32_t obs_size = in.u32();
    const uint32_t mask_size = in.u32();
    const uint32_t hidden = in.u32();
    const uint32_t layers = in.u32();
    const uint32_t has_value = in.u32();
    if (version != MLP_FORMAT_VERSION) {
        bad("format version " + to_string(version) + ", but this build reads version " +
            to_string(MLP_FORMAT_VERSION));
    }
    if (encode_version != ENCODE_VERSION) {
        bad("the net was trained on observations of encode version " + to_string(encode_version) +
            ", but this build encodes version " + to_string(ENCODE_VERSION));
    }
    if (obs_size != OBS_SIZE || mask_size != MASK_SIZE) {
        bad("made for OBS_SIZE " + to_string(obs_size) + " and MASK_SIZE " + to_string(mask_size) +
            ", but this build has " + to_string(OBS_SIZE) + " and " + to_string(MASK_SIZE));
    }
    if (hidden < 1 || hidden > MLP_MAX_HIDDEN) {
        bad("hidden must be 1.." + to_string(MLP_MAX_HIDDEN) + ", got " + to_string(hidden));
    }
    if (layers < 1 || layers > MLP_MAX_LAYERS) {
        bad("layers must be 1.." + to_string(MLP_MAX_LAYERS) + ", got " + to_string(layers));
    }
    if (has_value > 1) bad("has_value must be 0 or 1, got " + to_string(has_value));

    const uint64_t h = hidden;
    const uint64_t floats = h * OBS_SIZE + (layers - 1) * h * h + layers * 3 * h + MASK_SIZE * h +
                            MASK_SIZE + (has_value ? h + 1 : 0);
    if (in.left() != floats * 4) {
        bad("hidden " + to_string(hidden) + ", layers " + to_string(layers) +
            (has_value ? ", with" : ", without") + " a value head need " +
            to_string(MLP_HEADER_BYTES + floats * 4) + " bytes, got " + to_string(size));
    }

    Mlp net;
    net.hidden_ = static_cast<int>(hidden);
    net.width_ = round_up(net.hidden_);
    net.head_width_ = round_up(MASK_SIZE);
    net.has_value_ = has_value == 1;
    for (uint32_t l = 0; l < layers; ++l) {
        Layer layer;
        layer.in = l == 0 ? OBS_SIZE : net.hidden_;
        layer.wt.assign(static_cast<size_t>(layer.in) * net.width_, 0.0f);
        layer.bias.assign(net.width_, 0.0f);
        layer.gain.resize(net.hidden_);
        layer.shift.resize(net.hidden_);
        in.matrix_t(net.hidden_, layer.in, layer.wt.data(), net.width_, "a layer's weight");
        in.vector(net.hidden_, layer.bias.data(), "a layer's bias");
        in.vector(net.hidden_, layer.gain.data(), "a LayerNorm weight");
        in.vector(net.hidden_, layer.shift.data(), "a LayerNorm bias");
        net.layers_.push_back(std::move(layer));
    }
    net.head_wt_.assign(static_cast<size_t>(net.hidden_) * net.head_width_, 0.0f);
    net.head_bias_.assign(net.head_width_, 0.0f);
    in.matrix_t(MASK_SIZE, net.hidden_, net.head_wt_.data(), net.head_width_, "the head's weight");
    in.vector(MASK_SIZE, net.head_bias_.data(), "the head's bias");
    if (net.has_value_) {
        net.value_w_.resize(net.hidden_);
        in.vector(net.hidden_, net.value_w_.data(), "the value head's weight");
        in.vector(1, &net.value_bias_, "the value head's bias");
    }
    return net;
}

// ---- the forward pass ------------------------------------------------------------------------

void Mlp::forward(const uint8_t* obs, float* logits, float* value, Scratch& scratch) const {
    run(obs, true, logits, value, scratch);
}

void Mlp::forward_dense(const uint8_t* obs, float* logits, float* value, Scratch& scratch) const {
    run(obs, false, logits, value, scratch);
}

void Mlp::run(const uint8_t* obs, bool sparse, float* logits, float* value,
              Scratch& scratch) const {
    if (value && !has_value_) throw logic_error("Mlp::forward: this net has no value head");
    const size_t width = static_cast<size_t>(max(width_, head_width_));
    if (scratch.a_.size() < width) {
        scratch.a_.resize(width);
        scratch.b_.resize(width);
    }
    if (scratch.input_.size() < OBS_SIZE) {
        scratch.input_.resize(OBS_SIZE);
        scratch.nonzero_.resize(OBS_SIZE);
    }
    float* x = scratch.a_.data();  // a layer's input (after LayerNorm and ReLU)
    float* y = scratch.b_.data();  // its output before them
    float* input = scratch.input_.data();

    // First layer: log1p of the observation, then W x + b.
    const Layer& first = layers_[0];
    if (sparse) {
        uint16_t* idx = scratch.nonzero_.data();
        int count = 0;
        for (int k = 0; k < OBS_SIZE; ++k) {
            if (obs[k] != 0) {
                idx[count] = static_cast<uint16_t>(k);
                input[count++] = LOG1P.v[obs[k]];
            }
        }
        affine_sparse(idx, input, count, first.wt.data(), first.bias.data(), width_, y);
    } else {
        for (int k = 0; k < OBS_SIZE; ++k) input[k] = LOG1P.v[obs[k]];
        affine(input, OBS_SIZE, first.wt.data(), first.bias.data(), width_, y);
    }
    layer_norm_relu(y, hidden_, first.gain.data(), first.shift.data(), width_, x);

    for (size_t l = 1; l < layers_.size(); ++l) {
        const Layer& layer = layers_[l];
        affine(x, hidden_, layer.wt.data(), layer.bias.data(), width_, y);
        layer_norm_relu(y, hidden_, layer.gain.data(), layer.shift.data(), width_, x);
    }

    affine(x, hidden_, head_wt_.data(), head_bias_.data(), head_width_, y);
    memcpy(logits, y, MASK_SIZE * sizeof(float));
    if (value) {
        double v = value_bias_;
        for (int k = 0; k < hidden_; ++k) v += static_cast<double>(x[k]) * value_w_[k];
        *value = static_cast<float>(v);
    }
}

}  // namespace catan
