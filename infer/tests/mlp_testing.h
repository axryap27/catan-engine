#pragma once
// Test helpers shared by infer/tests and selfplay/tests: an MLP's tensors in torch's layout,
// the weights file export.py would write for them, and a plain double-precision forward pass
// written straight from mlp.h's definition (the reference the optimized one is checked against).

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "catan/encode.h"
#include "catan/mlp.h"
#include "catan/rng.h"

namespace catan::test {

struct MlpTensors {
    int hidden = 0;
    int layers = 0;
    bool has_value = false;
    // Per layer: weight (hidden x in, row-major), bias, LayerNorm weight, LayerNorm bias.
    std::vector<std::vector<float>> weight, bias, gain, shift;
    std::vector<float> head_w, head_b;  // (MASK_SIZE x hidden), MASK_SIZE
    std::vector<float> value_w;         // hidden
    float value_b = 0;

    int in(int layer) const { return layer == 0 ? OBS_SIZE : hidden; }
};

// Uniform in [-scale, scale] from the counter RNG: random_u64(seed, stream, i).
inline float uniform_weight(uint64_t seed, uint64_t stream, uint64_t i, float scale) {
    const double u = static_cast<double>(random_u64(seed, stream, i) >> 11) * 0x1.0p-53;
    return static_cast<float>((2 * u - 1) * scale);
}

// Random weights, deterministic in `seed`. LayerNorm gains around 1, the head scaled by
// head_scale (large values make sharp, far-from-uniform policies).
inline MlpTensors random_tensors(uint64_t seed, int hidden, int layers, bool has_value,
                                 float head_scale = 1.0f) {
    MlpTensors t;
    t.hidden = hidden;
    t.layers = layers;
    t.has_value = has_value;
    uint64_t stream = 0;
    const auto fill = [&](size_t n, float scale, float offset = 0) {
        std::vector<float> v(n);
        ++stream;
        for (size_t i = 0; i < n; ++i) v[i] = offset + uniform_weight(seed, stream, i, scale);
        return v;
    };
    for (int l = 0; l < layers; ++l) {
        const float scale = 1.0f / std::sqrt(static_cast<float>(t.in(l)));
        t.weight.push_back(fill(static_cast<size_t>(hidden) * t.in(l), 3 * scale));
        t.bias.push_back(fill(hidden, scale));
        t.gain.push_back(fill(hidden, 0.3f, 1.0f));
        t.shift.push_back(fill(hidden, 0.3f));
    }
    t.head_w = fill(static_cast<size_t>(MASK_SIZE) * hidden, head_scale);
    t.head_b = fill(MASK_SIZE, head_scale);
    if (has_value) {
        t.value_w = fill(hidden, 0.5f);
        t.value_b = 0.25f;
    }
    return t;
}

// The weights file export.py writes for these tensors (mlp.h's format).
inline std::vector<uint8_t> weights_file(const MlpTensors& t,
                                         uint32_t version = MLP_FORMAT_VERSION) {
    std::vector<uint8_t> out(MLP_MAGIC, MLP_MAGIC + sizeof MLP_MAGIC);
    const auto u32 = [&](uint32_t v) {
        for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
    };
    const auto floats = [&](const std::vector<float>& v) {
        for (const float f : v) u32(std::bit_cast<uint32_t>(f));
    };
    u32(version);
    u32(ENCODE_VERSION);
    u32(OBS_SIZE);
    u32(MASK_SIZE);
    u32(static_cast<uint32_t>(t.hidden));
    u32(static_cast<uint32_t>(t.layers));
    u32(t.has_value ? 1 : 0);
    for (int l = 0; l < t.layers; ++l) {
        floats(t.weight[l]);
        floats(t.bias[l]);
        floats(t.gain[l]);
        floats(t.shift[l]);
    }
    floats(t.head_w);
    floats(t.head_b);
    if (t.has_value) {
        floats(t.value_w);
        floats({t.value_b});
    }
    return out;
}

inline Mlp parse_tensors(const MlpTensors& t) {
    const std::vector<uint8_t> file = weights_file(t);
    return Mlp::parse(file.data(), file.size());
}

// The forward pass straight from the definition, in double: dense, torch's (out, in) layout.
// Returns MASK_SIZE logits, then the value if the net has one.
inline std::vector<double> reference_forward(const MlpTensors& t, const uint8_t* obs) {
    std::vector<double> x(OBS_SIZE);
    for (int k = 0; k < OBS_SIZE; ++k) x[k] = std::log1p(static_cast<double>(obs[k]));
    for (int l = 0; l < t.layers; ++l) {
        const int in = t.in(l);
        std::vector<double> y(t.hidden);
        for (int j = 0; j < t.hidden; ++j) {
            double s = t.bias[l][j];
            for (int k = 0; k < in; ++k) s += static_cast<double>(t.weight[l][j * in + k]) * x[k];
            y[j] = s;
        }
        double mean = 0, var = 0;
        for (const double v : y) mean += v;
        mean /= t.hidden;
        for (const double v : y) var += (v - mean) * (v - mean);
        var /= t.hidden;
        x.assign(t.hidden, 0.0);
        for (int j = 0; j < t.hidden; ++j) {
            const double v = (y[j] - mean) / std::sqrt(var + 1e-5) * t.gain[l][j] + t.shift[l][j];
            x[j] = v > 0 ? v : 0;
        }
    }
    std::vector<double> out(MASK_SIZE);
    for (int j = 0; j < MASK_SIZE; ++j) {
        double s = t.head_b[j];
        for (int k = 0; k < t.hidden; ++k)
            s += static_cast<double>(t.head_w[j * t.hidden + k]) * x[k];
        out[j] = s;
    }
    if (t.has_value) {
        double v = t.value_b;
        for (int k = 0; k < t.hidden; ++k) v += static_cast<double>(t.value_w[k]) * x[k];
        out.push_back(v);
    }
    return out;
}

}  // namespace catan::test
