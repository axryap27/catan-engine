#pragma once
// Test helpers shared by infer/tests and selfplay/tests for the tiles network: its tensors in
// torch's layout, the weights file export.py would write for them, and a plain double-precision
// forward pass written straight from tilenet.h's definition (the reference the optimized one is
// checked against). The board map here is worked out from the topology on its own, not taken
// from TileNet.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

#include "catan/encode.h"
#include "catan/rng.h"
#include "catan/tilenet.h"
#include "catan/topology.h"
#include "mlp_testing.h"

namespace catan::test {

struct TileSizes {
    int hidden = 32, layers = 1, dim = 8, heads = 2, blocks = 1, ff = 16;
    bool has_value = false;
};

struct TileTensors {
    TileSizes s;
    // torch's layouts: a Linear weight is (out x in), row-major.
    std::vector<float> embed_w, embed_b, embed_g, embed_s, position;
    struct Block {
        std::vector<float> attn_g, attn_s, qkv_w, qkv_b, out_w, out_b, mlp_g, mlp_s, in_w, in_b,
            ffout_w, ffout_b;
    };
    std::vector<Block> block;
    std::vector<float> final_g, final_s;
    std::vector<std::vector<float>> weight, bias, gain, shift;  // the trunk, per layer
    std::vector<float> head_w, head_b, board_w, board_b, value_w;
    float value_b = 0;

    int trunk_in(int layer) const { return layer == 0 ? 2 * s.dim + TILES_REST : s.hidden; }
};

// Random weights, deterministic in `seed`: LayerNorm gains around 1, the output layers scaled by
// head_scale (large values make sharp, far-from-uniform policies).
inline TileTensors random_tiles(uint64_t seed, const TileSizes& sizes, float head_scale = 1.0f) {
    TileTensors t;
    t.s = sizes;
    const int D = sizes.dim, F = sizes.ff, H = sizes.hidden;
    uint64_t stream = 100;
    const auto fill = [&](size_t n, float scale, float offset = 0) {
        std::vector<float> v(n);
        ++stream;
        for (size_t i = 0; i < n; ++i) v[i] = offset + uniform_weight(seed, stream, i, scale);
        return v;
    };
    const auto linear = [&](int out, int in, std::vector<float>& w, std::vector<float>& b) {
        const float scale = 1.0f / std::sqrt(static_cast<float>(in));
        w = fill(static_cast<size_t>(out) * in, 2 * scale);
        b = fill(out, scale);
    };
    linear(D, TILE_FEATURES, t.embed_w, t.embed_b);
    t.embed_g = fill(D, 0.3f, 1.0f);
    t.embed_s = fill(D, 0.3f);
    t.position = fill(static_cast<size_t>(TILE_TOKENS) * D, 0.5f);
    for (int b = 0; b < sizes.blocks; ++b) {
        TileTensors::Block k;
        k.attn_g = fill(D, 0.3f, 1.0f);
        k.attn_s = fill(D, 0.3f);
        linear(3 * D, D, k.qkv_w, k.qkv_b);
        for (float& w : k.qkv_w) w *= 2;  // sharper attention than uniform
        linear(D, D, k.out_w, k.out_b);
        k.mlp_g = fill(D, 0.3f, 1.0f);
        k.mlp_s = fill(D, 0.3f);
        linear(F, D, k.in_w, k.in_b);
        linear(D, F, k.ffout_w, k.ffout_b);
        t.block.push_back(k);
    }
    t.final_g = fill(D, 0.3f, 1.0f);
    t.final_s = fill(D, 0.3f);
    for (int l = 0; l < sizes.layers; ++l) {
        std::vector<float> w, b;
        linear(H, t.trunk_in(l), w, b);
        t.weight.push_back(w);
        t.bias.push_back(b);
        t.gain.push_back(fill(H, 0.3f, 1.0f));
        t.shift.push_back(fill(H, 0.3f));
    }
    t.head_w = fill(static_cast<size_t>(MASK_SIZE) * H, head_scale);
    t.head_b = fill(MASK_SIZE, head_scale);
    t.board_w = fill(static_cast<size_t>(BOARD_SCORES) * D, head_scale);
    t.board_b = fill(BOARD_SCORES, head_scale);
    if (sizes.has_value) {
        t.value_w = fill(H, 0.5f);
        t.value_b = -0.25f;
    }
    return t;
}

// The weights file export.py writes for these tensors (tilenet.h's format).
inline std::vector<uint8_t> tiles_file(const TileTensors& t,
                                       uint32_t version = TILES_FORMAT_VERSION) {
    std::vector<uint8_t> out(TILES_MAGIC, TILES_MAGIC + sizeof TILES_MAGIC);
    const auto u32 = [&](uint32_t v) {
        for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
    };
    const auto floats = [&](const std::vector<float>& v) {
        for (const float f : v) u32(std::bit_cast<uint32_t>(f));
    };
    for (const int v :
         {static_cast<int>(version), static_cast<int>(ENCODE_VERSION), OBS_SIZE, MASK_SIZE,
          t.s.hidden, t.s.layers, t.s.has_value ? 1 : 0, t.s.dim, t.s.heads, t.s.blocks, t.s.ff}) {
        u32(static_cast<uint32_t>(v));
    }
    floats(t.position);
    floats(t.embed_w);
    floats(t.embed_b);
    floats(t.embed_g);
    floats(t.embed_s);
    for (const TileTensors::Block& k : t.block) {
        for (const auto* v : {&k.attn_g, &k.attn_s, &k.qkv_w, &k.qkv_b, &k.out_w, &k.out_b,
                              &k.mlp_g, &k.mlp_s, &k.in_w, &k.in_b, &k.ffout_w, &k.ffout_b}) {
            floats(*v);
        }
    }
    floats(t.final_g);
    floats(t.final_s);
    for (int l = 0; l < t.s.layers; ++l) {
        floats(t.weight[l]);
        floats(t.bias[l]);
        floats(t.gain[l]);
        floats(t.shift[l]);
    }
    floats(t.head_w);
    floats(t.head_b);
    floats(t.board_w);
    floats(t.board_b);
    if (t.s.has_value) {
        floats(t.value_w);
        floats({t.value_b});
    }
    return out;
}

inline TileNet parse_tiles(const TileTensors& t) {
    const std::vector<uint8_t> file = tiles_file(t);
    return TileNet::parse(file.data(), file.size());
}

namespace tiles_ref {

using Vec = std::vector<double>;

// y = W x + b for W (out x in, row-major).
inline Vec linear(const std::vector<float>& w, const std::vector<float>& b, const Vec& x) {
    const size_t out = b.size(), in = x.size();
    Vec y(out);
    for (size_t j = 0; j < out; ++j) {
        double s = b[j];
        for (size_t k = 0; k < in; ++k) s += static_cast<double>(w[j * in + k]) * x[k];
        y[j] = s;
    }
    return y;
}

inline Vec layer_norm(const Vec& y, const std::vector<float>& g, const std::vector<float>& s) {
    double mean = 0, var = 0;
    for (const double v : y) mean += v;
    mean /= static_cast<double>(y.size());
    for (const double v : y) var += (v - mean) * (v - mean);
    var /= static_cast<double>(y.size());
    Vec out(y.size());
    for (size_t j = 0; j < y.size(); ++j)
        out[j] = (y[j] - mean) / std::sqrt(var + 1e-5) * g[j] + s[j];
    return out;
}

}  // namespace tiles_ref

// The board map from the topology, dense: [score][entry], score = tile * BOARD_SCORES + k.
inline std::vector<std::vector<double>> reference_board_map() {
    std::vector<std::vector<double>> m(TILE_TOKENS * BOARD_SCORES, std::vector<double>(MASK_SIZE));
    const Topology& topo = topology();
    std::vector<int> count(MASK_SIZE, 0);
    for (int h = 0; h < NUM_HEXES; ++h) {
        for (int c = 0; c < 6; ++c) {
            ++count[MASK_SETTLEMENT + topo.hex_vertices[h][c]];
            ++count[MASK_CITY + topo.hex_vertices[h][c]];
            ++count[MASK_EDGE + topo.hex_edges[h][c]];
        }
        ++count[MASK_TILE + h];
    }
    for (int h = 0; h < NUM_HEXES; ++h) {
        const int base = h * BOARD_SCORES;
        for (int c = 0; c < 6; ++c) {
            const int v = topo.hex_vertices[h][c], e = topo.hex_edges[h][c];
            m[base + c][MASK_SETTLEMENT + v] = 1.0 / count[MASK_SETTLEMENT + v];
            m[base + 6 + c][MASK_CITY + v] = 1.0 / count[MASK_CITY + v];
            m[base + 12 + c][MASK_EDGE + e] = 1.0 / count[MASK_EDGE + e];
        }
        m[base + 18][MASK_TILE + h] = 1.0;
    }
    return m;
}

// The forward pass straight from tilenet.h's definition, in double. Returns MASK_SIZE logits,
// then the value if the net has one.
inline std::vector<double> reference_tiles_forward(const TileTensors& t, const uint8_t* obs) {
    using namespace tiles_ref;
    const int D = t.s.dim, T = TILE_TOKENS, hd = t.s.dim / t.s.heads;
    std::vector<Vec> tok(T);
    for (int h = 0; h < T; ++h) {
        Vec x(TILE_FEATURES);
        for (int k = 0; k < TILE_FEATURES; ++k)
            x[k] = std::log1p(static_cast<double>(obs[h * TILE_FEATURES + k]));
        tok[h] = layer_norm(linear(t.embed_w, t.embed_b, x), t.embed_g, t.embed_s);
        for (int j = 0; j < D; ++j) tok[h][j] += t.position[h * D + j];
    }
    for (const TileTensors::Block& k : t.block) {
        std::vector<Vec> qkv(T);
        for (int h = 0; h < T; ++h)
            qkv[h] = linear(k.qkv_w, k.qkv_b, layer_norm(tok[h], k.attn_g, k.attn_s));
        std::vector<Vec> att(T, Vec(D));
        for (int head = 0; head < t.s.heads; ++head) {
            const int q0 = head * hd, k0 = D + head * hd, v0 = 2 * D + head * hd;
            for (int i = 0; i < T; ++i) {
                Vec s(T);
                double top = -1e300;
                for (int g = 0; g < T; ++g) {
                    double dot = 0;
                    for (int c = 0; c < hd; ++c) dot += qkv[i][q0 + c] * qkv[g][k0 + c];
                    s[g] = dot / std::sqrt(static_cast<double>(hd));
                    top = std::max(top, s[g]);
                }
                double total = 0;
                for (double& v : s) total += (v = std::exp(v - top));
                for (int c = 0; c < hd; ++c) {
                    double o = 0;
                    for (int g = 0; g < T; ++g) o += s[g] / total * qkv[g][v0 + c];
                    att[i][q0 + c] = o;
                }
            }
        }
        for (int h = 0; h < T; ++h) {
            const Vec o = linear(k.out_w, k.out_b, att[h]);
            for (int j = 0; j < D; ++j) tok[h][j] += o[j];
            Vec inner = linear(k.in_w, k.in_b, layer_norm(tok[h], k.mlp_g, k.mlp_s));
            for (double& v : inner) v = std::max(v, 0.0);
            const Vec out = linear(k.ffout_w, k.ffout_b, inner);
            for (int j = 0; j < D; ++j) tok[h][j] += out[j];
        }
    }
    for (Vec& v : tok) v = layer_norm(v, t.final_g, t.final_s);

    Vec f(2 * D + TILES_REST);
    for (int j = 0; j < D; ++j) {
        double sum = 0, top = tok[0][j];
        for (int h = 0; h < T; ++h) {
            sum += tok[h][j];
            top = std::max(top, tok[h][j]);
        }
        f[j] = sum / T;
        f[D + j] = top;
    }
    for (int r = 0; r < TILES_REST; ++r)
        f[2 * D + r] = std::log1p(static_cast<double>(obs[OBS_SELF + r]));
    for (int l = 0; l < t.s.layers; ++l) {
        f = layer_norm(linear(t.weight[l], t.bias[l], f), t.gain[l], t.shift[l]);
        for (double& v : f) v = std::max(v, 0.0);
    }
    Vec out = linear(t.head_w, t.head_b, f);
    const std::vector<std::vector<double>> map = reference_board_map();
    for (int h = 0; h < T; ++h) {
        const Vec scores = linear(t.board_w, t.board_b, tok[h]);
        for (int k = 0; k < BOARD_SCORES; ++k) {
            for (int j = 0; j < MASK_SIZE; ++j) out[j] += scores[k] * map[h * BOARD_SCORES + k][j];
        }
    }
    if (t.s.has_value) {
        double v = t.value_b;
        for (int j = 0; j < t.s.hidden; ++j) v += static_cast<double>(t.value_w[j]) * f[j];
        out.push_back(v);
    }
    return out;
}

}  // namespace catan::test
