#pragma once
// GraphNet weights files with random weights, and a plain reference forward pass in double
// written straight from train/catan_rl/graphnet.py, for test_graphnet.cpp and the benchmark.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "catan/graphnet.h"
#include "catan/topology.h"
#include "catan/types.h"

namespace catan::graph_testing {

struct Spec {
    int fc = 7, fe = 3, ft = 5, fg = 11;
    int width = 16, hidden = 12, global_width = 20, depth = 3, global_every = 2, head = 24;
    bool rms = false;
    float eps = 1e-5f;
    int attention_layers = 0, attention_heads = 4;
    bool log1p = false;
    uint32_t feature_version = 0;
    // GraphConfig's DEFAULT_MASK_SECTIONS.
    std::vector<std::pair<std::string, int>> sections = {
        {"type", 13}, {"settlement", 54}, {"city", 54}, {"edge", 72},
        {"tile", 19}, {"devcard", 5},     {"player", 3}, {"resource", 5}};

    // The sizes of graphnet.PROPOSED_SIZES with GraphConfig's defaults.
    static Spec proposed() {
        Spec s;
        s.fc = 38, s.fe = 8, s.ft = 26, s.fg = 140;
        s.width = 64, s.hidden = 64, s.global_width = 128, s.depth = 6, s.global_every = 2;
        s.head = 144;
        return s;
    }
    int global_outputs() const {
        int n = 0;
        for (const auto& [name, size] : sections) {
            if (name != "settlement" && name != "city" && name != "edge" && name != "tile") n += size;
        }
        return n;
    }
    int mask_size() const {
        int n = 0;
        for (const auto& s : sections) n += s.second;
        return n;
    }
    int input_size() const { return 54 * fc + 72 * fe + 19 * ft + fg; }
};

using Tensors = std::map<std::string, std::vector<float>>;

struct Entry {
    std::string name;
    int rows, cols;  // a vector is (1, n)
    enum Kind { weight, bias, gain, shift, small } kind;
};

// The file's tensors in file order (graphnet.h's list), with torch's names.
inline std::vector<Entry> entries(const Spec& s) {
    const int d = s.width, h = s.hidden, dg = s.global_width, hd = s.head;
    std::vector<Entry> out;
    const auto lin = [&](const std::string& n, int o, int i, bool bias) {
        out.push_back({n + ".weight", o, i, Entry::weight});
        if (bias) out.push_back({n + ".bias", 1, o, Entry::bias});
    };
    const auto norm = [&](const std::string& n, int dim) {
        out.push_back({n + ".weight", 1, dim, Entry::gain});
        if (!s.rms) out.push_back({n + ".bias", 1, dim, Entry::shift});
    };
    lin("emb_c", d, s.fc, true);
    lin("emb_t", d, s.ft, true);
    lin("emb_e", h, s.fe, true);
    lin("emb_g.0", dg, s.fg, true);
    norm("emb_g.2", dg);
    lin("emb_g.3", dg, dg, true);
    for (int i = 0; i < s.depth; ++i) {
        const std::string b = "blocks." + std::to_string(i) + ".";
        norm(b + "norm_c", d);
        norm(b + "norm_t", d);
        norm(b + "norm_g", dg);
        lin(b + "self_c", h, d, true);
        lin(b + "msg_c", h, d, false);
        lin(b + "tile_c", h, d, false);
        lin(b + "self_t", h, d, true);
        lin(b + "corner_t", h, d, false);
        lin(b + "glob", h, dg, false);
        lin(b + "out_c", d, h, true);
        lin(b + "out_t", d, h, true);
        if ((i + 1) % s.global_every == 0) {
            norm(b + "norm_pool", 4 * d);
            lin(b + "up_g", dg, 4 * d, true);
        }
    }
    for (int i = 0; i < s.attention_layers; ++i) {
        const std::string a = "attention." + std::to_string(i) + ".";
        norm(a + "norm1", d);
        norm(a + "norm2", d);
        lin(a + "qkv", 3 * d, d, true);
        lin(a + "out", d, d, true);
        lin(a + "ff_in", 2 * d, d, true);
        lin(a + "ff_out", d, 2 * d, true);
    }
    if (s.attention_layers) out.push_back({"token_type", 2, d, Entry::small});
    norm("norm_c", d);
    norm("norm_t", d);
    norm("norm_g", dg);
    lin("ctx", d, dg, false);
    lin("h_corner", d, d, true);
    lin("o_corner", 2, d, true);
    lin("h_edge", d, d, true);
    lin("h_edgef", d, h, false);
    lin("o_edge", 1, d, true);
    lin("h_tile", d, d, true);
    lin("o_tile", 1, d, true);
    norm("norm_pool", 4 * d);
    lin("trunk.0", hd, dg + 4 * d, true);
    norm("trunk.1", hd);
    lin("trunk.3", hd, hd, true);
    lin("o_glob", s.global_outputs(), hd, true);
    lin("o_value", 1, hd, true);
    return out;
}

struct File {
    std::vector<uint8_t> bytes;
    Tensors tensors;
};

inline void put_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
inline void put_f32(std::vector<uint8_t>& b, float f) {
    uint32_t v;
    std::memcpy(&v, &f, 4);
    put_u32(b, v);
}

// A weights file of random weights: Linear weights N(0, 1/in) (outputs of order 1, so every
// layer matters), biases and norm shifts N(0, 0.1^2), norm gains 1 + N(0, 0.1^2).
inline File random_file(const Spec& s, uint64_t seed) {
    File f;
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    auto& b = f.bytes;
    for (char c : GRAPHNET_MAGIC) b.push_back(static_cast<uint8_t>(c));
    put_u32(b, GRAPHNET_FORMAT_VERSION);
    put_u32(b, s.feature_version);
    for (int v : {s.fc, s.fe, s.ft, s.fg, s.width, s.hidden, s.global_width, s.depth,
                  s.global_every, s.head})
        put_u32(b, static_cast<uint32_t>(v));
    put_u32(b, s.rms ? 1 : 0);
    put_f32(b, s.eps);
    put_u32(b, static_cast<uint32_t>(s.attention_layers));
    put_u32(b, static_cast<uint32_t>(s.attention_heads));
    put_u32(b, s.log1p ? 1 : 0);
    put_u32(b, static_cast<uint32_t>(s.sections.size()));
    for (const auto& [name, size] : s.sections) {
        char buf[GRAPH_SECTION_NAME] = {};
        std::memcpy(buf, name.data(), std::min<size_t>(name.size(), GRAPH_SECTION_NAME));
        for (char c : buf) b.push_back(static_cast<uint8_t>(c));
        put_u32(b, static_cast<uint32_t>(size));
    }
    for (const Entry& e : entries(s)) {
        std::vector<float> t(static_cast<size_t>(e.rows) * e.cols);
        for (float& x : t) {
            const float r = normal(rng);
            switch (e.kind) {
                case Entry::weight: x = r / std::sqrt(static_cast<float>(e.cols)); break;
                case Entry::bias:
                case Entry::shift: x = 0.1f * r; break;
                case Entry::gain: x = 1.0f + 0.1f * r; break;
                case Entry::small: x = 0.3f * r; break;
            }
            put_f32(b, x);
        }
        f.tensors[e.name] = std::move(t);
    }
    return f;
}

// ---- reference forward pass (double, one position) --------------------------------------------

using Mat = std::vector<std::vector<double>>;  // rows of features

class Reference {
public:
    Reference(const Spec& s, const Tensors& t) : s_(s), t_(t) {}

    // logits (mask_size) and the value logit of one position (input_size floats).
    std::pair<std::vector<double>, double> forward(const float* x) const {
        const int C = 54, E = 72, T = 19;
        const Topology& topo = topology();
        const int d = s_.width;
        const auto in = [&](int offset, int rows, int cols) {
            Mat m(rows, std::vector<double>(cols));
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < cols; ++c) {
                    const double v = x[offset + r * cols + c];
                    m[r][c] = s_.log1p ? std::log1p(v) : v;
                }
            return m;
        };
        Mat xc = in(0, C, s_.fc), xe = in(C * s_.fc, E, s_.fe),
            xt = in(C * s_.fc + E * s_.fe, T, s_.ft),
            xg = in(C * s_.fc + E * s_.fe + T * s_.ft, 1, s_.fg);
        Mat hc = lin("emb_c", xc), ht = lin("emb_t", xt), ze = lin("emb_e", xe);
        Mat g = lin("emb_g.3", norm("emb_g.2", gelu(lin("emb_g.0", xg))));
        for (int i = 0; i < s_.depth; ++i) {
            const std::string b = "blocks." + std::to_string(i) + ".";
            Mat ac = norm(b + "norm_c", hc), at = norm(b + "norm_t", ht);
            Mat gb = lin(b + "glob", norm(b + "norm_g", g));
            Mat msg = lin(b + "msg_c", ac), tc = lin(b + "tile_c", at), ct = lin(b + "corner_t", ac);
            Mat uc = lin(b + "self_c", ac), ut = lin(b + "self_t", at);
            const int h = s_.hidden;
            for (int v = 0; v < C; ++v) {
                std::vector<double> m(h, 0.0), ts(h, 0.0);
                int deg = 0, nt = 0;
                for (uint8_t e : topo.vertex_edges[v]) {
                    if (e == NONE) continue;
                    const int u = topo.edge_vertices[e][0] == v ? topo.edge_vertices[e][1]
                                                                : topo.edge_vertices[e][0];
                    for (int j = 0; j < h; ++j) m[j] += gelu1(msg[u][j] + ze[e][j]);
                    ++deg;
                }
                for (uint8_t t : topo.vertex_hexes[v]) {
                    if (t == NONE) continue;
                    for (int j = 0; j < h; ++j) ts[j] += tc[t][j];
                    ++nt;
                }
                for (int j = 0; j < h; ++j) uc[v][j] += m[j] / deg + ts[j] / nt + gb[0][j];
            }
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < h; ++j) {
                    double sum = 0;
                    for (int k = 0; k < 6; ++k) sum += ct[topo.hex_vertices[t][k]][j];
                    ut[t][j] += sum / 6 + gb[0][j];
                }
            }
            add(hc, lin(b + "out_c", gelu(uc)));
            add(ht, lin(b + "out_t", gelu(ut)));
            if ((i + 1) % s_.global_every == 0) {
                Mat pool = {pools(hc, ht)};
                add(g, lin(b + "up_g", gelu(norm(b + "norm_pool", pool))));
            }
        }
        if (s_.attention_layers) {
            const auto& tt = t_.at("token_type");
            Mat tok;
            for (int v = 0; v < C; ++v) {
                tok.push_back(hc[v]);
                for (int j = 0; j < d; ++j) tok.back()[j] += tt[j];
            }
            for (int t = 0; t < T; ++t) {
                tok.push_back(ht[t]);
                for (int j = 0; j < d; ++j) tok.back()[j] += tt[d + j];
            }
            for (int l = 0; l < s_.attention_layers; ++l) {
                const std::string a = "attention." + std::to_string(l) + ".";
                Mat qkv = lin(a + "qkv", norm(a + "norm1", tok));
                const int n = C + T, heads = s_.attention_heads, dh = d / heads;
                Mat att(n, std::vector<double>(d, 0.0));
                for (int hh = 0; hh < heads; ++hh) {
                    for (int i = 0; i < n; ++i) {
                        std::vector<double> sc(n);
                        double mx = -1e300;
                        for (int j = 0; j < n; ++j) {
                            double sdot = 0;
                            for (int c = 0; c < dh; ++c)
                                sdot += qkv[i][hh * dh + c] * qkv[j][d + hh * dh + c];
                            sc[j] = sdot / std::sqrt(static_cast<double>(dh));
                            mx = std::max(mx, sc[j]);
                        }
                        double z = 0;
                        for (double& v : sc) z += (v = std::exp(v - mx));
                        for (int j = 0; j < n; ++j)
                            for (int c = 0; c < dh; ++c)
                                att[i][hh * dh + c] += sc[j] / z * qkv[j][2 * d + hh * dh + c];
                    }
                }
                add(tok, lin(a + "out", att));
                add(tok, lin(a + "ff_out", gelu(lin(a + "ff_in", norm(a + "norm2", tok)))));
            }
            hc.assign(tok.begin(), tok.begin() + C);
            ht.assign(tok.begin() + C, tok.end());
        }
        Mat ac = norm("norm_c", hc), at = norm("norm_t", ht), ag = norm("norm_g", g);
        Mat trunk_in = {ag[0]};
        Mat pool = norm("norm_pool", Mat{pools(ac, at)});
        trunk_in[0].insert(trunk_in[0].end(), pool[0].begin(), pool[0].end());
        Mat z = gelu(lin("trunk.3", gelu(norm("trunk.1", lin("trunk.0", trunk_in)))));
        Mat cx = lin("ctx", ag);
        const auto plus_ctx = [&](Mat m) {
            for (auto& row : m)
                for (int j = 0; j < d; ++j) row[j] += cx[0][j];
            return m;
        };
        Mat corner = lin("o_corner", gelu(plus_ctx(lin("h_corner", ac))));
        Mat ends(E, std::vector<double>(d));
        for (int e = 0; e < E; ++e)
            for (int j = 0; j < d; ++j)
                ends[e][j] = ac[topo.edge_vertices[e][0]][j] + ac[topo.edge_vertices[e][1]][j];
        Mat he = lin("h_edge", ends);
        add(he, lin("h_edgef", ze));
        Mat edge = lin("o_edge", gelu(plus_ctx(he)));
        Mat tile = lin("o_tile", gelu(plus_ctx(lin("h_tile", at))));
        Mat glob = lin("o_glob", z);
        std::vector<double> logits;
        int k = 0;
        for (const auto& [name, size] : s_.sections) {
            for (int i = 0; i < size; ++i) {
                if (name == "settlement") logits.push_back(corner[i][0]);
                else if (name == "city") logits.push_back(corner[i][1]);
                else if (name == "edge") logits.push_back(edge[i][0]);
                else if (name == "tile") logits.push_back(tile[i][0]);
                else logits.push_back(glob[0][k++]);
            }
        }
        return {logits, lin("o_value", z)[0][0]};
    }

private:
    static double gelu1(double x) { return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0))); }
    static Mat gelu(Mat m) {
        for (auto& r : m)
            for (double& v : r) v = gelu1(v);
        return m;
    }
    static void add(Mat& a, const Mat& b) {
        for (size_t r = 0; r < a.size(); ++r)
            for (size_t c = 0; c < a[r].size(); ++c) a[r][c] += b[r][c];
    }
    // [mean, max of a's rows; mean, max of b's rows]
    static std::vector<double> pools(const Mat& a, const Mat& b) {
        std::vector<double> out;
        for (const Mat* m : {&a, &b}) {
            const size_t n = (*m)[0].size();
            std::vector<double> mean(n, 0.0), mx(n, -1e300);
            for (const auto& r : *m)
                for (size_t j = 0; j < n; ++j) {
                    mean[j] += r[j] / m->size();
                    mx[j] = std::max(mx[j], r[j]);
                }
            out.insert(out.end(), mean.begin(), mean.end());
            out.insert(out.end(), mx.begin(), mx.end());
        }
        return out;
    }
    Mat lin(const std::string& name, const Mat& x) const {
        const auto& w = t_.at(name + ".weight");
        const auto bit = t_.find(name + ".bias");
        const size_t in = x[0].size(), out = w.size() / in;
        Mat y(x.size(), std::vector<double>(out));
        for (size_t r = 0; r < x.size(); ++r)
            for (size_t o = 0; o < out; ++o) {
                double acc = bit == t_.end() ? 0.0 : bit->second[o];
                for (size_t i = 0; i < in; ++i) acc += w[o * in + i] * x[r][i];
                y[r][o] = acc;
            }
        return y;
    }
    Mat norm(const std::string& name, Mat x) const {
        const auto& w = t_.at(name + ".weight");
        for (auto& r : x) {
            const size_t n = r.size();
            if (s_.rms) {
                double ms = 0;
                for (double v : r) ms += v * v / n;
                const double inv = 1 / std::sqrt(ms + s_.eps);
                for (size_t j = 0; j < n; ++j) r[j] = r[j] * inv * w[j];
            } else {
                const auto& b = t_.at(name + ".bias");
                double mean = 0, var = 0;
                for (double v : r) mean += v / n;
                for (double v : r) var += (v - mean) * (v - mean) / n;
                const double inv = 1 / std::sqrt(var + s_.eps);
                for (size_t j = 0; j < n; ++j) r[j] = (r[j] - mean) * inv * w[j] + b[j];
            }
        }
        return x;
    }

    Spec s_;
    const Tensors& t_;
};

// Random inputs, uniform in [0, 1) as graphnet.random_inputs gives them (scaled up for log1p).
inline std::vector<float> random_inputs(const Spec& s, int batch, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(batch) * s.input_size());
    for (float& v : x) v = s.log1p ? std::floor(u(rng) * 6) : u(rng);
    return x;
}

}  // namespace catan::graph_testing
