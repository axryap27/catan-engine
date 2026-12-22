// The board-graph network's forward pass and its weights file (see graphnet.h).
//
// A batch runs in chunks of chunk_ positions. Within a chunk every state is a row-major matrix
// with one row per (position, entity): corners P x 54 rows, tiles P x 19, edges P x 72, the
// global stream P rows. A per-entity Linear is then one matrix product over the whole chunk
// (y = x W^T + b with W^T stored in x out). In a HexBlock, the three Linears that read the
// normed corner states (self_c, msg_c, corner_t) are one product of width 3h, and the two that
// read the tile states (self_t, tile_c) one of width 2h. Message passing then gathers rows by the
// fixed topology:
//
//     u_v = self_v + g' + (1/deg v) sum over neighbours u (edge e) of GELU(msg_u + z_e)
//                       + (1/|tiles v|) sum over v's tiles t of tile_t
//     u_t = self_t + g' + (1/6) sum over t's corners v of corner_v
//
// which is what torch's dense matrices compute (dir_gather, dir_scatter, corner_tile,
// tile_corner), with the zero terms left out. Mixing::dense multiplies by those matrices
// instead, one small product per position (for the benchmark).

#include "catan/graphnet.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "catan/topology.h"
#include "catan/types.h"
#include "graph_kernels.h"
#include "weights.h"

using namespace std;

namespace catan {

namespace {

using namespace graph_detail;
using infer_detail::Reader;

constexpr int C = GRAPH_CORNERS, E = GRAPH_EDGES, T = GRAPH_TILES, N = C + T;
constexpr int NPAD = (N + 3) / 4 * 4;  // attention scores are computed 76 wide
static_assert(C == NUM_VERTICES && E == NUM_EDGES && T == NUM_HEXES);

// ---- topology ----------------------------------------------------------------------------------

struct Graph {
    // Incoming messages of corner v: from corner in_src[v][i] along edge in_edge[v][i].
    int in_count[C];
    int in_src[C][3], in_edge[C][3];
    float inv_deg[C];
    int tile_count[C];
    int tiles_of[C][3];
    float inv_tiles[C];
    int tile_corner[T][6];
    int edge_end[E][2];
    // topology_tensors.dense()'s matrices, row-major.
    vector<float> dir_gather;   // 2E x C
    vector<float> dir_scatter;  // C x 2E
    vector<float> corner_tile;  // C x T
    vector<float> tile_corners; // T x C
};

Graph build_graph() {
    const Topology& topo = topology();
    Graph g{};
    for (int e = 0; e < E; ++e) {
        g.edge_end[e][0] = topo.edge_vertices[e][0];
        g.edge_end[e][1] = topo.edge_vertices[e][1];
    }
    for (int v = 0; v < C; ++v) {
        int n = 0;
        for (uint8_t e : topo.vertex_edges[v]) {
            if (e == NONE) continue;
            const int a = g.edge_end[e][0], b = g.edge_end[e][1];
            g.in_src[v][n] = a == v ? b : a;
            g.in_edge[v][n] = e;
            ++n;
        }
        g.in_count[v] = n;
        g.inv_deg[v] = 1.0f / static_cast<float>(n);
        n = 0;
        for (uint8_t t : topo.vertex_hexes[v]) {
            if (t != NONE) g.tiles_of[v][n++] = t;
        }
        g.tile_count[v] = n;
        g.inv_tiles[v] = 1.0f / static_cast<float>(n);
    }
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < 6; ++i) g.tile_corner[t][i] = topo.hex_vertices[t][i];
    }
    g.dir_gather.assign(2 * E * C, 0.0f);
    g.dir_scatter.assign(C * 2 * E, 0.0f);
    for (int e = 0; e < E; ++e) {
        const int a = g.edge_end[e][0], b = g.edge_end[e][1];
        g.dir_gather[e * C + b] = 1;  // message b -> a
        g.dir_scatter[a * 2 * E + e] = g.inv_deg[a];
        g.dir_gather[(E + e) * C + a] = 1;  // message a -> b
        g.dir_scatter[b * 2 * E + E + e] = g.inv_deg[b];
    }
    g.corner_tile.assign(C * T, 0.0f);
    g.tile_corners.assign(T * C, 0.0f);
    for (int v = 0; v < C; ++v) {
        for (int i = 0; i < g.tile_count[v]; ++i) g.corner_tile[v * T + g.tiles_of[v][i]] = g.inv_tiles[v];
    }
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < 6; ++i) g.tile_corners[t * C + g.tile_corner[t][i]] = 1.0f / 6.0f;
    }
    return g;
}

const Graph& graph() {
    static const Graph g = build_graph();
    return g;
}

// ---- weights file ------------------------------------------------------------------------------

constexpr size_t FIXED_HEADER = 8 + 18 * 4;
constexpr size_t SECTION_BYTES = GRAPH_SECTION_NAME + 4;

bool is_board(const string& name) {
    return name == "settlement" || name == "city" || name == "edge" || name == "tile";
}

// Floats in the file after the header, for a config.
size_t file_floats(const GraphNetConfig& c, int global_outputs) {
    const size_t d = c.width, h = c.hidden, dg = c.global_width, hd = c.head;
    const size_t nb = c.norm == GraphNorm::layer ? 2 : 1;  // floats per norm feature
    size_t n = 0;
    n += d * c.corner_features + d + d * c.tile_features + d + h * c.edge_features + h;
    n += dg * c.global_features + dg + nb * dg + dg * dg + dg;
    for (int i = 0; i < c.depth; ++i) {
        n += nb * (2 * d + dg);
        n += (h * d + h) + h * d + h * d + (h * d + h) + h * d + h * dg + 2 * (d * h + d);
        if ((i + 1) % c.global_every == 0) n += nb * 4 * d + dg * 4 * d + dg;
    }
    for (int i = 0; i < c.attention_layers; ++i) {
        n += nb * 2 * d + (3 * d * d + 3 * d) + (d * d + d) + (2 * d * d + 2 * d) + (2 * d * d + d);
    }
    if (c.attention_layers) n += 2 * d;
    n += nb * (2 * d + dg) + d * dg;
    n += (d * d + d) + (2 * d + 2);
    n += (d * d + d) + d * h + (d + 1);
    n += (d * d + d) + (d + 1);
    n += nb * 4 * d;
    n += hd * (dg + 4 * d) + hd + nb * hd + hd * hd + hd;
    n += static_cast<size_t>(global_outputs) * hd + global_outputs;
    n += hd + 1;
    return n;
}

}  // namespace

struct GraphNet::Sources {
    const float* corners;
    const float* edges;
    const float* tiles;
    const float* global;
    size_t corner_stride, edge_stride, tile_stride, global_stride;  // floats between positions
};

// ---- parse -------------------------------------------------------------------------------------

GraphNet GraphNet::parse(const void* data, size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    if (size < 8 || memcmp(bytes, GRAPHNET_MAGIC, 8) != 0) {
        throw invalid_argument("GraphNet weights: not a GraphNet weights file (magic)");
    }
    Reader r(bytes + 8, size - 8, "GraphNet");
    if (size < FIXED_HEADER) r.bad("the file is shorter than its header");
    GraphNet net;
    GraphNetConfig& c = net.cfg_;
    const uint32_t version = r.u32();
    if (version != GRAPHNET_FORMAT_VERSION) {
        r.bad("format version " + to_string(version) + ", this build reads " +
              to_string(GRAPHNET_FORMAT_VERSION));
    }
    c.feature_version = r.u32();
    const auto field = [&](const char* name, uint32_t lo, uint32_t hi) {
        const uint32_t v = r.u32();
        if (v < lo || v > hi) {
            r.bad(string(name) + " is " + to_string(v) + ", not in " + to_string(lo) + " .. " +
                  to_string(hi));
        }
        return static_cast<int>(v);
    };
    c.corner_features = field("corner_features", 1, GRAPHNET_MAX_FEATURES);
    c.edge_features = field("edge_features", 1, GRAPHNET_MAX_FEATURES);
    c.tile_features = field("tile_features", 1, GRAPHNET_MAX_FEATURES);
    c.global_features = field("global_features", 1, GRAPHNET_MAX_FEATURES);
    c.width = field("width", 1, GRAPHNET_MAX_WIDTH);
    c.hidden = field("hidden", 1, GRAPHNET_MAX_WIDTH);
    c.global_width = field("global_width", 1, GRAPHNET_MAX_WIDTH);
    c.depth = field("depth", 0, GRAPHNET_MAX_DEPTH);
    c.global_every = field("global_every", 1, GRAPHNET_MAX_DEPTH);
    c.head = field("head", 1, GRAPHNET_MAX_WIDTH);
    c.norm = static_cast<GraphNorm>(field("norm", 0, 1));
    r.vector(1, &c.norm_eps, "norm_eps");
    if (!(c.norm_eps > 0)) r.bad("norm_eps must be positive");
    c.attention_layers = field("attention_layers", 0, GRAPHNET_MAX_DEPTH);
    c.attention_heads = field("attention_heads", 1, GRAPHNET_MAX_WIDTH);
    if (c.attention_layers && c.width % c.attention_heads) {
        r.bad("width " + to_string(c.width) + " is not a multiple of attention_heads " +
              to_string(c.attention_heads));
    }
    c.log1p_inputs = field("input_transform", 0, 1) == 1;
    const int sections = field("sections", 1, GRAPHNET_MAX_SECTIONS);
    if (r.left() < sections * SECTION_BYTES) r.bad("the file is shorter than its section table");
    int at = 0;
    for (int s = 0; s < sections; ++s) {
        char name[GRAPH_SECTION_NAME + 1] = {};
        for (int i = 0; i < GRAPH_SECTION_NAME / 4; ++i) {
            const uint32_t w = r.u32();
            for (int k = 0; k < 4; ++k) name[4 * i + k] = static_cast<char>((w >> (8 * k)) & 0xFF);
        }
        GraphNetConfig::Section sec{name, at, field("section size", 1, 1 << 16)};
        if (sec.name.empty()) r.bad("section " + to_string(s) + " has no name");
        for (const auto& other : c.sections) {
            if (other.name == sec.name) r.bad("section " + sec.name + " appears twice");
        }
        const int want = sec.name == "edge" ? E : sec.name == "tile" ? T : C;
        if (is_board(sec.name) && sec.size != want) {
            r.bad("section " + sec.name + " has " + to_string(sec.size) + " entries, the board " +
                  to_string(want));
        }
        int* slot = sec.name == "settlement" ? &net.sec_settlement_
                    : sec.name == "city"     ? &net.sec_city_
                    : sec.name == "edge"     ? &net.sec_edge_
                    : sec.name == "tile"     ? &net.sec_tile_
                                             : nullptr;
        if (slot) {
            *slot = at;
        } else {
            for (int k = 0; k < sec.size; ++k) net.global_map_.push_back({net.global_outputs_++, at + k});
        }
        at += sec.size;
        c.sections.push_back(std::move(sec));
    }
    for (const char* name : {"settlement", "city", "edge", "tile"}) {
        if (net.section_start(name) < 0) r.bad(string("the mask has no ") + name + " section");
    }
    net.mask_size_ = at;
    net.input_size_ = C * c.corner_features + E * c.edge_features + T * c.tile_features +
                      c.global_features;
    const size_t want = file_floats(c, net.global_outputs_);
    if (r.left() != 4 * want) {
        r.bad("the file holds " + to_string(r.left()) + " bytes of weights, its header says " +
              to_string(4 * want));
    }

    const int d = c.width, h = c.hidden, dg = c.global_width, hd = c.head;
    const auto norm = [&](Norm& n, int dim, const char* what) {
        n.w.resize(dim);
        r.vector(dim, n.w.data(), what);
        if (c.norm == GraphNorm::layer) {
            n.b.resize(dim);
            r.vector(dim, n.b.data(), what);
        }
    };
    // A Linear(in, out) into columns [col, col + out) of L (whose width is L.out); its bias, if
    // any, into L.b there.
    const auto linear_into = [&](Linear& L, int in, int out, int col, bool bias,
                                 const char* what) {
        r.matrix_t(out, in, L.wt.data() + col, L.out, what);
        if (bias) r.vector(out, L.b.data() + col, what);
    };
    const auto make = [](int in, int out, bool bias) {
        Linear L;
        L.in = in;
        L.out = out;
        L.wt.assign(static_cast<size_t>(in) * out, 0.0f);
        if (bias) L.b.assign(out, 0.0f);
        return L;
    };
    const auto linear = [&](Linear& L, int in, int out, bool bias, const char* what) {
        L = make(in, out, bias);
        linear_into(L, in, out, 0, bias, what);
    };

    linear(net.emb_c_, c.corner_features, d, true, "emb_c");
    linear(net.emb_t_, c.tile_features, d, true, "emb_t");
    linear(net.emb_e_, c.edge_features, h, true, "emb_e");
    linear(net.emb_g0_, c.global_features, dg, true, "emb_g.0");
    norm(net.emb_g_norm_, dg, "emb_g.2");
    linear(net.emb_g3_, dg, dg, true, "emb_g.3");
    for (int i = 0; i < c.depth; ++i) {
        HexBlock b;
        norm(b.norm_c, d, "blocks.norm_c");
        norm(b.norm_t, d, "blocks.norm_t");
        norm(b.norm_g, dg, "blocks.norm_g");
        b.corner_proj = make(d, 3 * h, true);
        b.tile_proj = make(d, 2 * h, true);
        linear_into(b.corner_proj, d, h, 0, true, "blocks.self_c");
        linear_into(b.corner_proj, d, h, h, false, "blocks.msg_c");
        linear_into(b.tile_proj, d, h, h, false, "blocks.tile_c");
        linear_into(b.tile_proj, d, h, 0, true, "blocks.self_t");
        linear_into(b.corner_proj, d, h, 2 * h, false, "blocks.corner_t");
        linear(b.glob, dg, h, false, "blocks.glob");
        linear(b.out_c, h, d, true, "blocks.out_c");
        linear(b.out_t, h, d, true, "blocks.out_t");
        b.update_global = (i + 1) % c.global_every == 0;
        if (b.update_global) {
            norm(b.norm_pool, 4 * d, "blocks.norm_pool");
            linear(b.up_g, 4 * d, dg, true, "blocks.up_g");
        }
        net.blocks_.push_back(std::move(b));
    }
    for (int i = 0; i < c.attention_layers; ++i) {
        AttnBlock a;
        norm(a.norm1, d, "attention.norm1");
        norm(a.norm2, d, "attention.norm2");
        linear(a.qkv, d, 3 * d, true, "attention.qkv");
        linear(a.out, d, d, true, "attention.out");
        linear(a.ff_in, d, 2 * d, true, "attention.ff_in");
        linear(a.ff_out, 2 * d, d, true, "attention.ff_out");
        net.attention_.push_back(std::move(a));
    }
    if (c.attention_layers) {
        net.token_type_.resize(2 * d);
        r.vector(2 * d, net.token_type_.data(), "token_type");
    }
    norm(net.norm_c_, d, "norm_c");
    norm(net.norm_t_, d, "norm_t");
    norm(net.norm_g_, dg, "norm_g");
    linear(net.ctx_, dg, d, false, "ctx");
    linear(net.h_corner_, d, d, true, "h_corner");
    net.o_corner_.resize(2 * d);
    r.vector(2 * d, net.o_corner_.data(), "o_corner");
    r.vector(2, net.o_corner_b_, "o_corner");
    linear(net.h_edge_, d, d, true, "h_edge");
    linear(net.h_edgef_, h, d, false, "h_edgef");
    net.o_edge_.resize(d);
    r.vector(d, net.o_edge_.data(), "o_edge");
    r.vector(1, &net.o_edge_b_, "o_edge");
    linear(net.h_tile_, d, d, true, "h_tile");
    net.o_tile_.resize(d);
    r.vector(d, net.o_tile_.data(), "o_tile");
    r.vector(1, &net.o_tile_b_, "o_tile");
    norm(net.norm_pool_, 4 * d, "norm_pool");
    linear(net.trunk0_, dg + 4 * d, hd, true, "trunk.0");
    norm(net.trunk_norm_, hd, "trunk.1");
    linear(net.trunk3_, hd, hd, true, "trunk.3");
    linear(net.o_glob_, hd, net.global_outputs_, true, "o_glob");
    net.o_value_.resize(hd);
    r.vector(hd, net.o_value_.data(), "o_value");
    r.vector(1, &net.o_value_b_, "o_value");
    if (r.left() != 0) r.bad("weights left over after the last tensor");
    graph();  // build the topology tables now, not inside the first forward pass
    return net;
}

int GraphNet::section_start(const string& name) const {
    for (const auto& s : cfg_.sections) {
        if (s.name == name) return s.start;
    }
    return -1;
}

bool GraphNet::blas_available() {
    return graph_detail::blas_available();
}

void GraphNet::blas_single_threaded() {
    graph_detail::blas_single_threaded();
}

void GraphNet::set_backend(Backend b) {
    if (b == Backend::blas && !blas_available()) {
        throw logic_error("GraphNet: this build has no BLAS backend (Accelerate)");
    }
    backend_ = b;
}

void GraphNet::set_chunk(int positions) {
    if (positions < 1) throw invalid_argument("GraphNet: chunk must be at least 1");
    chunk_ = positions;
}

float GraphNet::win_probability(float value_logit) {
    return static_cast<float>(1.0 / (1.0 + exp(-static_cast<double>(value_logit))));
}

double GraphNet::macs_per_position() const {
    const double d = cfg_.width, h = cfg_.hidden, dg = cfg_.global_width, hd = cfg_.head;
    double m = C * cfg_.corner_features * d + T * cfg_.tile_features * d +
               E * cfg_.edge_features * h + cfg_.global_features * dg + dg * dg;
    for (const auto& b : blocks_) {
        m += C * d * 3 * h + T * d * 2 * h + dg * h + (C + T) * h * d + 2 * E * h;
        if (b.update_global) m += 4 * d * dg;
    }
    m += attention_.size() * (N * d * (3 * d + d + 4 * d) + 2.0 * N * N * d);
    m += (dg + 4 * d) * hd + hd * hd + hd * (global_outputs_ + 1) + dg * d;
    m += C * d * d * 2 + E * h * d + T * d * d + (2 * C + E + T) * d;
    return m;
}

// ---- forward -----------------------------------------------------------------------------------

namespace {

// The chunk's working memory, carved from one float buffer.
struct Layout {
    size_t xc, xe, xt, xg, hc, ht, ze, g, ac, at, gn, cproj, tproj, gb, uc, ut, pool, gtmp;
    size_t tok, qkv, att, ff, kt, srow;
    size_t dg2e, dmc, dmt;  // dense mixing
    size_t trunk_in, z1, z, cctx, gout, hcor, pe, fe, ebuf, htile, total;
};

Layout layout(const GraphNetConfig& c, int P, int global_outputs) {
    const size_t d = c.width, h = c.hidden, dg = c.global_width, hd = c.head;
    Layout L{};
    size_t at = 0;
    const auto take = [&](size_t n) {
        const size_t here = at;
        at += (n + 15) / 16 * 16;  // 64-byte aligned offsets
        return here;
    };
    L.xc = take(P * C * c.corner_features);
    L.xe = take(P * E * c.edge_features);
    L.xt = take(P * T * c.tile_features);
    L.xg = take(P * c.global_features);
    L.hc = take(P * C * d);
    L.ht = take(P * T * d);
    L.ze = take(P * E * h);
    L.g = take(P * dg);
    L.ac = take(P * C * d);
    L.at = take(P * T * d);
    L.gn = take(P * dg);
    L.cproj = take(P * C * 3 * h);
    L.tproj = take(P * T * 2 * h);
    L.gb = take(P * h);
    L.uc = take(P * C * h);
    L.ut = take(P * T * h);
    L.pool = take(P * 4 * d);
    L.gtmp = take(P * max(dg, 4 * d) + h);
    if (c.attention_layers) {
        L.tok = take(P * N * d);
        L.qkv = take(P * N * 3 * d);
        L.att = take(P * N * d);
        L.ff = take(P * N * 2 * d);
        L.kt = take(d * NPAD);
        L.srow = take(N * NPAD);
    }
    L.dg2e = take(2 * E * h);
    L.dmc = take(C * h);
    L.dmt = take(T * h);
    L.trunk_in = take(P * (dg + 4 * d));
    L.z1 = take(P * hd);
    L.z = take(P * hd);
    L.cctx = take(P * d);
    L.gout = take(P * max(global_outputs, 1));
    L.hcor = take(C * d);
    L.pe = take(C * d);
    L.fe = take(E * d);
    L.ebuf = take(d);
    L.htile = take(T * d);
    L.total = at;
    return L;
}

float dot(const float* a, const float* b, int n) {
    f32x4 acc{};
    int j = 0;
    for (; j + 4 <= n; j += 4) acc += load4(a + j) * load4(b + j);
    float s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (; j < n; ++j) s += a[j] * b[j];
    return s;
}

// Mean and max over `rows` rows of width n (stride n) into out[0..n) and out[n..2n).
void mean_max(const float* x, int rows, int n, float* out) {
    float* mean = out;
    float* mx = out + n;
    memcpy(mean, x, sizeof(float) * n);
    memcpy(mx, x, sizeof(float) * n);
    for (int r = 1; r < rows; ++r) {
        const float* row = x + static_cast<size_t>(r) * n;
        int j = 0;
        for (; j + 4 <= n; j += 4) {
            store4(mean + j, load4(mean + j) + load4(row + j));
            store4(mx + j, vmax(load4(mx + j), load4(row + j)));
        }
        for (; j < n; ++j) {
            mean[j] += row[j];
            mx[j] = max(mx[j], row[j]);
        }
    }
    const float inv = 1.0f / static_cast<float>(rows);
    for (int j = 0; j < n; ++j) mean[j] *= inv;
}

bool any_legal(const uint8_t* mask, int start, int size) {
    for (int i = 0; i < size; ++i) {
        if (mask[start + i]) return true;
    }
    return false;
}

}  // namespace

size_t GraphNet::scratch_floats() const {
    return layout(cfg_, chunk_, global_outputs_).total;
}

void GraphNet::forward(const float* inputs, int batch, float* logits, float* value_logits,
                       Scratch& scratch, const uint8_t* mask) const {
    const GraphNetConfig& c = cfg_;
    const size_t s = input_size_;
    const size_t i1 = static_cast<size_t>(C) * c.corner_features;
    const size_t i2 = i1 + static_cast<size_t>(E) * c.edge_features;
    const size_t i3 = i2 + static_cast<size_t>(T) * c.tile_features;
    const Sources src{inputs, inputs + i1, inputs + i2, inputs + i3, s, s, s, s};
    float* mem = scratch.floats(scratch_floats());
    for (int p0 = 0; p0 < batch; p0 += chunk_) {
        run_chunk(src, p0, min(chunk_, batch - p0), logits, value_logits, mask, mem);
    }
}

void GraphNet::forward(const float* corners, const float* edges, const float* tiles,
                       const float* global, int batch, float* logits, float* value_logits,
                       Scratch& scratch, const uint8_t* mask) const {
    const GraphNetConfig& c = cfg_;
    const Sources src{corners,
                      edges,
                      tiles,
                      global,
                      static_cast<size_t>(C) * c.corner_features,
                      static_cast<size_t>(E) * c.edge_features,
                      static_cast<size_t>(T) * c.tile_features,
                      static_cast<size_t>(c.global_features)};
    float* mem = scratch.floats(scratch_floats());
    for (int p0 = 0; p0 < batch; p0 += chunk_) {
        run_chunk(src, p0, min(chunk_, batch - p0), logits, value_logits, mask, mem);
    }
}

void GraphNet::run_chunk(const Sources& src, int p0, int P, float* logits_out,
                         float* value_out, const uint8_t* mask_in, float* mem) const {
    const GraphNetConfig& c = cfg_;
    const Graph& G = graph();
    const int d = c.width, h = c.hidden, dg = c.global_width, hd = c.head;
    const Layout L = layout(c, chunk_, global_outputs_);
    float* const xc = mem + L.xc;
    float* const xe = mem + L.xe;
    float* const xt = mem + L.xt;
    float* const xg = mem + L.xg;
    float* const hc = mem + L.hc;
    float* const ht = mem + L.ht;
    float* const ze = mem + L.ze;
    float* const g = mem + L.g;
    float* const ac = mem + L.ac;
    float* const at = mem + L.at;
    float* const gn = mem + L.gn;
    float* const cproj = mem + L.cproj;
    float* const tproj = mem + L.tproj;
    float* const gb = mem + L.gb;
    float* const uc = mem + L.uc;
    float* const ut = mem + L.ut;
    float* const pool = mem + L.pool;
    float* const gtmp = mem + L.gtmp;

    const bool blas = backend_ == Backend::blas;
    const auto gemm = [&](int rows, int cols, int depth, const float* x, size_t ldx,
                          const float* w, size_t ldw, const float* bias, bool acc, float* y,
                          size_t ldy) {
        if (blas) {
            gemm_blas(rows, cols, depth, x, ldx, w, ldw, bias, acc, y, ldy);
        } else {
            gemm_portable(rows, cols, depth, x, ldx, w, ldw, bias, acc, y, ldy);
        }
    };
    // y = x W^T + b over `rows` rows (x stride ldx, y stride ldy), or y += that.
    const auto mm = [&](const Linear& lin, int rows, const float* x, size_t ldx, float* y,
                        size_t ldy, bool acc) {
        gemm(rows, lin.out, lin.in, x, ldx, lin.wt.data(), lin.out,
             lin.b.empty() ? nullptr : lin.b.data(), acc, y, ldy);
    };
    const double eps = c.norm_eps;
    const auto norm_rows = [&](const Norm& n, int dim, const float* x, int rows, size_t ldx,
                               float* out, size_t ldo) {
        const float* shift = n.b.empty() ? nullptr : n.b.data();
        for (int r = 0; r < rows; ++r) norm_row(x + r * ldx, dim, n.w.data(), shift, eps, out + r * ldo);
    };

    // ---- inputs and embeddings ----
    const auto copy_in = [&](const float* base, size_t stride, size_t n, float* dst) {
        for (int p = 0; p < P; ++p) {
            const float* from = base + static_cast<size_t>(p0 + p) * stride;
            float* to = dst + p * n;
            if (c.log1p_inputs) {
                for (size_t i = 0; i < n; ++i) to[i] = log1pf(from[i]);
            } else {
                memcpy(to, from, n * sizeof(float));
            }
        }
    };
    copy_in(src.corners, src.corner_stride, static_cast<size_t>(C) * c.corner_features, xc);
    copy_in(src.edges, src.edge_stride, static_cast<size_t>(E) * c.edge_features, xe);
    copy_in(src.tiles, src.tile_stride, static_cast<size_t>(T) * c.tile_features, xt);
    copy_in(src.global, src.global_stride, c.global_features, xg);
    mm(emb_c_, P * C, xc, c.corner_features, hc, d, false);
    mm(emb_t_, P * T, xt, c.tile_features, ht, d, false);
    mm(emb_e_, P * E, xe, c.edge_features, ze, h, false);
    mm(emb_g0_, P, xg, c.global_features, gtmp, dg, false);
    gelu_rows(gtmp, P, dg, dg);
    norm_rows(emb_g_norm_, dg, gtmp, P, dg, gtmp, dg);
    mm(emb_g3_, P, gtmp, dg, g, dg, false);

    // ---- HexBlocks ----
    const bool dense = mixing_ == Mixing::dense;
    for (const HexBlock& b : blocks_) {
        norm_rows(b.norm_c, d, hc, P * C, d, ac, d);
        norm_rows(b.norm_t, d, ht, P * T, d, at, d);
        norm_rows(b.norm_g, dg, g, P, dg, gn, dg);
        mm(b.glob, P, gn, dg, gb, h, false);
        mm(b.corner_proj, P * C, ac, d, cproj, 3 * h, false);
        mm(b.tile_proj, P * T, at, d, tproj, 2 * h, false);
        for (int p = 0; p < P; ++p) {
            const float* cp = cproj + static_cast<size_t>(p) * C * 3 * h;
            const float* tp = tproj + static_cast<size_t>(p) * T * 2 * h;
            const float* zp = ze + static_cast<size_t>(p) * E * h;
            const float* gp = gb + static_cast<size_t>(p) * h;
            float* up = uc + static_cast<size_t>(p) * C * h;
            float* vp = ut + static_cast<size_t>(p) * T * h;
            if (!dense) {
                float* msg = gtmp + static_cast<size_t>(P) * max(dg, 4 * d);  // h floats
                for (int v = 0; v < C; ++v) {
                    float* u = up + v * h;
                    const float* self = cp + v * 3 * h;
                    for (int j = 0; j < h; ++j) u[j] = 0;
                    for (int i = 0; i < G.in_count[v]; ++i) {
                        add_gelu_of_sum(u, cp + G.in_src[v][i] * 3 * h + h, zp + G.in_edge[v][i] * h, h);
                    }
                    const float inv_deg = G.inv_deg[v], inv_t = G.inv_tiles[v];
                    float* ts = msg;  // the tile sum, reusing the message buffer
                    memcpy(ts, tp + G.tiles_of[v][0] * 2 * h + h, sizeof(float) * h);
                    for (int i = 1; i < G.tile_count[v]; ++i) add_to(ts, tp + G.tiles_of[v][i] * 2 * h + h, h);
                    for (int j = 0; j < h; ++j) u[j] = self[j] + u[j] * inv_deg + ts[j] * inv_t + gp[j];
                    gelu(u, h);
                }
                for (int t = 0; t < T; ++t) {
                    float* u = vp + t * h;
                    const float* self = tp + t * 2 * h;
                    const int* ring = G.tile_corner[t];
                    memcpy(u, cp + ring[0] * 3 * h + 2 * h, sizeof(float) * h);
                    for (int i = 1; i < 6; ++i) add_to(u, cp + ring[i] * 3 * h + 2 * h, h);
                    for (int j = 0; j < h; ++j) u[j] = self[j] + u[j] * (1.0f / 6.0f) + gp[j];
                    gelu(u, h);
                }
            } else {
                float* gm = mem + L.dg2e;  // 2E x h
                float* mc = mem + L.dmc;   // C x h
                float* mt = mem + L.dmt;   // T x h
                gemm(2 * E, h, C, G.dir_gather.data(), C, cp + h, 3 * h, nullptr, false, gm, h);
                for (int k = 0; k < 2 * E; ++k) add_to(gm + k * h, zp + (k % E) * h, h);
                gelu_rows(gm, 2 * E, h, h);
                gemm(C, h, 2 * E, G.dir_scatter.data(), 2 * E, gm, h, nullptr, false, up, h);
                gemm(C, h, T, G.corner_tile.data(), T, tp + h, 2 * h, nullptr, false, mc, h);
                gemm(T, h, C, G.tile_corners.data(), C, cp + 2 * h, 3 * h, nullptr, false, mt, h);
                for (int v = 0; v < C; ++v) {
                    float* u = up + v * h;
                    for (int j = 0; j < h; ++j) u[j] += cp[v * 3 * h + j] + mc[v * h + j] + gp[j];
                }
                for (int t = 0; t < T; ++t) {
                    float* u = vp + t * h;
                    for (int j = 0; j < h; ++j) u[j] = tp[t * 2 * h + j] + mt[t * h + j] + gp[j];
                }
                gelu_rows(up, C, h, h);
                gelu_rows(vp, T, h, h);
            }
        }
        mm(b.out_c, P * C, uc, h, hc, d, true);
        mm(b.out_t, P * T, ut, h, ht, d, true);
        if (b.update_global) {
            for (int p = 0; p < P; ++p) {
                float* pp = pool + static_cast<size_t>(p) * 4 * d;
                mean_max(hc + static_cast<size_t>(p) * C * d, C, d, pp);
                mean_max(ht + static_cast<size_t>(p) * T * d, T, d, pp + 2 * d);
            }
            norm_rows(b.norm_pool, 4 * d, pool, P, 4 * d, pool, 4 * d);
            gelu_rows(pool, P, 4 * d, 4 * d);
            mm(b.up_g, P, pool, 4 * d, g, dg, true);
        }
    }

    // ---- attention over the 73 corner and tile tokens ----
    if (!attention_.empty()) {
        float* tok = mem + L.tok;
        float* qkv = mem + L.qkv;
        float* att = mem + L.att;
        float* ff = mem + L.ff;
        float* kt = mem + L.kt;
        float* srow = mem + L.srow;
        for (int p = 0; p < P; ++p) {
            for (int v = 0; v < C; ++v) {
                float* o = tok + (static_cast<size_t>(p) * N + v) * d;
                const float* x = hc + (static_cast<size_t>(p) * C + v) * d;
                for (int j = 0; j < d; ++j) o[j] = x[j] + token_type_[j];
            }
            for (int t = 0; t < T; ++t) {
                float* o = tok + (static_cast<size_t>(p) * N + C + t) * d;
                const float* x = ht + (static_cast<size_t>(p) * T + t) * d;
                for (int j = 0; j < d; ++j) o[j] = x[j] + token_type_[d + j];
            }
        }
        const int heads = c.attention_heads, dh = d / heads;
        const float scale = static_cast<float>(1.0 / sqrt(static_cast<double>(dh)));
        for (const AttnBlock& a : attention_) {
            norm_rows(a.norm1, d, tok, P * N, d, att, d);
            mm(a.qkv, P * N, att, d, qkv, 3 * d, false);
            for (int p = 0; p < P; ++p) {
                const float* base = qkv + static_cast<size_t>(p) * N * 3 * d;
                for (int hh = 0; hh < heads; ++hh) {
                    const int qo = hh * dh, ko = d + hh * dh, vo = 2 * d + hh * dh;
                    for (int cc = 0; cc < dh; ++cc) {
                        float* row = kt + cc * NPAD;
                        for (int j = 0; j < N; ++j) row[j] = base[j * 3 * d + ko + cc] * scale;
                        for (int j = N; j < NPAD; ++j) row[j] = 0;
                    }
                    // Scores S = Q K^T / sqrt(dh) (N x NPAD; the padding columns are zeroed
                    // and never read), a softmax per row, then O = softmax(S) V: two products.
                    float* scores = srow;
                    gemm(N, NPAD, dh, base + qo, 3 * d, kt, NPAD, nullptr, false, scores, NPAD);
                    for (int i = 0; i < N; ++i) {
                        float* row = scores + i * NPAD;
                        float mx = row[0];
                        for (int j = 1; j < N; ++j) mx = max(mx, row[j]);
                        for (int j = 0; j < NPAD; j += 4) store4(row + j, exp4(load4(row + j) - splat(mx)));
                        for (int j = N; j < NPAD; ++j) row[j] = 0;
                        const float inv = static_cast<float>(1.0 / sum4(row, N));
                        for (int j = 0; j < NPAD; j += 4) store4(row + j, load4(row + j) * splat(inv));
                    }
                    gemm(N, dh, N, scores, NPAD, base + vo, 3 * d, nullptr, false,
                         att + static_cast<size_t>(p) * N * d + qo, d);
                }
            }
            mm(a.out, P * N, att, d, tok, d, true);
            norm_rows(a.norm2, d, tok, P * N, d, att, d);
            mm(a.ff_in, P * N, att, d, ff, 2 * d, false);
            gelu_rows(ff, P * N, 2 * d, 2 * d);
            mm(a.ff_out, P * N, ff, 2 * d, tok, d, true);
        }
        for (int p = 0; p < P; ++p) {
            memcpy(hc + static_cast<size_t>(p) * C * d, tok + static_cast<size_t>(p) * N * d,
                   sizeof(float) * C * d);
            memcpy(ht + static_cast<size_t>(p) * T * d, tok + (static_cast<size_t>(p) * N + C) * d,
                   sizeof(float) * T * d);
        }
    }

    // ---- trunk ----
    norm_rows(norm_c_, d, hc, P * C, d, ac, d);
    norm_rows(norm_t_, d, ht, P * T, d, at, d);
    float* const trunk_in = mem + L.trunk_in;
    const int tw = dg + 4 * d;
    for (int p = 0; p < P; ++p) {
        float* row = trunk_in + static_cast<size_t>(p) * tw;
        norm_row(g + static_cast<size_t>(p) * dg, dg, norm_g_.w.data(),
                 norm_g_.b.empty() ? nullptr : norm_g_.b.data(), eps, row);
        mean_max(ac + static_cast<size_t>(p) * C * d, C, d, row + dg);
        mean_max(at + static_cast<size_t>(p) * T * d, T, d, row + dg + 2 * d);
        norm_row(row + dg, 4 * d, norm_pool_.w.data(),
                 norm_pool_.b.empty() ? nullptr : norm_pool_.b.data(), eps, row + dg);
    }
    float* const z1 = mem + L.z1;
    float* const z = mem + L.z;
    mm(trunk0_, P, trunk_in, tw, z1, hd, false);
    norm_rows(trunk_norm_, hd, z1, P, hd, z1, hd);
    gelu_rows(z1, P, hd, hd);
    mm(trunk3_, P, z1, hd, z, hd, false);
    gelu_rows(z, P, hd, hd);
    float* const gout = mem + L.gout;
    if (global_outputs_) mm(o_glob_, P, z, hd, gout, global_outputs_, false);
    float* const cctx = mem + L.cctx;
    mm(ctx_, P, trunk_in, tw, cctx, d, false);  // ag: the first dg floats of each trunk row

    // ---- heads, one position at a time ----
    float* const hcor = mem + L.hcor;
    float* const pe = mem + L.pe;
    float* const fe = mem + L.fe;
    float* const ebuf = mem + L.ebuf;
    float* const htile = mem + L.htile;
    constexpr float NEG_INF = -numeric_limits<float>::infinity();
    for (int p = 0; p < P; ++p) {
        const int pos = p0 + p;
        float* out = logits_out + static_cast<size_t>(pos) * mask_size_;
        const uint8_t* mask = mask_in ? mask_in + static_cast<size_t>(pos) * mask_size_ : nullptr;
        const float* zp = z + static_cast<size_t>(p) * hd;
        const float* ctxp = cctx + static_cast<size_t>(p) * d;
        const float* acp = ac + static_cast<size_t>(p) * C * d;
        const float* atp = at + static_cast<size_t>(p) * T * d;
        if (value_out) value_out[pos] = dot(zp, o_value_.data(), hd) + o_value_b_;
        for (const auto& [k, entry] : global_map_) out[entry] = gout[static_cast<size_t>(p) * global_outputs_ + k];

        if (!mask || any_legal(mask, sec_settlement_, C) || any_legal(mask, sec_city_, C)) {
            mm(h_corner_, C, acp, d, hcor, d, false);
            for (int v = 0; v < C; ++v) add_to(hcor + v * d, ctxp, d);
            gelu_rows(hcor, C, d, d);
            for (int v = 0; v < C; ++v) {
                out[sec_settlement_ + v] = dot(hcor + v * d, o_corner_.data(), d) + o_corner_b_[0];
                out[sec_city_ + v] = dot(hcor + v * d, o_corner_.data() + d, d) + o_corner_b_[1];
            }
        } else {
            for (int v = 0; v < C; ++v) out[sec_settlement_ + v] = out[sec_city_ + v] = NEG_INF;
        }
        if (!mask || any_legal(mask, sec_edge_, E)) {
            gemm(C, d, d, acp, d, h_edge_.wt.data(), d, nullptr, false, pe, d);
            mm(h_edgef_, E, ze + static_cast<size_t>(p) * E * h, h, fe, d, false);
            for (int e = 0; e < E; ++e) {
                const float* a = pe + G.edge_end[e][0] * d;
                const float* bb = pe + G.edge_end[e][1] * d;
                const float* f = fe + e * d;
                for (int j = 0; j < d; ++j) ebuf[j] = (a[j] + bb[j] + h_edge_.b[j]) + f[j] + ctxp[j];
                gelu(ebuf, d);
                out[sec_edge_ + e] = dot(ebuf, o_edge_.data(), d) + o_edge_b_;
            }
        } else {
            for (int e = 0; e < E; ++e) out[sec_edge_ + e] = NEG_INF;
        }
        if (!mask || any_legal(mask, sec_tile_, T)) {
            mm(h_tile_, T, atp, d, htile, d, false);
            for (int t = 0; t < T; ++t) add_to(htile + t * d, ctxp, d);
            gelu_rows(htile, T, d, d);
            for (int t = 0; t < T; ++t) out[sec_tile_ + t] = dot(htile + t * d, o_tile_.data(), d) + o_tile_b_;
        } else {
            for (int t = 0; t < T; ++t) out[sec_tile_ + t] = NEG_INF;
        }
        if (mask) {
            for (int i = 0; i < mask_size_; ++i) {
                if (!mask[i]) out[i] = NEG_INF;
            }
        }
    }
}

}  // namespace catan
