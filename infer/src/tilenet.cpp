// The tiles network's forward pass and its weights file (see tilenet.h).
//
// Every Linear is y = W x + b with W kept transposed (in x out): for each input k, add x[k]
// times row k of W^T into the outputs, a block of outputs at a time held in registers while the
// inputs stream past. A per-token Linear runs over all 19 tokens as one matrix product, two
// tokens at a time so each weight load serves both. Each output is a running sum in input
// order, the same order in every call, which is what makes the results independent of threads
// and of which other observations are being evaluated.

#include "catan/tilenet.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "catan/mlp.h"
#include "catan/topology.h"
#include "weights.h"

using namespace std;

namespace catan {

namespace {

using infer_detail::LOG1P;
using infer_detail::Reader;

constexpr double LN_EPS = static_cast<double>(LAYER_NORM_EPS);
// 19-wide products (attention over the tiles, a tile's board scores) are computed 20 wide,
// whole vectors, with a zero column of weights; the extra column is never read.
constexpr int PADDED = (TILE_TOKENS + 3) / 4 * 4;
static_assert(BOARD_SCORES <= PADDED);

// ---- kernels ---------------------------------------------------------------------------------

// Four floats side by side (a NEON or SSE register), with GCC's and Clang's vector extensions:
// the kernels are vectorized on any target without intrinsics. Every operation is lane by lane,
// so each lane computes its own output exactly as scalar code would, in the same order.
typedef float f32x4 __attribute__((vector_size(16)));

inline f32x4 load4(const float* p) {
    f32x4 v;
    memcpy(&v, p, sizeof v);  // an unaligned load
    return v;
}
inline void store4(float* p, f32x4 v) {
    memcpy(p, &v, sizeof v);
}
inline f32x4 splat(float x) {
    return f32x4{x, x, x, x};
}

// e^x for x <= 0, four at a time, to about 1 ulp (Cephes's expf: x = n ln 2 + r with |r| <=
// ln 2 / 2, a degree-5 polynomial for e^r, times 2^n); below -87, e^-87 (about 1.6e-38, a
// zero next to the softmax's largest term, 1).
typedef int32_t i32x4 __attribute__((vector_size(16)));

inline f32x4 exp4(f32x4 x) {
    const f32x4 low = splat(-87.0f);
    const i32x4 under = x < low;  // all ones where true
    x = bit_cast<f32x4>((bit_cast<i32x4>(x) & ~under) | (bit_cast<i32x4>(low) & under));
    // n = floor(x log2(e) + 1/2): truncation, minus 1 where that rounded up.
    const f32x4 t = x * splat(1.44269504088896341f) + splat(0.5f);
    i32x4 n = __builtin_convertvector(t, i32x4);
    const i32x4 up = __builtin_convertvector(n, f32x4) > t;
    n += up;  // -1 where it rounded up
    const f32x4 fn = __builtin_convertvector(n, f32x4);
    const f32x4 r = x - fn * splat(0.693359375f) - fn * splat(-2.12194440e-4f);
    f32x4 p = splat(1.9875691500e-4f);
    p = p * r + splat(1.3981999507e-3f);
    p = p * r + splat(8.3334519073e-3f);
    p = p * r + splat(4.1665795894e-2f);
    p = p * r + splat(1.6666665459e-1f);
    p = p * r + splat(5.0000001201e-1f);
    p = p * (r * r) + r + splat(1.0f);
    return p * bit_cast<f32x4>((n + 127) << 23);  // 2^n: n >= -126, a normal float
}

// R rows, 4 V columns: y[r][j] = bias[j] (0 if null) + sum over k < depth, in order, of
// x[r][k] * w[k][j]. Row strides ldx, ldw, ldy, in floats.
template <int R, int V>
inline void block(const float* x, int ldx, int depth, const float* w, int ldw, const float* bias,
                  float* y, int ldy) {
    f32x4 acc[R][V];
    for (int v = 0; v < V; ++v) {
        const f32x4 b = bias ? load4(bias + 4 * v) : f32x4{};
        for (int r = 0; r < R; ++r) acc[r][v] = b;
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

// The same for the last n < 4 columns, one at a time.
template <int R>
inline void block_tail(const float* x, int ldx, int depth, const float* w, int ldw,
                       const float* bias, int n, float* y, int ldy) {
    for (int j = 0; j < n; ++j) {
        float acc[R];
        for (int r = 0; r < R; ++r) acc[r] = bias ? bias[j] : 0.0f;
        for (int k = 0; k < depth; ++k) {
            const float wk = w[static_cast<size_t>(k) * ldw + j];
            for (int r = 0; r < R; ++r) acc[r] += x[r * ldx + k] * wk;
        }
        for (int r = 0; r < R; ++r) y[r * ldy + j] = acc[r];
    }
}

template <int R>
void row_block(const float* x, int ldx, int depth, const float* w, int ldw, const float* bias,
               int cols, float* y, int ldy) {
    const auto b = [&](int j) { return bias ? bias + j : nullptr; };
    int j = 0;
    if constexpr (R == 1) {  // a single row (the trunk, the head): wide blocks, as the MLP's
        for (; j + 64 <= cols; j += 64) block<1, 16>(x, ldx, depth, w + j, ldw, b(j), y + j, ldy);
    }
    for (; j + 32 <= cols; j += 32) block<R, 8>(x, ldx, depth, w + j, ldw, b(j), y + j, ldy);
    for (; j + 16 <= cols; j += 16) block<R, 4>(x, ldx, depth, w + j, ldw, b(j), y + j, ldy);
    for (; j + 4 <= cols; j += 4) block<R, 1>(x, ldx, depth, w + j, ldw, b(j), y + j, ldy);
    if (j < cols) block_tail<R>(x, ldx, depth, w + j, ldw, b(j), cols - j, y + j, ldy);
}

// y (rows x cols) = x (rows x depth) w (depth x cols) + bias, every output summed in input
// order. bias may be null (0). Two rows at a time: each weight loaded serves both.
void matmul(const float* x, int ldx, int rows, int depth, const float* w, int ldw,
            const float* bias, int cols, float* y, int ldy) {
    int r = 0;
    for (; r + 2 <= rows; r += 2) {
        row_block<2>(x + static_cast<size_t>(r) * ldx, ldx, depth, w, ldw, bias, cols,
                     y + static_cast<size_t>(r) * ldy, ldy);
    }
    if (r < rows) {
        row_block<1>(x + static_cast<size_t>(r) * ldx, ldx, depth, w, ldw, bias, cols,
                     y + static_cast<size_t>(r) * ldy, ldy);
    }
}

// y[j] = bias[j] + sum over t < count, in order, of v[t] * w[idx[t]][j], for j < cols: a
// matrix-vector product over only the inputs idx (ascending), whose values are v.
template <int V>
inline void sparse_block(const uint16_t* idx, const float* v, int count, const float* w, int ldw,
                         const float* bias, float* y) {
    f32x4 acc[V];
    for (int u = 0; u < V; ++u) acc[u] = load4(bias + 4 * u);
    for (int t = 0; t < count; ++t) {
        const float* wk = w + static_cast<size_t>(idx[t]) * ldw;
        const f32x4 x = splat(v[t]);
        for (int u = 0; u < V; ++u) acc[u] += x * load4(wk + 4 * u);
    }
    for (int u = 0; u < V; ++u) store4(y + 4 * u, acc[u]);
}

void sparse_matvec(const uint16_t* idx, const float* v, int count, const float* w, int ldw,
                   const float* bias, int cols, float* y) {
    int j = 0;
    for (; j + 64 <= cols; j += 64) sparse_block<16>(idx, v, count, w + j, ldw, bias + j, y + j);
    for (; j + 32 <= cols; j += 32) sparse_block<8>(idx, v, count, w + j, ldw, bias + j, y + j);
    for (; j + 16 <= cols; j += 16) sparse_block<4>(idx, v, count, w + j, ldw, bias + j, y + j);
    for (; j + 4 <= cols; j += 4) sparse_block<1>(idx, v, count, w + j, ldw, bias + j, y + j);
    for (; j < cols; ++j) {
        float acc = bias[j];
        for (int t = 0; t < count; ++t) acc += v[t] * w[static_cast<size_t>(idx[t]) * ldw + j];
        y[j] = acc;
    }
}

// The sum of y[0..n) in double, in a fixed order: eight running sums (j % 8), then those
// added up pairwise. (One running sum would make every addition wait for the one before.)
double sum_double(const float* y, int n) {
    double s[8] = {};
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        for (int i = 0; i < 8; ++i) s[i] += y[j + i];
    }
    for (int i = 0; j < n; ++j, ++i) s[i] += y[j];
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

// out[j] = LayerNorm(y)[j] = (y[j] - mean) / sqrt(var + eps) * gain[j] + shift[j], j < n, with
// the mean and the (biased, as torch's) variance taken in double. out may be y.
void layer_norm(const float* y, int n, const float* gain, const float* shift, float* out) {
    const double mean = sum_double(y, n) / n;
    double s[8] = {};
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        for (int i = 0; i < 8; ++i) {
            const double d = y[j + i] - mean;
            s[i] += d * d;
        }
    }
    for (int i = 0; j < n; ++j, ++i) {
        const double d = y[j] - mean;
        s[i] += d * d;
    }
    const double var = (((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]))) / n;
    const double inv_std = 1.0 / sqrt(var + LN_EPS);
    for (j = 0; j < n; ++j) {
        out[j] = static_cast<float>((y[j] - mean) * inv_std) * gain[j] + shift[j];
    }
}

// The nonzero bytes of bytes[0..n), in order: their positions plus `offset` into idx, their
// log1p into v; returns how many. Most of an observation is zero, in runs: eight zero bytes at a
// time are skipped with one test.
int gather_nonzero(const uint8_t* bytes, int n, int offset, uint16_t* idx, float* v) {
    int count = 0;
    const auto take = [&](int k) {
        if (bytes[k] != 0) {
            idx[count] = static_cast<uint16_t>(offset + k);
            v[count++] = LOG1P.v[bytes[k]];
        }
    };
    int k = 0;
    for (; k + 8 <= n; k += 8) {
        uint64_t word;
        memcpy(&word, bytes + k, sizeof word);
        if (word == 0) continue;
        for (int i = 0; i < 8; ++i) take(k + i);
    }
    for (; k < n; ++k) take(k);
    return count;
}

// ---- the board map ---------------------------------------------------------------------------

// The board logit of one mask entry: the mean of 1 to 3 tile scores.
struct BoardEntry {
    uint16_t entry = 0;  // index into the logits
    uint8_t count = 0;
    uint8_t tile[3] = {};
    uint8_t score[3] = {};  // 0 .. BOARD_SCORES - 1
};

struct BoardMap {
    static constexpr int ENTRIES = 2 * NUM_VERTICES + NUM_EDGES + NUM_HEXES;
    BoardEntry e[ENTRIES];

    BoardMap() {
        const Topology& topo = topology();
        // Entries in mask order: settlements, cities, edges, tiles.
        for (int v = 0; v < NUM_VERTICES; ++v) {
            e[v].entry = static_cast<uint16_t>(MASK_SETTLEMENT + v);
            e[NUM_VERTICES + v].entry = static_cast<uint16_t>(MASK_CITY + v);
        }
        for (int edge = 0; edge < NUM_EDGES; ++edge) {
            e[2 * NUM_VERTICES + edge].entry = static_cast<uint16_t>(MASK_EDGE + edge);
        }
        const auto add = [&](int at, int h, int score) {
            BoardEntry& b = e[at];
            if (b.count == 3) throw logic_error("board map: more than 3 tiles share an entry");
            b.tile[b.count] = static_cast<uint8_t>(h);
            b.score[b.count++] = static_cast<uint8_t>(score);
        };
        for (int h = 0; h < NUM_HEXES; ++h) {
            for (int c = 0; c < BOARD_CORNERS; ++c) {
                const int v = topo.hex_vertices[h][c];
                if (v >= NUM_VERTICES) throw logic_error("board map: a land hex lacks a corner");
                add(v, h, c);
                add(NUM_VERTICES + v, h, BOARD_CORNERS + c);
            }
            for (int s = 0; s < BOARD_SIDES; ++s) {
                const int edge = topo.hex_edges[h][s];
                if (edge >= NUM_EDGES) throw logic_error("board map: a land hex lacks a side");
                add(2 * NUM_VERTICES + edge, h, 2 * BOARD_CORNERS + s);
            }
            e[2 * NUM_VERTICES + NUM_EDGES + h].entry = static_cast<uint16_t>(MASK_TILE + h);
            add(2 * NUM_VERTICES + NUM_EDGES + h, h, 2 * BOARD_CORNERS + BOARD_SIDES);
        }
        for (const BoardEntry& b : e) {
            if (b.count == 0) throw logic_error("board map: an entry no tile scores");
        }
    }
};

const BoardMap& board() {
    static const BoardMap map;
    return map;
}

// ---- reading the file ------------------------------------------------------------------------

[[noreturn]] void bad(const string& why) {
    throw invalid_argument("tiles weights: " + why);
}

}  // namespace

vector<float> TileNet::board_map() {
    vector<float> m(static_cast<size_t>(TILE_TOKENS) * BOARD_SCORES * MASK_SIZE, 0.0f);
    for (const BoardEntry& b : board().e) {
        for (int i = 0; i < b.count; ++i) {
            m[static_cast<size_t>(b.tile[i] * BOARD_SCORES + b.score[i]) * MASK_SIZE + b.entry] =
                static_cast<float>(1.0 / b.count);
        }
    }
    return m;
}

TileNet TileNet::parse(const void* data, size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    if (size < TILES_HEADER_BYTES) {
        bad(to_string(size) + " bytes is too short for the " + to_string(TILES_HEADER_BYTES) +
            "-byte header");
    }
    if (memcmp(bytes, TILES_MAGIC, sizeof TILES_MAGIC) != 0) {
        bad("not a tiles weights file (it does not start with \"CATANTIL\")");
    }
    Reader in(bytes + sizeof TILES_MAGIC, size - sizeof TILES_MAGIC, "tiles");
    const uint32_t version = in.u32();
    const uint32_t encode_version = in.u32();
    const uint32_t obs_size = in.u32();
    const uint32_t mask_size = in.u32();
    const uint32_t hidden = in.u32();
    const uint32_t layers = in.u32();
    const uint32_t has_value = in.u32();
    const uint32_t dim = in.u32();
    const uint32_t heads = in.u32();
    const uint32_t blocks = in.u32();
    const uint32_t ff = in.u32();
    if (version != TILES_FORMAT_VERSION) {
        bad("format version " + to_string(version) + ", but this build reads version " +
            to_string(TILES_FORMAT_VERSION));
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
    if (dim < 1 || dim > TILES_MAX_DIM) {
        bad("dim must be 1.." + to_string(TILES_MAX_DIM) + ", got " + to_string(dim));
    }
    if (heads < 1 || heads > dim || dim % heads != 0) {
        bad("heads must divide dim " + to_string(dim) + ", got " + to_string(heads));
    }
    if (blocks > TILES_MAX_BLOCKS) {
        bad("blocks must be 0.." + to_string(TILES_MAX_BLOCKS) + ", got " + to_string(blocks));
    }
    if (ff < 1 || ff > TILES_MAX_FF) {
        bad("ff must be 1.." + to_string(TILES_MAX_FF) + ", got " + to_string(ff));
    }

    const uint64_t d = dim, h = hidden, f = ff;
    const uint64_t trunk_in = 2 * d + TILES_REST;
    const uint64_t per_block =
        2 * d + 3 * d * d + 3 * d + d * d + d + 2 * d + f * d + f + d * f + d;
    const uint64_t floats = d * TILE_FEATURES + d + 2 * d + TILE_TOKENS * d + blocks * per_block +
                            2 * d + h * trunk_in + (layers - 1) * h * h + layers * 3 * h +
                            MASK_SIZE * h + MASK_SIZE + BOARD_SCORES * d + BOARD_SCORES +
                            (has_value ? h + 1 : 0);
    if (in.left() != floats * 4) {
        bad("hidden " + to_string(hidden) + ", layers " + to_string(layers) + ", dim " +
            to_string(dim) + ", blocks " + to_string(blocks) + ", ff " + to_string(ff) +
            (has_value ? ", with" : ", without") + " a value head need " +
            to_string(TILES_HEADER_BYTES + floats * 4) + " bytes, got " + to_string(size));
    }

    TileNet net;
    const int D = static_cast<int>(dim), H = static_cast<int>(hidden), F = static_cast<int>(ff);
    net.hidden_ = H;
    net.dim_ = D;
    net.heads_ = static_cast<int>(heads);
    net.ff_ = F;
    net.has_value_ = has_value == 1;
    const auto matrix_t = [&](vector<float>& out, int rows, int cols, const char* what) {
        out.assign(static_cast<size_t>(rows) * cols, 0.0f);
        in.matrix_t(rows, cols, out.data(), rows, what);
    };
    const auto vec = [&](vector<float>& out, int n, const char* what) {
        out.resize(n);
        in.vector(n, out.data(), what);
    };
    vec(net.position_, TILE_TOKENS * D, "position");
    matrix_t(net.embed_wt_, D, TILE_FEATURES, "tile_embed's weight");
    vec(net.embed_b_, D, "tile_embed's bias");
    vec(net.embed_gain_, D, "tile_norm's weight");
    vec(net.embed_shift_, D, "tile_norm's bias");
    for (uint32_t b = 0; b < blocks; ++b) {
        Block k;
        vec(k.attn_gain, D, "a block's attn_norm weight");
        vec(k.attn_shift, D, "a block's attn_norm bias");
        matrix_t(k.qkv_wt, 3 * D, D, "a block's qkv weight");
        vec(k.qkv_b, 3 * D, "a block's qkv bias");
        matrix_t(k.out_wt, D, D, "a block's attn_out weight");
        vec(k.out_b, D, "a block's attn_out bias");
        vec(k.mlp_gain, D, "a block's mlp_norm weight");
        vec(k.mlp_shift, D, "a block's mlp_norm bias");
        matrix_t(k.in_wt, F, D, "a block's mlp_in weight");
        vec(k.in_b, F, "a block's mlp_in bias");
        matrix_t(k.ffout_wt, D, F, "a block's mlp_out weight");
        vec(k.ffout_b, D, "a block's mlp_out bias");
        net.blocks_.push_back(std::move(k));
    }
    vec(net.final_gain_, D, "final_norm's weight");
    vec(net.final_shift_, D, "final_norm's bias");
    for (uint32_t l = 0; l < layers; ++l) {
        Layer layer;
        layer.in = l == 0 ? static_cast<int>(trunk_in) : H;
        matrix_t(layer.wt, H, layer.in, "a trunk layer's weight");
        vec(layer.bias, H, "a trunk layer's bias");
        vec(layer.gain, H, "a trunk LayerNorm weight");
        vec(layer.shift, H, "a trunk LayerNorm bias");
        net.trunk_.push_back(std::move(layer));
    }
    matrix_t(net.head_wt_, MASK_SIZE, H, "the head's weight");
    vec(net.head_b_, MASK_SIZE, "the head's bias");
    net.board_wt_.assign(static_cast<size_t>(D) * PADDED, 0.0f);
    in.matrix_t(BOARD_SCORES, D, net.board_wt_.data(), PADDED, "the board head's weight");
    net.board_b_.assign(PADDED, 0.0f);
    in.vector(BOARD_SCORES, net.board_b_.data(), "the board head's bias");
    if (net.has_value_) {
        vec(net.value_w_, H, "the value head's weight");
        in.vector(1, &net.value_b_, "the value head's bias");
    }
    board();  // build the map now (it throws if the topology is not what it expects)
    return net;
}

// ---- the forward pass ------------------------------------------------------------------------

void TileNet::forward(const uint8_t* obs, float* logits, float* value, Scratch& scratch) const {
    if (value && !has_value_) throw logic_error("TileNet::forward: this net has no value head");
    constexpr int T = TILE_TOKENS;
    const int D = dim_, D3 = 3 * dim_, F = ff_, H = hidden_;
    const int hd = D / heads_;
    const int trunk_in = 2 * D + TILES_REST;

    // Working memory, carved from the scratch.
    const size_t wide = static_cast<size_t>(max({D3, F, PADDED}));
    const size_t need = 3 * static_cast<size_t>(T) * D      // tokens, normed, attended
                        + static_cast<size_t>(T) * wide     // qkv, the MLP's hidden layer, scores
                        + static_cast<size_t>(T) * D        // a Linear's output before the residual
                        + static_cast<size_t>(hd) * PADDED  // one head's keys, transposed
                        + static_cast<size_t>(T) * PADDED   // one head's attention weights
                        + static_cast<size_t>(trunk_in)     // the trunk's (nonzero) inputs
                        + 2 * static_cast<size_t>(max(H, MASK_SIZE));
    float* tokens = scratch.floats(need);
    float* normed = tokens + T * D;
    float* attended = normed + T * D;
    float* wide_buf = attended + T * D;
    float* lin = wide_buf + T * wide;
    float* keys_t = lin + T * D;
    float* weights = keys_t + hd * PADDED;
    float* trunk_x = weights + T * PADDED;
    float* a = trunk_x + trunk_in;
    float* b = a + max(H, MASK_SIZE);
    uint16_t* idx = scratch.indices(static_cast<size_t>(max(trunk_in, TILE_FEATURES)));

    // Tile tokens: each tile's nonzero bytes through the shared embedding, LayerNorm, position.
    for (int h = 0; h < T; ++h) {
        const int count =
            gather_nonzero(obs + OBS_TILES + h * TILE_FEATURES, TILE_FEATURES, 0, idx, trunk_x);
        float* t = tokens + h * D;
        sparse_matvec(idx, trunk_x, count, embed_wt_.data(), D, embed_b_.data(), D, t);
        layer_norm(t, D, embed_gain_.data(), embed_shift_.data(), t);
        const float* pos = position_.data() + h * D;
        for (int j = 0; j < D; ++j) t[j] += pos[j];
    }

    // The transformer blocks.
    const float scale = static_cast<float>(1.0 / sqrt(static_cast<double>(hd)));
    for (int c = 0; c < hd; ++c) {
        for (int g = T; g < PADDED; ++g) keys_t[c * PADDED + g] = 0;
    }
    for (const Block& k : blocks_) {
        for (int h = 0; h < T; ++h) {
            layer_norm(tokens + h * D, D, k.attn_gain.data(), k.attn_shift.data(), normed + h * D);
        }
        float* qkv = wide_buf;  // T x 3D: queries, keys, values; head i owns columns i hd ..
        matmul(normed, D, T, D, k.qkv_wt.data(), D3, k.qkv_b.data(), D3, qkv, D3);
        for (int head = 0; head < heads_; ++head) {
            const float* q = qkv + head * hd;
            const float* key = qkv + D + head * hd;
            const float* v = qkv + 2 * D + head * hd;
            for (int g = 0; g < T; ++g) {
                for (int c = 0; c < hd; ++c) keys_t[c * PADDED + g] = key[g * D3 + c];
            }
            // q . k for every pair of tokens, then a softmax over each row (the normaliser in
            // double).
            matmul(q, D3, T, hd, keys_t, PADDED, nullptr, PADDED, weights, PADDED);
            for (int i = 0; i < T; ++i) {
                float* row = weights + i * PADDED;
                float top = row[0];
                for (int g = 1; g < T; ++g) top = max(top, row[g]);
                float e[PADDED];
                for (int g = 0; g < PADDED; g += 4) {
                    store4(e + g, exp4((load4(row + g) - splat(top)) * splat(scale)));
                }
                const double inv_total = 1.0 / sum_double(e, T);
                for (int g = 0; g < T; ++g) row[g] = static_cast<float>(e[g] * inv_total);
            }
            matmul(weights, PADDED, T, T, v, D3, nullptr, hd, attended + head * hd, D);
        }
        matmul(attended, D, T, D, k.out_wt.data(), D, k.out_b.data(), D, lin, D);
        for (int i = 0; i < T * D; ++i) tokens[i] += lin[i];

        for (int h = 0; h < T; ++h) {
            layer_norm(tokens + h * D, D, k.mlp_gain.data(), k.mlp_shift.data(), normed + h * D);
        }
        float* inner = wide_buf;  // T x F
        matmul(normed, D, T, D, k.in_wt.data(), F, k.in_b.data(), F, inner, F);
        for (int i = 0; i < T * F; ++i) inner[i] = inner[i] > 0 ? inner[i] : 0;
        matmul(inner, F, T, F, k.ffout_wt.data(), D, k.ffout_b.data(), D, lin, D);
        for (int i = 0; i < T * D; ++i) tokens[i] += lin[i];
    }
    for (int h = 0; h < T; ++h) {
        layer_norm(tokens + h * D, D, final_gain_.data(), final_shift_.data(), tokens + h * D);
    }

    // The trunk: [mean, max of the tokens, log1p of the rest], the rest's nonzero entries only.
    for (int j = 0; j < D; ++j) {
        double sum = 0;
        float top = tokens[j];
        for (int h = 0; h < T; ++h) {
            sum += tokens[h * D + j];
            top = max(top, tokens[h * D + j]);
        }
        trunk_x[j] = static_cast<float>(sum / T);
        trunk_x[D + j] = top;
    }
    for (int j = 0; j < 2 * D; ++j) idx[j] = static_cast<uint16_t>(j);
    const int count =
        2 * D + gather_nonzero(obs + OBS_SELF, TILES_REST, 2 * D, idx + 2 * D, trunk_x + 2 * D);
    const Layer& first = trunk_.front();
    sparse_matvec(idx, trunk_x, count, first.wt.data(), H, first.bias.data(), H, b);
    float* x = a;  // a layer's input (after LayerNorm and ReLU)
    float* y = b;  // its output before them
    const auto norm_relu = [&](const Layer& layer) {
        layer_norm(y, H, layer.gain.data(), layer.shift.data(), x);
        for (int j = 0; j < H; ++j) x[j] = x[j] > 0 ? x[j] : 0;
    };
    norm_relu(first);
    for (size_t l = 1; l < trunk_.size(); ++l) {
        const Layer& layer = trunk_[l];
        matmul(x, H, 1, H, layer.wt.data(), H, layer.bias.data(), H, y, H);
        norm_relu(layer);
    }

    // The head, plus the board logits: each tile's scores, averaged onto the board's entries.
    matmul(x, H, 1, H, head_wt_.data(), MASK_SIZE, head_b_.data(), MASK_SIZE, logits, MASK_SIZE);
    float* scores = wide_buf;  // T x PADDED: tile h's score k at h * PADDED + k
    matmul(tokens, D, T, D, board_wt_.data(), PADDED, board_b_.data(), PADDED, scores, PADDED);
    for (const BoardEntry& e : board().e) {
        double sum = 0;
        for (int i = 0; i < e.count; ++i) sum += scores[e.tile[i] * PADDED + e.score[i]];
        logits[e.entry] = static_cast<float>(logits[e.entry] + sum / e.count);
    }
    if (value) {
        double v = value_b_;
        for (int j = 0; j < H; ++j) v += static_cast<double>(x[j]) * value_w_[j];
        *value = static_cast<float>(v);
    }
}

}  // namespace catan
