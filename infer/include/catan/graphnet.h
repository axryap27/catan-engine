#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "catan/network.h"

// The board-graph policy/value network, run from C++: the same function as
// train/catan_rl/graphnet.py's GraphNet (outputs(x, aux=False)), so search and self-play can
// evaluate it without Python.
//
// Inputs are not encode.h's uint8 observation but four float feature tensors per position, from
// the graph encoder (not written yet; GraphNet takes whatever it emits, of the widths the file
// declares), laid out as GraphNet.split_flat reads them:
//
//     corners [54][Fc], edges [72][Fe], tiles [19][Ft], global [Fg]        input_size() floats
//
// one position after another (batch x input_size() floats). Entity ids are topology.h's. Outputs:
//
//     logits [mask_size()]   in the file's mask layout (its sections: the board sections
//                            settlement, city (54 each), edge (72), tile (19) from the corner,
//                            edge and tile heads; every other section, in mask order, from the
//                            trunk's global Linear)
//     value_logit            the win logit of the side to move: P(win) = sigmoid(value_logit)
//
// The aux heads (vp_margin, turns_left, own_corner, own_edge) are training targets only and are
// not exported. With a legal-move mask (mask_size() bytes per position, nonzero = legal),
// illegal entries' logits are -infinity, and a board head whose section(s) have no legal entry
// in that position is not computed at all (most decisions need none of them).
//
// How it is computed (graphnet.cpp has the details). States are position-major ([position]
// [entity][width] rows), and the batch runs in chunks of chunk() positions so the working set
// stays in cache; every per-entity Linear is one matrix product over all rows of the chunk.
// Message passing uses the board's sparse fixed topology: each corner sums its 2-3 incoming
// messages and its 1-3 tiles, each tile its 6 corners (Mixing::sparse, the default), or the
// dense matrices of topology_tensors.dense() (Mixing::dense, kept to benchmark: ~50x the
// arithmetic, slower). The matrix products run on a portable 4-lane kernel (Backend::portable,
// GCC/Clang vector extensions: NEON or SSE) or, where built with Apple's Accelerate
// (CATAN_HAVE_ACCELERATE), on cblas_sgemm (Backend::blas, the AMX units). GELU is exact (erf,
// a rational approximation to 4e-7); LayerNorm/RMSNorm statistics are taken in double.
//
// Determinism: with Backend::portable every output is summed in an order fixed by the weights
// and the position alone, so a position gives the same bits in any batch, chunk and thread.
// Backend::blas leaves the order to Accelerate, which may change it with the matrix shapes (the
// chunk's row count): results then agree across batches to float rounding, not bit for bit.
// Either agrees with torch to float rounding (about 1e-6 relative).
//
// Weights come from train/catan_rl/export.py (graphnet_export.py), in this little-endian format
// (version 1):
//
//     char[8] "CATANGRF"   magic
//     u32 version          GRAPHNET_FORMAT_VERSION
//     u32 feature_version  version of the graph features the net was trained on (0: unset);
//                          not checked here, the encoder's caller compares it
//     u32 corner_features, edge_features, tile_features, global_features   Fc, Fe, Ft, Fg
//     u32 width, hidden, global_width                                       d, h, dg
//     u32 depth, global_every, head
//     u32 norm             0 LayerNorm (weight and bias), 1 RMSNorm (weight only)
//     f32 norm_eps         every norm's eps (torch's: 1e-5 LayerNorm, float32 epsilon RMSNorm)
//     u32 attention_layers, attention_heads
//     u32 input_transform  0 none, 1 log1p
//     u32 sections         number of mask sections, then per section, in mask order:
//                          char[12] name (NUL-padded), u32 size
//     then float32 tensors in torch's layout (a Linear weight is (out, in), row-major); norm(n)
//     is a norm's weight (n) and, for LayerNorm, its bias (n):
//       emb_c (d, Fc), bias; emb_t (d, Ft), bias; emb_e (h, Fe), bias
//       emb_g.0 (dg, Fg), bias; emb_g.2 norm(dg); emb_g.3 (dg, dg), bias
//       per block i < depth: norm_c norm(d); norm_t norm(d); norm_g norm(dg);
//         self_c (h, d), bias; msg_c (h, d); tile_c (h, d); self_t (h, d), bias; corner_t (h, d);
//         glob (h, dg); out_c (d, h), bias; out_t (d, h), bias;
//         if (i + 1) % global_every == 0: norm_pool norm(4d); up_g (dg, 4d), bias
//       per attention layer: norm1 norm(d); norm2 norm(d); qkv (3d, d), bias; out (d, d), bias;
//         ff_in (2d, d), bias; ff_out (d, 2d), bias
//       if attention_layers: token_type (2, d)
//       norm_c norm(d); norm_t norm(d); norm_g norm(dg)
//       ctx (d, dg)
//       h_corner (d, d), bias; o_corner rows 0..1 (2, d), bias[0..1]     settlement, city
//       h_edge (d, d), bias; h_edgef (d, h); o_edge row 0 (1, d), bias[0]
//       h_tile (d, d), bias; o_tile (1, d), bias
//       norm_pool norm(4d)
//       trunk.0 (head, dg + 4d), bias; trunk.1 norm(head); trunk.3 (head, head), bias
//       o_glob (G, head), bias        G = the global sections' total size
//       o_value (1, head), bias
//
// and nothing after them. Anything else (wrong magic, version, sizes, sections, length, or a
// weight that is not finite) is rejected by GraphNet::parse with a message saying what is wrong.

namespace catan {

inline constexpr char GRAPHNET_MAGIC[8] = {'C', 'A', 'T', 'A', 'N', 'G', 'R', 'F'};
inline constexpr uint32_t GRAPHNET_FORMAT_VERSION = 1;
inline constexpr int GRAPH_CORNERS = 54;
inline constexpr int GRAPH_EDGES = 72;
inline constexpr int GRAPH_TILES = 19;
inline constexpr int GRAPH_SECTION_NAME = 12;  // bytes per section name in the file
inline constexpr uint32_t GRAPHNET_MAX_WIDTH = 4096;
inline constexpr uint32_t GRAPHNET_MAX_FEATURES = 1 << 16;
inline constexpr uint32_t GRAPHNET_MAX_DEPTH = 256;
inline constexpr uint32_t GRAPHNET_MAX_SECTIONS = 64;

enum class GraphNorm : uint32_t { layer = 0, rms = 1 };

struct GraphNetConfig {
    struct Section {
        std::string name;
        int start = 0;
        int size = 0;
    };
    uint32_t feature_version = 0;
    int corner_features = 0, edge_features = 0, tile_features = 0, global_features = 0;
    int width = 0, hidden = 0, global_width = 0;
    int depth = 0, global_every = 1, head = 0;
    GraphNorm norm = GraphNorm::layer;
    float norm_eps = 1e-5f;
    int attention_layers = 0, attention_heads = 1;
    bool log1p_inputs = false;
    std::vector<Section> sections;  // in mask order, contiguous from 0
};

class GraphNet {
public:
    using Scratch = Network::Scratch;  // one per thread, shared with the other networks

    enum class Backend { portable, blas };
    enum class Mixing { sparse, dense };

    // Reads a weights file's bytes. std::invalid_argument, saying what is wrong, if they are not
    // a version-1 GraphNet file.
    static GraphNet parse(const void* data, size_t size);

    // Whether this build has Backend::blas (Accelerate). Without it, set_backend(blas) throws.
    static bool blas_available();
    // Accelerate's BLAS may split a large product over its own threads; self-play and search
    // already run one forward pass per thread, so this makes it single-threaded (process-wide;
    // a no-op without Accelerate or before macOS 15).
    static void blas_single_threaded();

    const GraphNetConfig& config() const { return cfg_; }
    int input_size() const { return input_size_; }  // floats per position
    int mask_size() const { return mask_size_; }
    int section_start(const std::string& name) const;  // -1 if the file has no such section

    // Tuning, not thread-safe: set before sharing the net between threads. Defaults: portable
    // (bit-reproducible) backend, sparse mixing, 16-position chunks.
    void set_backend(Backend b);
    void set_mixing(Mixing m) { mixing_ = m; }
    void set_chunk(int positions);
    Backend backend() const { return backend_; }
    Mixing mixing() const { return mixing_; }
    int chunk() const { return chunk_; }

    // batch positions (batch x input_size() floats) -> logits (batch x mask_size()) and, if
    // value_logits is not null, value logits (batch). mask: null, or batch x mask_size() bytes
    // (see above). Pure function of the weights and inputs; thread-safe with one scratch per
    // thread.
    void forward(const float* inputs, int batch, float* logits, float* value_logits,
                 Scratch& scratch, const uint8_t* mask = nullptr) const;

    // The same with the four feature tensors in separate arrays: corners (batch x 54 x Fc),
    // edges (batch x 72 x Fe), tiles (batch x 19 x Ft), global (batch x Fg).
    void forward(const float* corners, const float* edges, const float* tiles,
                 const float* global, int batch, float* logits, float* value_logits,
                 Scratch& scratch, const uint8_t* mask = nullptr) const;

    // P(win) = sigmoid(value_logit), as GraphNet.logits_and_value gives it.
    static float win_probability(float value_logit);

    // Multiply-adds per position, for the benchmark (sparse mixing, no mask).
    double macs_per_position() const;

private:
    struct Norm {
        std::vector<float> w, b;  // b empty for RMSNorm
    };
    struct Linear {
        int in = 0, out = 0;
        std::vector<float> wt;  // in x out, row-major (torch's weight transposed)
        std::vector<float> b;   // out, or empty (no bias)
    };
    struct HexBlock {
        Norm norm_c, norm_t, norm_g;
        Linear corner_proj;  // d -> 3h: [self_c (with its bias) | msg_c | corner_t]
        Linear tile_proj;    // d -> 2h: [self_t (with its bias) | tile_c]
        Linear glob;         // dg -> h
        Linear out_c, out_t;  // h -> d
        bool update_global = false;
        Norm norm_pool;
        Linear up_g;  // 4d -> dg
    };
    struct AttnBlock {
        Norm norm1, norm2;
        Linear qkv, out, ff_in, ff_out;
    };
    struct Sources;  // the four inputs of one chunk

    GraphNet() = default;
    void run_chunk(const Sources& src, int p0, int count, float* logits, float* value_logits,
                   const uint8_t* mask, float* mem) const;
    size_t scratch_floats() const;

    GraphNetConfig cfg_;
    int input_size_ = 0, mask_size_ = 0, global_outputs_ = 0;
    int sec_settlement_ = -1, sec_city_ = -1, sec_edge_ = -1, sec_tile_ = -1;
    std::vector<std::array<int, 2>> global_map_;  // (output of o_glob, mask entry) pairs
    Backend backend_ = Backend::portable;
    Mixing mixing_ = Mixing::sparse;
    int chunk_ = 16;

    Linear emb_c_, emb_t_, emb_e_, emb_g0_, emb_g3_;
    Norm emb_g_norm_;
    std::vector<HexBlock> blocks_;
    std::vector<AttnBlock> attention_;
    std::vector<float> token_type_;  // 2 x d
    Norm norm_c_, norm_t_, norm_g_;
    Linear ctx_;
    Linear h_corner_, h_edge_, h_edgef_, h_tile_;
    std::vector<float> o_corner_;  // 2 x d (torch layout: row per output)
    float o_corner_b_[2] = {0, 0};
    std::vector<float> o_edge_, o_tile_;  // d each
    float o_edge_b_ = 0, o_tile_b_ = 0;
    Norm norm_pool_;
    Linear trunk0_, trunk3_;
    Norm trunk_norm_;
    Linear o_glob_;
    std::vector<float> o_value_;  // head
    float o_value_b_ = 0;
};

}  // namespace catan
