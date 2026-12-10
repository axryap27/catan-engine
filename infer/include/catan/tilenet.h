#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "catan/encode.h"
#include "catan/network.h"

// The attention-over-tiles policy network, run from C++: the same function as
// train/catan_rl/tiles.py's TileNet (and, with a value head, TileActorCriticNet), so
// `--arch tiles --rollout cpp` plays its games without Python.
//
//     x = log1p(observation)                       x_h: tile h's TILE_FEATURES bytes, h < TILES
//     tokens  t_h = LayerNorm(W_e x_h + b_e) + position_h                     dim floats each
//     blocks times, a pre-LayerNorm transformer block over the 19 tokens:
//             a = LayerNorm(t_h); (q_h, k_h, v_h) = W_qkv a + b_qkv           3 x dim
//             per head (dim / heads columns of q, k, v):
//                 o_h = sum_g softmax_g(q_h . k_g / sqrt(dim / heads)) v_g
//             t_h += W_o o_h + b_o                                             heads concatenated
//             t_h += W_2 ReLU(W_1 LayerNorm(t_h) + b_1) + b_2                  ff wide inside
//     t_h = LayerNorm(t_h)
//     f = [mean_h t_h, max_h t_h, x_rest]          x_rest: the self, player and global blocks
//     layers times: f = ReLU(LayerNorm(W f + b))                              hidden floats
//     logits = W_head f + b_head + board                                       MASK_SIZE
//     value  = w_value . f + b_value                                     if the file has one
//
// with every LayerNorm's eps LAYER_NORM_EPS. board: each tile scores itself, s_h = W_b t_h + b_b
// (BOARD_SCORES floats: its 6 corners for a settlement, its 6 corners for a city, its 6 sides
// for a road, itself for the robber); the settlement (city) entry of vertex v gets the mean of
// the corner scores the 1 to 3 tiles at v gave it, the road entry of edge e the mean of the side
// scores of its 1 or 2 tiles, the robber entry of tile h its own score, every other entry 0.
// Corner c of tile h is topology().hex_vertices[h][c] and side s is hex_edges[h][s] (the map is
// built here from the topology, and equals tiles.board_map()).
//
// How it is computed. Each per-token Linear is one matrix product over the 19 tokens (two
// tokens at a time share every weight load), in 4-wide vectors; the tile embedding adds up only
// the nonzero bytes of each tile, and the trunk's first layer only the nonzero bytes of x_rest
// (exactly the dense sums: adding x * w = 0 changes nothing). LayerNorm statistics, the
// softmax's normaliser, the mean pooling and the board means are taken in double; the softmax's
// exponentials in float, to 1 ulp. Every output is accumulated in an order that depends only on
// the network and the observation, so results are the same in any thread and any batch; torch
// sums in other orders, so the two agree to float rounding (about 1e-6 relative; on an M3 Pro,
// the greedy clone's logits within 6e-6, each about as close to the exact value as torch's).
// A forward pass at the default sizes costs about 2x the MLP's (28 us against 15 there).
//
// Weights come from train/catan_rl/export.py, in this little-endian format (version 1):
//
//     char[8] "CATANTIL"   magic
//     u32 version          TILES_FORMAT_VERSION
//     u32 encode_version   ENCODE_VERSION of the observations the net was trained on
//     u32 obs_size         OBS_SIZE
//     u32 mask_size        MASK_SIZE
//     u32 hidden           width of the trunk, 1 .. MLP_MAX_HIDDEN
//     u32 layers           trunk layers, 1 .. MLP_MAX_LAYERS
//     u32 has_value        0 or 1
//     u32 dim              width of a token, 1 .. TILES_MAX_DIM
//     u32 heads            attention heads, 1 .. dim, dividing dim
//     u32 blocks           transformer blocks, 0 .. TILES_MAX_BLOCKS
//     u32 ff               width of a block's per-token MLP, 1 .. TILES_MAX_FF
//     then float32 tensors, each in torch's layout (a Linear weight is (out, in), row-major), in
//     the order of the module's parameters() (its own position embedding before its layers'):
//       position (TILES, dim)
//       tile_embed weight (dim, TILE_FEATURES), bias (dim); tile_norm weight (dim), bias (dim)
//       per block: attn_norm weight (dim), bias (dim); qkv weight (3 dim, dim), bias (3 dim);
//         attn_out weight (dim, dim), bias (dim); mlp_norm weight (dim), bias (dim);
//         mlp_in weight (ff, dim), bias (ff); mlp_out weight (dim, ff), bias (dim)
//       final_norm weight (dim), bias (dim)
//       per trunk layer l: weight (hidden, l == 0 ? 2 dim + REST : hidden), bias (hidden),
//         LayerNorm weight (hidden), LayerNorm bias (hidden)
//       head weight (MASK_SIZE, hidden), bias (MASK_SIZE)
//       board_head weight (BOARD_SCORES, dim), bias (BOARD_SCORES)
//       if has_value: value_head weight (1, hidden), bias (1)
//
// and nothing after them. Anything else (wrong magic, version, sizes, length, or a weight that
// is not finite) is rejected by TileNet::parse with a message saying what is wrong. The MLP's
// files (mlp.h, magic "CATANMLP") are a format of their own, unchanged.

namespace catan {

inline constexpr char TILES_MAGIC[8] = {'C', 'A', 'T', 'A', 'N', 'T', 'I', 'L'};
inline constexpr uint32_t TILES_FORMAT_VERSION = 1;
inline constexpr size_t TILES_HEADER_BYTES = 8 + 11 * 4;
inline constexpr uint32_t TILES_MAX_DIM = 1024;
inline constexpr uint32_t TILES_MAX_BLOCKS = 64;
inline constexpr uint32_t TILES_MAX_FF = 4096;

inline constexpr int TILE_TOKENS = NUM_HEXES;           // TILES: one token per tile
inline constexpr int TILES_REST = OBS_SIZE - OBS_SELF;  // REST: x_rest, all after the tile block
inline constexpr int BOARD_CORNERS = 6;  // a tile's scores, in this order: settlement corners,
inline constexpr int BOARD_SIDES = 6;    // city corners, road sides, robber
inline constexpr int BOARD_SCORES = 2 * BOARD_CORNERS + BOARD_SIDES + 1;
static_assert(OBS_TILES == 0 && OBS_SELF == TILE_TOKENS * TILE_FEATURES,
              "the tile block comes first and the rest of the observation follows it");

class TileNet : public Network {
public:
    // Reads a weights file's bytes. std::invalid_argument, saying what is wrong, if they are not
    // a version-1 tiles file for this build's OBS_SIZE, MASK_SIZE and ENCODE_VERSION.
    static TileNet parse(const void* data, size_t size);

    // The board map: entry [k * MASK_SIZE + j] is the weight of score k (= tile * BOARD_SCORES
    // + score) in board logit j, 1 / (number of scores mapped to j) or 0. Built from the
    // topology; train/catan_rl/tiles.py's board_map() as a dense row-major matrix.
    static std::vector<float> board_map();

    int hidden() const { return hidden_; }
    int layers() const { return static_cast<int>(trunk_.size()); }
    int dim() const { return dim_; }
    int heads() const { return heads_; }
    int blocks() const { return static_cast<int>(blocks_.size()); }
    int ff() const { return ff_; }
    bool has_value() const override { return has_value_; }

    // One observation (OBS_SIZE bytes) -> logits (MASK_SIZE floats) and, if `value` is not null,
    // the value head's output (std::logic_error if the net has none).
    void forward(const uint8_t* obs, float* logits, float* value, Scratch& scratch) const override;

private:
    // Linear weights are stored transposed (in x out, row-major), so output j of a layer is a
    // running sum over its inputs in order, and a block of outputs is accumulated side by side.
    struct Block {
        std::vector<float> attn_gain, attn_shift;  // dim
        std::vector<float> qkv_wt, qkv_b;          // dim x 3 dim, 3 dim
        std::vector<float> out_wt, out_b;          // dim x dim, dim
        std::vector<float> mlp_gain, mlp_shift;    // dim
        std::vector<float> in_wt, in_b;            // dim x ff, ff
        std::vector<float> ffout_wt, ffout_b;      // ff x dim, dim
    };
    struct Layer {
        int in = 0;
        std::vector<float> wt, bias;     // in x hidden, hidden
        std::vector<float> gain, shift;  // hidden
    };

    TileNet() = default;

    int hidden_ = 0, dim_ = 0, heads_ = 0, ff_ = 0;
    bool has_value_ = false;
    std::vector<float> embed_wt_, embed_b_;        // TILE_FEATURES x dim, dim
    std::vector<float> embed_gain_, embed_shift_;  // dim
    std::vector<float> position_;                  // TILE_TOKENS x dim
    std::vector<Block> blocks_;
    std::vector<float> final_gain_, final_shift_;  // dim
    std::vector<Layer> trunk_;
    std::vector<float> head_wt_, head_b_;    // hidden x MASK_SIZE, MASK_SIZE
    std::vector<float> board_wt_, board_b_;  // dim x 20, 20: BOARD_SCORES, zero padded
    std::vector<float> value_w_;             // hidden
    float value_b_ = 0;
};

}  // namespace catan
