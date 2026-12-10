#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "catan/encode.h"

// The policy network, run from C++: the same function as train/catan_rl/policy.py's PolicyNet
// (and, with a value head, actor_critic.py's ActorCriticNet), so self-play can pick moves
// without Python.
//
//     x = log1p(observation)                                    OBS_SIZE floats
//     layers times: x = ReLU(LayerNorm(W x + b))                hidden floats, LayerNorm with
//                                                               eps LAYER_NORM_EPS and a gain
//                                                               and bias per feature
//     logits = W_head x + b_head                                MASK_SIZE floats
//     value  = w_value . x + b_value                            (only if the file has one)
//
// The observation is uint8 and mostly zero (about 250 of its 2355 bytes are set), so the first
// layer adds up only the columns of the nonzero inputs; log1p of a byte is a 256-entry table.
// That gives exactly the dense sum (adding x * w = 0 changes nothing). Every output of every
// layer is accumulated in a fixed order that depends only on the network and the observation,
// so results are the same in any thread and any batch; torch sums in another order, so the two
// agree to float rounding (about 1e-6), not bit for bit.
//
// Weights come from train/catan_rl/export.py, in this little-endian format (version 1):
//
//     char[8] "CATANMLP"   magic
//     u32 version          MLP_FORMAT_VERSION
//     u32 encode_version   ENCODE_VERSION of the observations the net was trained on
//     u32 obs_size         OBS_SIZE
//     u32 mask_size        MASK_SIZE
//     u32 hidden           width of every layer, 1 .. MLP_MAX_HIDDEN
//     u32 layers           1 .. MLP_MAX_LAYERS
//     u32 has_value        0 or 1
//     then float32 tensors, each in torch's layout (a Linear weight is (out, in), row-major):
//       per layer l = 0 .. layers - 1: weight (hidden, l == 0 ? obs_size : hidden), bias
//         (hidden), LayerNorm weight (hidden), LayerNorm bias (hidden)
//       head weight (mask_size, hidden), head bias (mask_size)
//       if has_value: value weight (1, hidden), value bias (1)
//
// and nothing after them. Anything else (wrong magic, version, sizes, length, or a weight that
// is not finite) is rejected by Mlp::parse with a message saying what is wrong.

namespace catan {

inline constexpr char MLP_MAGIC[8] = {'C', 'A', 'T', 'A', 'N', 'M', 'L', 'P'};
inline constexpr uint32_t MLP_FORMAT_VERSION = 1;
inline constexpr size_t MLP_HEADER_BYTES = 8 + 7 * 4;
inline constexpr uint32_t MLP_MAX_HIDDEN = 4096;
inline constexpr uint32_t MLP_MAX_LAYERS = 64;
inline constexpr float LAYER_NORM_EPS = 1e-5f;  // torch.nn.LayerNorm's default

class Mlp {
public:
    // Working memory for forward(): activations and the list of nonzero inputs. One per thread;
    // it grows to fit the first network it is used with.
    class Scratch {
        friend class Mlp;
        std::vector<float> a_, b_;       // activations
        std::vector<uint16_t> nonzero_;  // which inputs are not 0 ...
        std::vector<float> input_;       // ... and their log1p
    };

    // Reads a weights file's bytes. std::invalid_argument, saying what is wrong, if they are not
    // a version-1 file for this build's OBS_SIZE, MASK_SIZE and ENCODE_VERSION.
    static Mlp parse(const void* data, size_t size);

    int hidden() const { return hidden_; }
    int layers() const { return static_cast<int>(layers_.size()); }
    bool has_value() const { return has_value_; }

    // One observation (OBS_SIZE bytes) -> logits (MASK_SIZE floats) and, if `value` is not null,
    // the value head's output (std::logic_error if the net has none).
    void forward(const uint8_t* obs, float* logits, float* value, Scratch& scratch) const;

    // The same function with a dense first layer, multiplying every input, zeros included: the
    // plain definition, kept for tests (forward() must give exactly the same numbers).
    void forward_dense(const uint8_t* obs, float* logits, float* value, Scratch& scratch) const;

private:
    // Weights are stored transposed (in x out): output j of a layer is then a running sum over
    // its inputs k in order, b[j] + x[0] w[0][j] + x[1] w[1][j] + ..., and a block of outputs
    // can be accumulated side by side in registers. Output widths are padded with zero columns
    // to a multiple of the block size.
    struct Layer {
        int in = 0;
        std::vector<float> wt;           // in x width_
        std::vector<float> bias;         // width_
        std::vector<float> gain, shift;  // hidden_: LayerNorm's weight and bias
    };

    Mlp() = default;
    void run(const uint8_t* obs, bool sparse, float* logits, float* value, Scratch& scratch) const;

    int hidden_ = 0;
    int width_ = 0;       // hidden_ rounded up to the block size
    int head_width_ = 0;  // MASK_SIZE rounded up to the block size
    bool has_value_ = false;
    std::vector<Layer> layers_;
    std::vector<float> head_wt_;    // hidden_ x head_width_
    std::vector<float> head_bias_;  // head_width_
    std::vector<float> value_w_;    // hidden_
    float value_bias_ = 0;
};

}  // namespace catan
