#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "catan/belief.h"
#include "catan/board.h"
#include "catan/graphnet.h"
#include "catan/mask_layout.h"
#include "catan/network.h"
#include "catan/state.h"

// What search and self-play need from a network, whatever its architecture and encoder: a
// position (board, state, belief, seat) in; the seat's move logits in encode.h's mask layout and
// its chance of winning out. One interface for both encoders and every network:
//
//   ObsEvaluator    encode() (encode.h's uint8 observation) + Network::forward: the MLP
//                   (mlp.h) and the tiles network (tilenet.h). The value is the value head's
//                   output clamped to [0, 1], as search has always read it.
//   GraphEvaluator  encode_graph() (graph_encode.h's floats) + GraphNet::forward: the board-graph
//                   network. Its logits come in the net's own mask layout (a 1v1 net may drop
//                   the player entries a 2-player game never uses) and are mapped to encode.h's,
//                   absent entries -infinity; its value is sigmoid(value logit) = P(win).
//
// The evaluation is split in two so a caller can batch and record: encode_input() writes one
// position's network input (input_bytes() bytes: what a rollout records for training), and
// forward() runs n of them at once. evaluate() does both.
//
// Hidden information: encode_input reads only what `seat` may know (the encoders' contract:
// public state, the seat's own cards, the seat's belief row), so a caller may pass the true
// state.
//
// Thread safety: every method is const; each thread needs its own EvalScratch. The network
// must outlive the evaluator.

namespace catan {

struct EvalPosition {
    const Board* board = nullptr;
    const GameState* state = nullptr;
    const BeliefState* belief = nullptr;
    uint8_t seat = 0;  // whose view
};

// Working memory of one thread's evaluations (contents between calls mean nothing).
struct EvalScratch {
    Network::Scratch net;
    std::vector<uint8_t> inputs;  // evaluate()'s encoded inputs
    std::vector<uint8_t> masks;   // masks in a network's layout
    std::vector<float> logits;    // logits in a network's layout
    std::vector<float> values;
};

enum class InputKind : uint8_t {
    OBSERVATION,  // uint8, OBS_SIZE per position (encode.h)
    GRAPH,        // float32, GRAPH_INPUT_SIZE per position (graph_encode.h)
};

class PositionEvaluator {
public:
    virtual ~PositionEvaluator() = default;

    virtual bool has_value() const = 0;
    virtual InputKind input_kind() const = 0;
    // Bytes of one position's input.
    virtual size_t input_bytes() const = 0;
    // The network's own mask layout (encode.h's for the observation networks).
    virtual const MaskLayout& mask_layout() const = 0;

    // Writes the network input of `p` (input_bytes() bytes) into `input`.
    virtual void encode_input(const EvalPosition& p, void* input) const = 0;

    // n inputs (n x input_bytes(), as encode_input wrote them) -> logits (n x MASK_SIZE, in
    // encode.h's layout) and, if win_prob is not null, P(win) of each position's seat in [0, 1]
    // (std::logic_error without a value head). masks: null, or n x MASK_SIZE bytes of
    // encode_mask(): then a network may skip work for illegal entries, whose logits are left
    // unspecified (GraphNet: -infinity); legal entries are as without a mask.
    virtual void forward(const void* inputs, int n, const uint8_t* masks, float* logits,
                         float* win_prob, EvalScratch& scratch) const = 0;

    // encode_input for each position, then forward.
    void evaluate(const EvalPosition* positions, int n, const uint8_t* masks, float* logits,
                  float* win_prob, EvalScratch& scratch) const;
};

// encode() + a Network (MLP or TileNet).
class ObsEvaluator final : public PositionEvaluator {
public:
    explicit ObsEvaluator(const Network& net) : net_(net) {}
    bool has_value() const override { return net_.has_value(); }
    InputKind input_kind() const override { return InputKind::OBSERVATION; }
    size_t input_bytes() const override;
    const MaskLayout& mask_layout() const override { return layout_; }
    void encode_input(const EvalPosition& p, void* input) const override;
    void forward(const void* inputs, int n, const uint8_t* masks, float* logits,
                 float* win_prob, EvalScratch& scratch) const override;
    const Network& network() const { return net_; }

private:
    const Network& net_;
    MaskLayout layout_;
};

// encode_graph() + a GraphNet. The constructor checks that the net reads this encoder's
// features: std::invalid_argument for other feature widths, a feature_version other than 0
// (unset) and GRAPH_FEATURE_VERSION, or mask sections MaskLayout cannot map. With accept_v1 a net
// whose feature_version is 1 is accepted too and reads graph_features_v1 of every position.
class GraphEvaluator final : public PositionEvaluator {
public:
    explicit GraphEvaluator(const GraphNet& net, bool accept_v1 = false);
    bool has_value() const override { return true; }
    InputKind input_kind() const override { return InputKind::GRAPH; }
    size_t input_bytes() const override;
    const MaskLayout& mask_layout() const override { return layout_; }
    void encode_input(const EvalPosition& p, void* input) const override;
    void forward(const void* inputs, int n, const uint8_t* masks, float* logits,
                 float* win_prob, EvalScratch& scratch) const override;
    const GraphNet& network() const { return net_; }

private:
    const GraphNet& net_;
    bool v1_;  // the net reads version 1 features
    MaskLayout layout_;
};

}  // namespace catan
