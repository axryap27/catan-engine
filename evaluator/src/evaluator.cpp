#include "catan/evaluator.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "catan/encode.h"
#include "catan/graph_encode.h"

using namespace std;

namespace catan {

void PositionEvaluator::evaluate(const EvalPosition* positions, int n, const uint8_t* masks,
                                 float* logits, float* win_prob, EvalScratch& scratch) const {
    // Inputs are uint8 or float32 rows; vector storage is aligned for either, and a float
    // input's bytes are a multiple of 4.
    const size_t bytes = input_bytes();
    scratch.inputs.resize(bytes * static_cast<size_t>(n));
    uint8_t* base = scratch.inputs.data();
    for (int i = 0; i < n; ++i) encode_input(positions[i], base + bytes * i);
    forward(base, n, masks, logits, win_prob, scratch);
}

size_t ObsEvaluator::input_bytes() const { return OBS_SIZE; }

void ObsEvaluator::encode_input(const EvalPosition& p, void* input) const {
    Observation obs;
    encode(*p.board, *p.state, *p.belief, p.seat, obs);
    copy(obs.begin(), obs.end(), static_cast<uint8_t*>(input));
}

void ObsEvaluator::forward(const void* inputs, int n, const uint8_t*, float* logits,
                           float* win_prob, EvalScratch& scratch) const {
    if (win_prob && !net_.has_value()) {
        throw logic_error("ObsEvaluator: the net has no value head");
    }
    const auto* obs = static_cast<const uint8_t*>(inputs);
    for (int i = 0; i < n; ++i) {
        float v = 0;
        net_.forward(obs + static_cast<size_t>(i) * OBS_SIZE,
                     logits + static_cast<size_t>(i) * MASK_SIZE, win_prob ? &v : nullptr,
                     scratch.net);
        if (win_prob) win_prob[i] = clamp(v, 0.0f, 1.0f);
    }
}

GraphEvaluator::GraphEvaluator(const GraphNet& net, bool accept_v1)
    : net_(net), v1_(accept_v1 && net.config().feature_version == 1) {
    const GraphNetConfig& c = net.config();
    if (!v1_ && c.feature_version != 0 && c.feature_version != GRAPH_FEATURE_VERSION) {
        throw invalid_argument("GraphEvaluator: the net was trained on graph features version " +
                               to_string(c.feature_version) + ", the encoder writes version " +
                               to_string(GRAPH_FEATURE_VERSION) +
                               " (tools/convert_graph_v1.py converts version 1 nets)");
    }
    const int global = v1_ ? GRAPH_V1_GLOBAL_FEATURES : GRAPH_GLOBAL_FEATURES;
    if (c.corner_features != GRAPH_CORNER_FEATURES || c.edge_features != GRAPH_EDGE_FEATURES ||
        c.tile_features != GRAPH_TILE_FEATURES || c.global_features != global) {
        throw invalid_argument(
            "GraphEvaluator: the net reads " + to_string(c.corner_features) + "/" +
            to_string(c.edge_features) + "/" + to_string(c.tile_features) + "/" +
            to_string(c.global_features) + " features, version " +
            to_string(v1_ ? 1 : GRAPH_FEATURE_VERSION) + " of the graph encoder has " +
            to_string(GRAPH_CORNER_FEATURES) + "/" + to_string(GRAPH_EDGE_FEATURES) + "/" +
            to_string(GRAPH_TILE_FEATURES) + "/" + to_string(global));
    }
    vector<pair<string, int>> sections;
    for (const auto& s : c.sections) sections.emplace_back(s.name, s.size);
    layout_ = MaskLayout::from_sections(sections);
}

size_t GraphEvaluator::input_bytes() const {
    return sizeof(float) * (v1_ ? GRAPH_V1_INPUT_SIZE : GRAPH_INPUT_SIZE);
}

void GraphEvaluator::encode_input(const EvalPosition& p, void* input) const {
    if (v1_) {
        array<float, GRAPH_INPUT_SIZE> x;
        encode_graph(*p.board, *p.state, *p.belief, p.seat, x.data());
        graph_features_v1(x.data(), static_cast<float*>(input));
        return;
    }
    encode_graph(*p.board, *p.state, *p.belief, p.seat, static_cast<float*>(input));
}

void GraphEvaluator::forward(const void* inputs, int n, const uint8_t* masks, float* logits,
                             float* win_prob, EvalScratch& scratch) const {
    const int m = layout_.size();
    const uint8_t* net_masks = nullptr;
    if (masks) {
        scratch.masks.resize(static_cast<size_t>(n) * m);
        for (int i = 0; i < n; ++i) {
            layout_.from_engine(masks + static_cast<size_t>(i) * MASK_SIZE,
                                scratch.masks.data() + static_cast<size_t>(i) * m);
        }
        net_masks = scratch.masks.data();
    }
    scratch.logits.resize(static_cast<size_t>(n) * m);
    scratch.values.resize(n);
    net_.forward(static_cast<const float*>(inputs), n, scratch.logits.data(),
                 scratch.values.data(), scratch.net, net_masks);
    for (int i = 0; i < n; ++i) {
        layout_.to_engine(scratch.logits.data() + static_cast<size_t>(i) * m,
                          logits + static_cast<size_t>(i) * MASK_SIZE);
        if (win_prob) win_prob[i] = GraphNet::win_probability(scratch.values[i]);
    }
}

}  // namespace catan
