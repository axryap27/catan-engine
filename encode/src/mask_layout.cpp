#include "catan/mask_layout.h"

#include <limits>
#include <stdexcept>

using namespace std;

namespace catan {

MaskLayout::MaskLayout() {
    engine_index_.resize(MASK_SIZE);
    for (int k = 0; k < MASK_SIZE; ++k) {
        engine_index_[k] = static_cast<int16_t>(k);
        index_of_[k] = static_cast<int16_t>(k);
    }
}

MaskLayout MaskLayout::from_sections(const vector<pair<string, int>>& sections) {
    MaskLayout layout;
    layout.engine_index_.clear();
    layout.index_of_.fill(-1);
    array<bool, MASK_SECTIONS.size()> seen{};
    for (const auto& [name, size] : sections) {
        int s = 0;
        while (s < static_cast<int>(MASK_SECTIONS.size()) && MASK_SECTIONS[s].name != name) ++s;
        if (s == static_cast<int>(MASK_SECTIONS.size())) {
            throw invalid_argument("mask layout: unknown section '" + name + "'");
        }
        if (seen[s]) throw invalid_argument("mask layout: section '" + name + "' twice");
        seen[s] = true;
        const MaskSection& engine = MASK_SECTIONS[s];
        if (size < 0 || size > engine.size) {
            throw invalid_argument("mask layout: section '" + name + "' has " +
                                   to_string(size) + " entries, the engine at most " +
                                   to_string(engine.size));
        }
        for (int j = 0; j < size; ++j) {
            const int k = engine.start + j;
            layout.index_of_[k] = static_cast<int16_t>(layout.engine_index_.size());
            layout.engine_index_.push_back(static_cast<int16_t>(k));
        }
    }
    layout.identity_ = layout.engine_index_.size() == static_cast<size_t>(MASK_SIZE);
    for (int i = 0; layout.identity_ && i < MASK_SIZE; ++i) {
        layout.identity_ = layout.engine_index_[i] == i;
    }
    return layout;
}

void MaskLayout::from_engine(const uint8_t* engine_mask, uint8_t* out) const {
    for (int k = 0; k < MASK_SIZE; ++k) {
        const int i = index_of_[k];
        if (i >= 0) {
            out[i] = engine_mask[k];
        } else if (engine_mask[k] != 0) {
            throw logic_error("mask layout: legal entry " + to_string(k) +
                              " of the engine's mask has no place in the network's layout");
        }
    }
}

void MaskLayout::to_engine(const float* logits, float* engine_logits) const {
    for (int k = 0; k < MASK_SIZE; ++k) {
        const int i = index_of_[k];
        engine_logits[k] = i >= 0 ? logits[i] : -numeric_limits<float>::infinity();
    }
}

void encode_graph_mask(const Decision& decision, uint8_t* out) {
    static const MaskLayout layout = [] {
        vector<pair<string, int>> sections;
        for (const MaskSection& s : GRAPH_MASK_SECTIONS) sections.emplace_back(string(s.name), s.size);
        return MaskLayout::from_sections(sections);
    }();
    MaskBuffer engine;
    encode_mask(decision, engine);
    layout.from_engine(engine.data(), out);
}

}  // namespace catan
