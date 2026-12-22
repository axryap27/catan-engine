#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "catan/decision.h"
#include "catan/encode.h"

// Legal-move mask layouts other than encode.h's.
//
// encode.h's mask (MASK_SIZE = 225 entries) has one section per head: type 13, settlement 54,
// city 54, edge 72, tile 19, devcard 5, player 3, resource 5. The player section is sized for 4
// seats: it holds the seat relative to the decider, and in a 2-player game only entry 0 (the
// opponent) can ever be legal. A network for the 2-player game can therefore drop the dead
// entries: GraphNet files name their sections and sizes (graphnet.h), and the 1v1 GraphNet uses
// GRAPH_MASK_SECTIONS below, encode.h's layout with a 1-entry player section (223 entries).
//
// MaskLayout maps such a layout onto encode.h's, section by section and entry by entry (entry j
// of a section is entry j of encode.h's section of the same name). Everything that samples or
// scores moves (sample.h, search, rollouts) keeps working in encode.h's layout: a mask is
// converted into the network's layout before its forward pass, and the network's logits back
// into encode.h's layout after it, entries the network does not have becoming -infinity (never
// chosen). A mask with a legal entry the layout has no room for is an error (std::logic_error):
// it would mean the network cannot express a legal move.

namespace catan {

struct MaskSection {
    std::string_view name;
    int start = 0;
    int size = 0;
};

// encode.h's layout (ce.MASK_SECTIONS), in mask order.
inline constexpr std::array<MaskSection, 8> MASK_SECTIONS = {{
    {"type", MASK_TYPE, NUM_ACTION_TYPES},
    {"settlement", MASK_SETTLEMENT, NUM_VERTICES},
    {"city", MASK_CITY, NUM_VERTICES},
    {"edge", MASK_EDGE, NUM_EDGES},
    {"tile", MASK_TILE, NUM_HEXES},
    {"devcard", MASK_DEVCARD, NUM_DEV},
    {"player", MASK_PLAYER, 3},
    {"resource", MASK_RESOURCE, NUM_RES},
}};

// The 2-player layout of the 1v1 GraphNet (ce.GRAPH_MASK_SECTIONS): encode.h's with one player.
inline constexpr std::array<MaskSection, 8> GRAPH_MASK_SECTIONS = {{
    {"type", 0, NUM_ACTION_TYPES},
    {"settlement", 13, NUM_VERTICES},
    {"city", 67, NUM_VERTICES},
    {"edge", 121, NUM_EDGES},
    {"tile", 193, NUM_HEXES},
    {"devcard", 212, NUM_DEV},
    {"player", 217, 1},
    {"resource", 218, NUM_RES},
}};
inline constexpr int GRAPH_MASK_SIZE = 223;

class MaskLayout {
public:
    // encode.h's own layout (the identity map).
    MaskLayout();

    // A layout given as (name, size) sections in mask order. std::invalid_argument for a name
    // that is not one of encode.h's sections, a duplicate, or a size above encode.h's for it.
    // Sections encode.h has and the layout lacks are allowed (their entries map nowhere).
    static MaskLayout from_sections(const std::vector<std::pair<std::string, int>>& sections);

    int size() const { return static_cast<int>(engine_index_.size()); }
    bool identity() const { return identity_; }
    // encode.h's index of entry i of this layout.
    int engine_index(int i) const { return engine_index_[i]; }
    // This layout's index of encode.h's entry k, or -1 if it has none.
    int index_of(int k) const { return index_of_[k]; }

    // An encode.h mask (MASK_SIZE bytes) in this layout (size() bytes). std::logic_error if a
    // legal entry has no place here.
    void from_engine(const uint8_t* engine_mask, uint8_t* out) const;
    // Logits in this layout (size() floats) as encode.h's layout (MASK_SIZE floats); entries
    // this layout lacks are -infinity.
    void to_engine(const float* logits, float* engine_logits) const;

private:
    std::vector<int16_t> engine_index_;
    std::array<int16_t, MASK_SIZE> index_of_{};
    bool identity_ = true;
};

// The legal-move mask of `decision` in GRAPH_MASK_SECTIONS' layout (GRAPH_MASK_SIZE bytes,
// every byte written): encode_mask's, without player entries 1 and 2. std::logic_error if one
// of them is legal (never in a 2-player game).
void encode_graph_mask(const Decision& decision, uint8_t* out);

}  // namespace catan
