#pragma once
#include <cstdint>
#include <string_view>

#include "catan/types.h"

// Rules variants. A variant is chosen per game and fixed for its whole life, so it is carried by
// the Board (shared, never copied by search) rather than by GameState. Rules is the variant's
// table of knobs; the engine reads only the table, never the enum, so a test can build a Board
// with any combination.
//
//   STANDARD  the 4-player base game (5th edition rules, see DESIGN.MD). The default.
//   DCOG_1V1  the two-player ruleset of the catan.dcog.com ranked ladder (colonist.io ranked
//             1v1): 15 VP, discard above 9 cards, friendly robber below 3 public VP, balanced
//             dice, no trading back a resource bought from the bank this turn, setup order
//             0 1 1 0, the harbor frame rotated along the coast, and an action cap instead of a
//             turn cap. notes/dcog-rules.md lists every difference with its evidence.
//
// NUM_PLAYERS (types.h) is the seat capacity: state arrays always have 4 seats, and seats at or
// above num_players stay empty (no pieces, cards or turns) for the whole game.

namespace catan {

enum class Variant : uint8_t { STANDARD, DCOG_1V1 };
inline constexpr int NUM_VARIANTS = 2;

struct Rules {
    Variant variant = Variant::STANDARD;
    uint8_t num_players = 4;        // seats 0..num_players-1 play
    uint8_t vp_to_win = 10;         // public VP + VP cards, on one's own turn
    uint8_t discard_threshold = 7;  // a 7 makes hands larger than this discard half
    // Friendly robber: the robber may not be moved onto a hex touching a building of a player
    // whose public VP is below this, nor rob such a player (if every hex is excluded, any hex
    // but the robber's own is allowed). 0 turns it off.
    uint8_t friendly_robber_vp = 0;
    bool balanced_dice = false;  // dice from PublicState::balanced instead of 2d6
    bool no_trade_back = false;  // a resource received from the bank may not be given to it
                                 // in a bank trade the same turn (PublicState::traded_for)
    bool rotate_ports = false;   // random_board turns the harbor frame along the coast
    uint16_t turn_cap = 1000;    // the game ends with no winner when turn reaches it; 0: none
    uint16_t action_cap = 0;     // the game ends with no winner after this many actions,
                                 // counted as the dcog engine counts them; 0: none
};

constexpr Rules rules_of(Variant variant) {
    Rules r;
    r.variant = variant;
    if (variant == Variant::DCOG_1V1) {
        r.num_players = 2;
        r.vp_to_win = 15;
        r.discard_threshold = 9;
        r.friendly_robber_vp = 3;
        r.balanced_dice = true;
        r.no_trade_back = true;
        r.rotate_ports = true;
        r.turn_cap = 0;
        r.action_cap = 3000;
    }
    return r;
}

inline constexpr Rules STANDARD_RULES = rules_of(Variant::STANDARD);

// "standard" and "dcog1v1": the names used by tools, the Python module and test output.
constexpr const char* variant_name(Variant variant) {
    return variant == Variant::DCOG_1V1 ? "dcog1v1" : "standard";
}

// Inverse of variant_name; false (and `out` untouched) for an unknown name.
constexpr bool parse_variant(std::string_view name, Variant& out) {
    for (int i = 0; i < NUM_VARIANTS; ++i) {
        const auto v = static_cast<Variant>(i);
        if (name == variant_name(v)) {
            out = v;
            return true;
        }
    }
    return false;
}

}  // namespace catan
