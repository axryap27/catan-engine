#pragma once
#include <array>
#include <cstdint>

#include "catan/state.h"
#include "catan/topology.h"
#include "catan/types.h"
#include "catan/variant.h"

// The immutable per-game layout: which resource sits on each hex, its dice token, where each
// harbor sits and of which type, and the rules the game is played by. It is NOT part of
// GameState (search copies GameState constantly); one Board is shared by every state of a game.
//
// Hex ids and port slots follow the numbering documented in topology.h. Harbors sit on the
// printed frame's slots (topology().port_slots) unless the rules rotate the frame.

namespace catan {

struct Board {
    std::array<HexType, NUM_HEXES> hex_type;
    std::array<uint8_t, NUM_HEXES> token;       // dice number 2..12, 0 on the desert
    std::array<PortType, NUM_PORTS> port_type;  // harbor i is port_type[i] at ports[i]
    std::array<PortSlot, NUM_PORTS> ports;      // harbor positions; topology().port_slots
                                                // unless rotated (Rules::rotate_ports)
    uint8_t desert_hex;
    Rules rules;

    // Derived lookups, filled when a board is built; never edited directly.
    std::array<uint8_t, NUM_VERTICES> vertex_port;          // PortType as uint8_t, NONE if no harbor
    std::array<std::array<uint8_t, 2>, 13> hexes_for_roll;  // hexes producing on roll r, NONE-padded
};

// The official beginner layout, played by `variant`'s rules (harbors never rotated).
Board standard_board(Variant variant = Variant::STANDARD);

// A random legal layout under the standard rules, fully determined by `seed`. With
// forbid_adjacent_red, no two neighboring hexes both carry a 6 or an 8.
Board random_board(uint64_t seed, bool forbid_adjacent_red = true);

// A random layout for `variant`: random_board(seed) (same hexes, tokens and harbor types for
// the same seed), then, if the rules rotate the frame, every harbor moved the same uniformly
// drawn 0..29 positions along topology().coast.
Board random_board(uint64_t seed, Variant variant);

// Moves every harbor `offset` positions clockwise along the coast from the printed frame and
// refreshes the derived lookups. offset 0 is the printed frame.
void rotate_ports(Board& board, int offset);

// A given layout, e.g. of a game played elsewhere: hex types, tokens (0 on the desert), and harbor i
// of port_type[i] on coastal edge port_edge[i]. std::invalid_argument unless it has one desert, a
// token of 2..12 but 7 on every other hex, none more than twice, and harbors that share no vertex.
Board board_from_layout(const std::array<HexType, NUM_HEXES>& hex_type,
                        const std::array<uint8_t, NUM_HEXES>& token,
                        const std::array<uint8_t, NUM_PORTS>& port_edge,
                        const std::array<PortType, NUM_PORTS>& port_type, Variant variant);

// Fresh game on this board under its rules (the robber starts on the desert).
GameState initial_state(const Board& board);

}  // namespace catan
