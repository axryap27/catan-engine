#include "catan/board.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "catan/rng.h"
#include "catan/topology.h"

using namespace std;

namespace catan {
namespace {

// Fills desert_hex, vertex_port and hexes_for_roll from hex_type, token, ports and port_type.
void finalize(Board& board) {
    board.desert_hex = NONE;
    board.vertex_port.fill(static_cast<uint8_t>(NONE));
    for (auto& hexes : board.hexes_for_roll) hexes.fill(NONE);

    for (int h = 0; h < NUM_HEXES; ++h) {
        if (board.hex_type[h] == HexType::DESERT) {
            board.desert_hex = static_cast<uint8_t>(h);
            continue;
        }
        auto& hexes = board.hexes_for_roll[board.token[h]];
        // Each number is used at most twice, so there is always a free slot.
        (hexes[0] == NONE ? hexes[0] : hexes[1]) = static_cast<uint8_t>(h);
    }

    for (int p = 0; p < NUM_PORTS; ++p) {
        const PortSlot& slot = board.ports[p];
        const auto type = static_cast<uint8_t>(board.port_type[p]);
        board.vertex_port[slot.v0] = type;
        board.vertex_port[slot.v1] = type;
    }
}

// Fisher-Yates shuffle driven by the BOARD stream; `index` advances once per draw.
template <typename T, size_t N>
void shuffle(array<T, N>& items, uint64_t seed, uint64_t& index) {
    for (size_t i = N - 1; i > 0; --i) {
        const auto j = random_below(seed, Stream::BOARD, index++, static_cast<uint32_t>(i + 1));
        swap(items[i], items[j]);
    }
}

bool is_red(uint8_t token) { return token == 6 || token == 8; }

bool has_adjacent_red(const Board& board) {
    const Topology& topo = topology();
    for (int h = 0; h < NUM_HEXES; ++h) {
        if (!is_red(board.token[h])) continue;
        for (uint8_t n : topo.hex_neighbors[h]) {
            if (n != NONE && is_red(board.token[n])) return true;
        }
    }
    return false;
}

// Writes `tokens` onto the non-desert hexes in hex-id order and 0 onto the desert.
void place_tokens(Board& board, const array<uint8_t, 18>& tokens) {
    size_t next = 0;
    for (int h = 0; h < NUM_HEXES; ++h) {
        board.token[h] = (board.hex_type[h] == HexType::DESERT) ? 0 : tokens[next++];
    }
}

}  // namespace

Board standard_board(Variant variant) {
    constexpr HexType BRICK = HexType::BRICK, LUMBER = HexType::LUMBER, WOOL = HexType::WOOL,
                      GRAIN = HexType::GRAIN, ORE = HexType::ORE, DESERT = HexType::DESERT;
    constexpr PortType ANY = PortType::GENERIC;

    Board board{};
    board.rules = rules_of(variant);
    board.ports = topology().port_slots;
    board.hex_type = {
        ORE,   WOOL,   LUMBER,                // row 0
        GRAIN, BRICK,  WOOL,   BRICK,         // row 1
        GRAIN, LUMBER, DESERT, LUMBER, ORE,   // row 2
        LUMBER, ORE,   GRAIN,  WOOL,          // row 3
        BRICK, GRAIN,  WOOL,                  // row 4
    };
    board.token = {
        10, 2, 9,
        12, 6, 4, 10,
        9, 11, 0, 3, 8,
        8, 3, 4, 5,
        5, 6, 11,
    };

    // Rulebook "Starting Map for Beginners" (5th ed., Illustration A). Slots run clockwise
    // from the top-left.
    board.port_type = {
        ANY,                 // slot 0: hex 0 NW
        PortType::GRAIN,     // slot 1: hex 1 NE
        PortType::ORE,       // slot 2: hex 6 NE
        ANY,                 // slot 3: hex 11 E
        PortType::WOOL,      // slot 4: hex 15 SE
        ANY,                 // slot 5: hex 17 SE
        ANY,                 // slot 6: hex 16 SW
        PortType::BRICK,     // slot 7: hex 12 W
        PortType::LUMBER,    // slot 8: hex 3 W
    };

    finalize(board);
    return board;
}

Board random_board(uint64_t seed, bool forbid_adjacent_red) {
    constexpr HexType BRICK = HexType::BRICK, LUMBER = HexType::LUMBER, WOOL = HexType::WOOL,
                      GRAIN = HexType::GRAIN, ORE = HexType::ORE, DESERT = HexType::DESERT;

    uint64_t index = 0;  // running position in the BOARD stream, shared by every shuffle
    Board board{};
    board.ports = topology().port_slots;

    board.hex_type = {
        LUMBER, LUMBER, LUMBER, LUMBER,
        WOOL,   WOOL,   WOOL,   WOOL,
        GRAIN,  GRAIN,  GRAIN,  GRAIN,
        BRICK,  BRICK,  BRICK,
        ORE,    ORE,    ORE,
        DESERT,
    };
    shuffle(board.hex_type, seed, index);

    array<uint8_t, 18> tokens = {2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12};
    do {
        shuffle(tokens, seed, index);
        place_tokens(board, tokens);
    } while (forbid_adjacent_red && has_adjacent_red(board));

    using P = PortType;
    board.port_type = {P::BRICK, P::LUMBER, P::WOOL, P::GRAIN, P::ORE,
                       P::GENERIC, P::GENERIC, P::GENERIC, P::GENERIC};
    shuffle(board.port_type, seed, index);

    finalize(board);
    return board;
}

Board random_board(uint64_t seed, Variant variant) {
    Board board = random_board(seed);
    board.rules = rules_of(variant);
    if (board.rules.rotate_ports) {
        // Its own stream, so the hexes, tokens and harbor types stay random_board(seed)'s.
        rotate_ports(board, static_cast<int>(random_below(seed, Stream::PORTS, 0, NUM_COAST)));
    }
    return board;
}

void rotate_ports(Board& board, int offset) {
    const Topology& topo = topology();
    for (int p = 0; p < NUM_PORTS; ++p) {
        board.ports[p] = topo.coast[(topo.port_slot_coast[p] + offset) % NUM_COAST];
    }
    finalize(board);
}

Board board_from_layout(const array<HexType, NUM_HEXES>& hex_type,
                        const array<uint8_t, NUM_HEXES>& token,
                        const array<uint8_t, NUM_PORTS>& port_edge,
                        const array<PortType, NUM_PORTS>& port_type, Variant variant) {
    Board board{};
    board.rules = rules_of(variant);
    int deserts = 0;
    array<int, 13> count{};
    for (int h = 0; h < NUM_HEXES; ++h) {
        const bool desert = hex_type[h] == HexType::DESERT;
        const uint8_t t = token[h];
        deserts += desert;
        if (hex_type[h] > HexType::DESERT) throw invalid_argument("board: no such hex type");
        if (desert ? t != 0 : t < 2 || t > 12 || t == 7) {
            throw invalid_argument("board: a token does not fit its hex");
        }
        // hexes_for_roll has two places per number.
        if (!desert && ++count[t] > 2) throw invalid_argument("board: a token is used 3 times");
    }
    if (deserts != 1) throw invalid_argument("board: needs exactly one desert");
    board.hex_type = hex_type;
    board.token = token;

    const auto& coast = topology().coast;
    VertexSet used = 0;
    for (int p = 0; p < NUM_PORTS; ++p) {
        const auto* slot = find_if(coast.begin(), coast.end(),
                                   [&](const PortSlot& s) { return s.edge == port_edge[p]; });
        if (slot == coast.end()) throw invalid_argument("board: a harbor is not on the coast");
        if (port_type[p] > PortType::GENERIC) throw invalid_argument("board: no such harbor type");
        const VertexSet ends = (VertexSet{1} << slot->v0) | (VertexSet{1} << slot->v1);
        if ((used & ends) != 0) throw invalid_argument("board: two harbors share a vertex");
        used |= ends;
        board.ports[p] = *slot;
        board.port_type[p] = port_type[p];
    }
    finalize(board);
    return board;
}

GameState initial_state(const Board& board) {
    GameState s = initial_state(board.desert_hex);
    const Rules& rules = board.rules;
    if (rules.balanced_dice) {
        BalancedDice& bd = s.pub.balanced;
        bd.left = DICE_TOTAL_COUNTS;
        bd.streak_seat = NONE;
    }
    return s;
}

}  // namespace catan
