#pragma once
#include <array>
#include <cstdint>

#include "catan/belief.h"
#include "catan/board.h"
#include "catan/decision.h"
#include "catan/encode.h"
#include "catan/state.h"

// The board-graph encoder: a state, from one player's point of view, as the float feature
// tensors of the GraphNet (train/catan_rl/graphnet.py, infer/include/catan/graphnet.h):
//
//     corners [54][GRAPH_CORNER_FEATURES]  edges [72][GRAPH_EDGE_FEATURES]
//     tiles   [19][GRAPH_TILE_FEATURES]    global [GRAPH_GLOBAL_FEATURES]
//
// one flat array of GRAPH_INPUT_SIZE floats in that order (GraphNet.split_flat's). Entity ids are
// topology.h's. Two-player games only (the dcog 1v1 ladder, Variant::DCOG_1V1): every feature is
// from the observer's view, "me" (the observer) and "op" (the other seat). encode_graph throws
// std::invalid_argument for a board whose rules do not have exactly 2 players.
//
// Hidden information. Like encode(), the encoder reads the board, the public state, the
// observer's own cards (a PrivateView) and the observer's belief row, nothing else:
//   * the opponent's resource hand is written exactly, from the belief (hand[me][op].known). In
//     a 2-player game without player trades every card that enters or leaves a hand is public
//     (production, bank trades, building, discards, Monopoly's count, Year of Plenty) or moves
//     between the two players (a steal, whose card both of them see), so the belief never holds
//     an unknown card (belief: no observer outside a steal); test_graph_encode checks it on
//     random games;
//   * the opponent's development cards are only counted (dev_count, public), and their types
//     estimated from public facts (GG_OP_DEV_EXP...: hypergeometric over the cards the observer
//     has not seen, given that the opponent has not already won);
//   * the deck order is never read.
// So encode_graph(resample_hidden(s, belief, me), me) == encode_graph(s, me) exactly.
//
// Scale: counts are divided by a typical maximum (stated per feature, e.g. "/10") so that values
// sit in about [0, 2]; flags are 0/1; one-hot groups have exactly one entry set unless noted
// "or none"; probabilities are in [0, 1]. Layout or meaning changes bump GRAPH_FEATURE_VERSION,
// which a GraphNet weights file records (GraphNetConfig::feature_version).
//
// Terms used below:
//   open        a vertex free under the distance rule (unoccupied, no occupied neighbor)
//   dist_p(v)   roads player p still has to build to reach v: 0 on p's buildings and on
//               unoccupied vertices touching p's roads; otherwise the fewest empty edges from
//               such a vertex, never through an opponent's building or along any road; none
//               (4+) if unreachable
//   settle_ok   p could build a settlement at v now, cards and pieces aside: v open and (setup,
//               or dist_p(v) == 0)
//   pips        dice combinations out of 36 that roll a token (2, 12: 1; 6, 8: 5)
//   level       a settlement counts 1, a city 2
//   next roll   the roll after now: the current player's while they have not rolled this
//               turn, else the next seat's (rules.h next_roller); seat 0's during the setup,
//               which ends with seat 0 to roll; its distribution is
//               dice_distribution(board, pub, roller) (balanced dice: depends on who rolls)
//   road length longest trail of a player's roads, an opponent's building blocking passage (the
//               rules' longest road); "gain" and "cut" are exact recomputations

namespace catan {

// Version 2 (from 1): setup_step is 8 wide (version 1 gave it 4 columns, so steps 4..7 landed in
// exchange_give[0..3]); i_roll_next is seat 0's during the setup (version 1: the placer's);
// vp_gain_me/op and played_me/op were added at the end. graph_features_v1 below turns version 2
// features into version 1's; train/catan_rl/graph_versions.py converts networks and data.
inline constexpr uint32_t GRAPH_FEATURE_VERSION = 2;

// ---- corner [54][GRAPH_CORNER_FEATURES] ------------------------------------------------------
inline constexpr int GC_BUILDING = 0;     // 4: my settlement, my city, op settlement, op city
inline constexpr int GC_OPEN = 4;         // open (distance rule)
inline constexpr int GC_ROAD = 5;         // 2: touches my road, op's road
inline constexpr int GC_PORT = 7;         // 6: harbor PortType one-hot or none (5 x 2:1, 3:1)
inline constexpr int GC_PIPS = 13;        // 5: pips of adjacent tiles per resource, /10
inline constexpr int GC_PIPS_TOTAL = 18;  // all adjacent pips, /15
inline constexpr int GC_ROBBER = 19;      // the robber is on an adjacent tile
inline constexpr int GC_SETTLE_OK = 20;   // 2: settle_ok me, op
inline constexpr int GC_DIST_ME = 22;     // 5: one-hot dist_me 0, 1, 2, 3, 4+ or unreachable
inline constexpr int GC_DIST_OP = 27;     // 5: the same for op
inline constexpr int GC_PIPS_LIVE = 32;   // adjacent pips without the robber's tile, /15
inline constexpr int GC_LAND = 33;        // adjacent land tiles (desert included), /3
inline constexpr int GC_KINDS = 34;       // distinct adjacent resources, /3
inline constexpr int GC_PAY_NEXT = 35;    // P(the next roll pays a building here)
inline constexpr int GC_CUT_OP = 36;      // op's road length lost if I settle here, /5 (0 unless
                                          //   settle_ok me)
inline constexpr int GC_CUT_ME = 37;      // my road length lost if op settles here, /5
inline constexpr int GRAPH_CORNER_FEATURES = 38;

// ---- edge [72][GRAPH_EDGE_FEATURES] -----------------------------------------------------------
inline constexpr int GE_ROAD = 0;       // 2: my road, op's road
inline constexpr int GE_BUILDABLE = 2;  // 2: me, op could build a road here now, cards and pieces
                                        //   aside (empty, and an end is the player's building or
                                        //   an unoccupied vertex touching their road)
inline constexpr int GE_GAIN = 4;       // 2: my, op's road-length gain from a road here, /5 (0
                                        //   unless buildable by that player)
inline constexpr int GE_COASTAL = 6;    // borders the sea
inline constexpr int GE_HARBOR = 7;     // a harbor's edge
inline constexpr int GRAPH_EDGE_FEATURES = 8;

// ---- tile [19][GRAPH_TILE_FEATURES] -----------------------------------------------------------
inline constexpr int GT_TYPE = 0;       // 6: HexType one-hot (5 resources, desert)
inline constexpr int GT_PIPS = 6;       // /5
inline constexpr int GT_TOKEN = 7;      // 10: token one-hot (TOKEN_VALUES order) or none
inline constexpr int GT_ROBBER = 17;    // the robber is here
inline constexpr int GT_LEVEL = 18;     // 2: building levels on its corners, me, op, /4
inline constexpr int GT_PROD = 20;      // 2: pips x levels (what the robber here would block)
                                        //   me, op, /10; 0 on the desert
inline constexpr int GT_ROBBER_OK = 22; // a robber move could put it here now (not its tile;
                                        //   the friendly robber's rule)
inline constexpr int GT_STEAL_OP = 23;  // my robber here could rob op (op builds here, holds
                                        //   cards, is not protected)
inline constexpr int GT_STEAL_ME = 24;  // op's robber here could rob me
inline constexpr int GT_OPEN = 25;      // open corners, /3
inline constexpr int GT_P_ME = 26;      // P(my next roll is this token)
inline constexpr int GT_P_OP = 27;      // P(op's next roll is this token)
inline constexpr int GRAPH_TILE_FEATURES = 28;

// ---- global [GRAPH_GLOBAL_FEATURES] -----------------------------------------------------------
inline constexpr int GG_PHASE = 0;                            // 11: Phase one-hot
inline constexpr int GG_HAND_ME = GG_PHASE + 11;              // 5: per resource, /10
inline constexpr int GG_HAND_SIZE_ME = GG_HAND_ME + 5;        // /20
inline constexpr int GG_HAND_OP = GG_HAND_SIZE_ME + 1;        // 5: exact (see above), /10
inline constexpr int GG_HAND_SIZE_OP = GG_HAND_OP + 5;        // /20
inline constexpr int GG_DEV_ME = GG_HAND_SIZE_OP + 1;         // 5: my dev cards bought before
                                                              //   this turn, per DevCard, /5
inline constexpr int GG_DEV_NEW_ME = GG_DEV_ME + 5;           // 5: bought this turn, /5
inline constexpr int GG_DEV_OP = GG_DEV_NEW_ME + 5;           // op's dev cards (count), /5
inline constexpr int GG_DEV_NEW_OP = GG_DEV_OP + 1;           // of which bought this turn, /5
inline constexpr int GG_DEV_PLAYED = GG_DEV_NEW_OP + 1;       // 5: played by both, per DevCard, /5
inline constexpr int GG_KNIGHTS = GG_DEV_PLAYED + 5;          // 2: knights played me, op, /5
inline constexpr int GG_DECK = GG_KNIGHTS + 2;                // dev cards left, /25
inline constexpr int GG_BANK = GG_DECK + 1;                   // 5: /19
inline constexpr int GG_VP = GG_BANK + 5;                     // 4: my true VP, my public VP, op
                                                              //   public VP, VP I still need; /15
inline constexpr int GG_AWARDS = GG_VP + 4;                   // 4: longest road me, op; largest
                                                              //   army me, op
inline constexpr int GG_ROAD_LEN = GG_AWARDS + 4;             // 2: me, op, /15
inline constexpr int GG_PIECES_ME = GG_ROAD_LEN + 2;          // 3: roads /15, settlements /5,
                                                              //   cities /4 left
inline constexpr int GG_PIECES_OP = GG_PIECES_ME + 3;         // 3
inline constexpr int GG_RATIO_ME = GG_PIECES_OP + 3;          // 5: (4 - bank rate) / 2 per resource
inline constexpr int GG_RATIO_OP = GG_RATIO_ME + 5;           // 5
inline constexpr int GG_TURN = GG_RATIO_OP + 5;               // turn / 200
inline constexpr int GG_ACTIONS = GG_TURN + 1;                // actions / action_cap (0: no cap)
inline constexpr int GG_PLAYED_DEV = GG_ACTIONS + 1;          // a dev card was played this turn
inline constexpr int GG_FREE_ROADS = GG_PLAYED_DEV + 1;       // /2
inline constexpr int GG_YOP = GG_FREE_ROADS + 1;              // Year of Plenty picks left, /2
inline constexpr int GG_DISCARD = GG_YOP + 1;                 // 2: cards owed after a 7, me, op, /10
inline constexpr int GG_OVER_LIMIT = GG_DISCARD + 2;          // 2: a 7 now would make me, op discard
inline constexpr int GG_MY_TURN = GG_OVER_LIMIT + 2;          // I am the current player
inline constexpr int GG_FIRST = GG_MY_TURN + 1;               // I am seat 0 (placed and rolled first)
inline constexpr int GG_ROLLED = GG_FIRST + 1;                // the current player has rolled
inline constexpr int GG_I_ROLL_NEXT = GG_ROLLED + 1;          // the next roll is mine
inline constexpr int GG_LAST_ROLL = GG_I_ROLL_NEXT + 1;       // 11: this turn's roll 2..12 or none
inline constexpr int GG_ROLL_ME = GG_LAST_ROLL + 11;          // 11: P(total 2..12) on my next roll
inline constexpr int GG_ROLL_OP = GG_ROLL_ME + 11;            // 11: on op's next roll
inline constexpr int GG_PROTECTED = GG_ROLL_OP + 11;          // 2: friendly robber protects me, op
inline constexpr int GG_SETUP_STEP = GG_PROTECTED + 2;        // 8: setup step one-hot or none
                                                              //   (settlement, road, ... in the
                                                              //   order 0 0 1 1 1 1 0 0)
inline constexpr int GG_EXCHANGE_GIVE = GG_SETUP_STEP + 8;    // 5: EXCHANGE_RECV: resource given
inline constexpr int GG_DISCARD_FLOOR = GG_EXCHANGE_GIVE + 5; // 5: DISCARD: lowest resource
                                                              //   still allowed, one-hot or none
inline constexpr int GG_TRADED_FOR = GG_DISCARD_FLOOR + 5;    // 5: received from the bank this
                                                              //   turn (no trading it back)
inline constexpr int GG_PROD_ME = GG_TRADED_FOR + 5;          // 5: pips x levels per resource,
                                                              //   robber's tile excluded, /20
inline constexpr int GG_PROD_OP = GG_PROD_ME + 5;             // 5
inline constexpr int GG_PROD_RAW_ME = GG_PROD_OP + 5;         // 5: robber's tile included
inline constexpr int GG_PROD_RAW_OP = GG_PROD_RAW_ME + 5;     // 5
inline constexpr int GG_SPOT_ME = GG_PROD_RAW_OP + 5;         // 3: best open vertex's pips /15
                                                              //   within dist_me 0, 1, 2 (setup: any)
inline constexpr int GG_SPOTS_ME = GG_SPOT_ME + 3;            // 3: open vertices within 0, 1, 2,
                                                              //   /10, at most 1
inline constexpr int GG_SPOT_OP = GG_SPOTS_ME + 3;            // 3
inline constexpr int GG_SPOTS_OP = GG_SPOT_OP + 3;            // 3
// Builds in order road, settlement, city, dev card; "short" is divided by the cost's cards
// (2, 4, 5, 3).
inline constexpr int GG_SHORT_ME = GG_SPOTS_OP + 3;           // 4: cards I lack
inline constexpr int GG_SHORT_TRADE_ME = GG_SHORT_ME + 4;     // 4: still lacking after bank
                                                              //   trades of my surplus at my rates
inline constexpr int GG_ETA_ME = GG_SHORT_TRADE_ME + 4;       // 4: rolls until affordable at my
                                                              //   expected production (live pips
                                                              //   / 36 per roll), trades allowed,
                                                              //   /20, at most 1
inline constexpr int GG_SHORT_OP = GG_ETA_ME + 4;             // 4
inline constexpr int GG_SHORT_TRADE_OP = GG_SHORT_OP + 4;     // 4
inline constexpr int GG_ETA_OP = GG_SHORT_TRADE_OP + 4;       // 4
inline constexpr int GG_ARMY_NEED = GG_ETA_OP + 4;            // 2: knights me, op still need for
                                                              //   largest army (0 if held), /5
inline constexpr int GG_ROAD_NEED = GG_ARMY_NEED + 2;         // 2: road length me, op still need
                                                              //   for longest road (0 if held), /10
// Balanced dice (all zero without them).
inline constexpr int GG_DICE_LEFT = GG_ROAD_NEED + 2;         // 11: cards per total left, /6
inline constexpr int GG_DICE_RECENT = GG_DICE_LEFT + 11;      // 11: times per total in the last
                                                              //   5 rolls, /3
inline constexpr int GG_DICE_CARDS = GG_DICE_RECENT + 11;     // cards left, /36
inline constexpr int GG_STREAK = GG_DICE_CARDS + 1;           // 2: 7 streak me, op, /3
inline constexpr int GG_SEVENS = GG_STREAK + 2;               // 2: 7s rolled me, op, /10
// Belief about op's hidden development cards: x = op's VP cards, hypergeometric from the cards
// I have not seen (deck composition - my cards - every played card), restricted to x below
// vp_to_win - max(op public VP, op VP at their last turn end while it is not their turn).
inline constexpr int GG_OP_DEV_EXP = GG_SEVENS + 2;           // 5: E[op's cards per DevCard], /5
inline constexpr int GG_DRAW_ODDS = GG_OP_DEV_EXP + 5;        // 5: P(my next draw is each DevCard)
inline constexpr int GG_OP_VP_EXP = GG_DRAW_ODDS + 5;         // E[op true VP], /15
inline constexpr int GG_OP_VP_CARD = GG_OP_VP_EXP + 1;        // P(op holds a VP card)
inline constexpr int GG_OP_NEAR = GG_OP_VP_CARD + 1;          // 2: P(op true VP >= vp_to_win - 1),
                                                              //   P(>= vp_to_win - 2)
// The most VP a player could gain now from the hand, bank trades included, /5: cities, up to two
// settlements on spots their network touches, one more needing one road, longest road by one
// road, all paid for together, plus 2 x P(they can play a knight now) if it would take largest
// army (mine: known; op's: P(op holds one) under the belief above). 0 in the setup and at the end.
inline constexpr int GG_VP_GAIN_ME = GG_OP_NEAR + 2;
inline constexpr int GG_VP_GAIN_OP = GG_VP_GAIN_ME + 1;
inline constexpr int GG_PLAYED_ME = GG_VP_GAIN_OP + 1;        // 3: Road Building, Year of Plenty,
                                                              //   Monopoly cards I played, /5
                                                              //   (knights: GG_KNIGHTS)
inline constexpr int GG_PLAYED_OP = GG_PLAYED_ME + 3;         // 3: op played
inline constexpr int GRAPH_GLOBAL_FEATURES = GG_PLAYED_OP + 3;
static_assert(GRAPH_GLOBAL_FEATURES == 254);

inline constexpr int GRAPH_CORNERS_AT = 0;
inline constexpr int GRAPH_EDGES_AT = GRAPH_CORNERS_AT + NUM_VERTICES * GRAPH_CORNER_FEATURES;
inline constexpr int GRAPH_TILES_AT = GRAPH_EDGES_AT + NUM_EDGES * GRAPH_EDGE_FEATURES;
inline constexpr int GRAPH_GLOBAL_AT = GRAPH_TILES_AT + NUM_HEXES * GRAPH_TILE_FEATURES;
inline constexpr int GRAPH_INPUT_SIZE = GRAPH_GLOBAL_AT + GRAPH_GLOBAL_FEATURES;
static_assert(GRAPH_INPUT_SIZE == 3414);

// A named group of features within one entity's row (or the global row), for Python and tests.
struct GraphFeatureGroup {
    const char* name;
    uint16_t offset;
    uint16_t width;
};
inline constexpr GraphFeatureGroup GRAPH_CORNER_GROUPS[] = {
    {"building", GC_BUILDING, 4}, {"open", GC_OPEN, 1}, {"road", GC_ROAD, 2},
    {"port", GC_PORT, 6}, {"pips", GC_PIPS, 5}, {"pips_total", GC_PIPS_TOTAL, 1},
    {"robber", GC_ROBBER, 1}, {"settle_ok", GC_SETTLE_OK, 2}, {"dist_me", GC_DIST_ME, 5},
    {"dist_op", GC_DIST_OP, 5}, {"pips_live", GC_PIPS_LIVE, 1}, {"land", GC_LAND, 1},
    {"kinds", GC_KINDS, 1}, {"pay_next", GC_PAY_NEXT, 1}, {"cut_op", GC_CUT_OP, 1},
    {"cut_me", GC_CUT_ME, 1},
};
inline constexpr GraphFeatureGroup GRAPH_EDGE_GROUPS[] = {
    {"road", GE_ROAD, 2}, {"buildable", GE_BUILDABLE, 2}, {"gain", GE_GAIN, 2},
    {"coastal", GE_COASTAL, 1}, {"harbor", GE_HARBOR, 1},
};
inline constexpr GraphFeatureGroup GRAPH_TILE_GROUPS[] = {
    {"type", GT_TYPE, 6}, {"pips", GT_PIPS, 1}, {"token", GT_TOKEN, 10},
    {"robber", GT_ROBBER, 1}, {"level", GT_LEVEL, 2}, {"prod", GT_PROD, 2},
    {"robber_ok", GT_ROBBER_OK, 1}, {"steal_op", GT_STEAL_OP, 1}, {"steal_me", GT_STEAL_ME, 1},
    {"open", GT_OPEN, 1}, {"p_me", GT_P_ME, 1}, {"p_op", GT_P_OP, 1},
};
inline constexpr GraphFeatureGroup GRAPH_GLOBAL_GROUPS[] = {
    {"phase", GG_PHASE, 11}, {"hand_me", GG_HAND_ME, 5}, {"hand_size_me", GG_HAND_SIZE_ME, 1},
    {"hand_op", GG_HAND_OP, 5}, {"hand_size_op", GG_HAND_SIZE_OP, 1},
    {"dev_me", GG_DEV_ME, 5}, {"dev_new_me", GG_DEV_NEW_ME, 5}, {"dev_op", GG_DEV_OP, 1},
    {"dev_new_op", GG_DEV_NEW_OP, 1}, {"dev_played", GG_DEV_PLAYED, 5},
    {"knights", GG_KNIGHTS, 2}, {"deck", GG_DECK, 1}, {"bank", GG_BANK, 5}, {"vp", GG_VP, 4},
    {"awards", GG_AWARDS, 4}, {"road_len", GG_ROAD_LEN, 2}, {"pieces_me", GG_PIECES_ME, 3},
    {"pieces_op", GG_PIECES_OP, 3}, {"ratio_me", GG_RATIO_ME, 5}, {"ratio_op", GG_RATIO_OP, 5},
    {"turn", GG_TURN, 1}, {"actions", GG_ACTIONS, 1}, {"played_dev", GG_PLAYED_DEV, 1},
    {"free_roads", GG_FREE_ROADS, 1}, {"yop", GG_YOP, 1}, {"discard", GG_DISCARD, 2},
    {"over_limit", GG_OVER_LIMIT, 2}, {"my_turn", GG_MY_TURN, 1}, {"first", GG_FIRST, 1},
    {"rolled", GG_ROLLED, 1}, {"i_roll_next", GG_I_ROLL_NEXT, 1},
    {"last_roll", GG_LAST_ROLL, 11}, {"roll_me", GG_ROLL_ME, 11}, {"roll_op", GG_ROLL_OP, 11},
    {"protected", GG_PROTECTED, 2}, {"setup_step", GG_SETUP_STEP, 8},
    {"exchange_give", GG_EXCHANGE_GIVE, 5}, {"discard_floor", GG_DISCARD_FLOOR, 5},
    {"traded_for", GG_TRADED_FOR, 5}, {"prod_me", GG_PROD_ME, 5}, {"prod_op", GG_PROD_OP, 5},
    {"prod_raw_me", GG_PROD_RAW_ME, 5}, {"prod_raw_op", GG_PROD_RAW_OP, 5},
    {"spot_me", GG_SPOT_ME, 3}, {"spots_me", GG_SPOTS_ME, 3}, {"spot_op", GG_SPOT_OP, 3},
    {"spots_op", GG_SPOTS_OP, 3}, {"short_me", GG_SHORT_ME, 4},
    {"short_trade_me", GG_SHORT_TRADE_ME, 4}, {"eta_me", GG_ETA_ME, 4},
    {"short_op", GG_SHORT_OP, 4}, {"short_trade_op", GG_SHORT_TRADE_OP, 4},
    {"eta_op", GG_ETA_OP, 4}, {"army_need", GG_ARMY_NEED, 2}, {"road_need", GG_ROAD_NEED, 2},
    {"dice_left", GG_DICE_LEFT, 11}, {"dice_recent", GG_DICE_RECENT, 11},
    {"dice_cards", GG_DICE_CARDS, 1}, {"streak", GG_STREAK, 2}, {"sevens", GG_SEVENS, 2},
    {"op_dev_exp", GG_OP_DEV_EXP, 5}, {"draw_odds", GG_DRAW_ODDS, 5},
    {"op_vp_exp", GG_OP_VP_EXP, 1}, {"op_vp_card", GG_OP_VP_CARD, 1}, {"op_near", GG_OP_NEAR, 2},
    {"vp_gain_me", GG_VP_GAIN_ME, 1}, {"vp_gain_op", GG_VP_GAIN_OP, 1},
    {"played_me", GG_PLAYED_ME, 3}, {"played_op", GG_PLAYED_OP, 3},
};

// Writes `observer`'s features into out[GRAPH_INPUT_SIZE] (every float is written). Pure; reads
// the board, the public state, the observer's belief row and `own` only. std::invalid_argument
// unless board.rules.num_players == 2.
void encode_graph(const Board& board, const PublicState& pub, const BeliefState& belief,
                  const PrivateView& own, uint8_t observer, float* out);

// Convenience: encode_graph(board, state.pub, belief, private_view(state, observer), ...).
void encode_graph(const Board& board, const GameState& state, const BeliefState& belief,
                  uint8_t observer, float* out);

// ---- version 1, for playing old networks --------------------------------------------------------
// The entity rows are the same in both versions; only the global row differs.
inline constexpr int GRAPH_V1_GLOBAL_FEATURES = 242;
inline constexpr int GRAPH_V1_INPUT_SIZE = GRAPH_GLOBAL_AT + GRAPH_V1_GLOBAL_FEATURES;

// The exact version 1 features (v1[GRAPH_V1_INPUT_SIZE]) of the position whose version 2
// features are v2[GRAPH_INPUT_SIZE].
void graph_features_v1(const float* v2, float* v1);

}  // namespace catan
