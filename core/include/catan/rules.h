#pragma once
#include <array>
#include <cstdint>

#include "catan/action.h"
#include "catan/board.h"
#include "catan/decision.h"
#include "catan/event.h"
#include "catan/state.h"

// The engine's whole interface to drivers (self-play, search, eval, humans):
//
//   for (Decision d = next_decision(b, s); d.kind != DecisionKind::TERMINAL;
//        d = next_decision(b, s)) {
//       if (d.kind == DecisionKind::CHANCE) apply_chance(b, s, sample_chance(d.chance, s, seed));
//       else                                apply(b, s, policy(s, d));
//   }

namespace catan {

// The standard rules' numbers. The engine reads them from board.rules (variant.h); these name
// the standard values for code and tests that are about the standard game.
inline constexpr int VICTORY_POINTS_TO_WIN = 10;
inline constexpr int DISCARD_THRESHOLD = 7;  // a 7 makes hands larger than this discard half
// The game ends with no winner once `turn` reaches this. Placeholder until scoring of capped
// games is decided (still an open decision).
inline constexpr uint16_t TURN_CAP = 1000;
static_assert(STANDARD_RULES.vp_to_win == VICTORY_POINTS_TO_WIN);
static_assert(STANDARD_RULES.discard_threshold == DISCARD_THRESHOLD);
static_assert(STANDARD_RULES.turn_cap == TURN_CAP && STANDARD_RULES.action_cap == 0);
static_assert(STANDARD_RULES.num_players == NUM_PLAYERS);

// Build costs, indexed by Resource (brick, lumber, wool, grain, ore).
inline constexpr std::array<uint8_t, NUM_RES> ROAD_COST = {1, 1, 0, 0, 0};
inline constexpr std::array<uint8_t, NUM_RES> SETTLEMENT_COST = {1, 1, 1, 1, 0};
inline constexpr std::array<uint8_t, NUM_RES> CITY_COST = {0, 0, 0, 2, 3};
inline constexpr std::array<uint8_t, NUM_RES> DEV_CARD_COST = {0, 0, 1, 1, 1};
inline constexpr int SETUP_STEPS = 16;  // 8 placements (snake order), settlement then road each

// Setup steps for n players: 2n placements in snake order, settlement then road each.
constexpr int setup_steps(int n_players) { return 4 * n_players; }

// Seat placing at setup step 0..4n-1: 0 1 .. n-1 n-1 .. 1 0, two steps per placement
// (4 players: 0 1 2 3 3 2 1 0; 2 players: 0 1 1 0).
constexpr uint8_t setup_player(uint8_t step, int n_players = NUM_PLAYERS) {
    const int placement = step / 2;
    const int seat = placement < n_players ? placement : 2 * n_players - 1 - placement;
    return static_cast<uint8_t>(seat);
}
static_assert(setup_steps(NUM_PLAYERS) == SETUP_STEPS);

// Who must decide what next, with legal moves or chance weights. Pure.
Decision next_decision(const Board& board, const GameState& state);

// Applies a legal PLAYER action. Precondition: is_legal(next_decision(...).mask, phase, action);
// checked only in the checked build.
EventList apply(const Board& board, GameState& state, Action action);

// Applies the outcome of a pending CHANCE decision. Precondition: weight[outcome] > 0.
EventList apply_chance(const Board& board, GameState& state, uint8_t outcome);

// True once a TERMINAL game was ended by the rules' turn or action cap rather than won. Public.
bool ended_by_cap(const Board& board, const PublicState& pub);

// The winner of a TERMINAL game (the current player; GAME_OVER names the same seat), NONE if
// the game is not over or a cap ended it.
uint8_t winner(const Board& board, const PublicState& pub);

// The seat whose roll comes next: the current player until they have rolled this turn (dice is
// 0, including a Knight's robber before the roll), else the next seat. Public.
uint8_t next_roller(const Board& board, const PublicState& pub);

// The distribution of `roller`'s next roll in this state: 2d6, or under balanced dice the exact
// integer weights (they depend on the dice history and on who rolls). A pending DICE chance's
// distribution is dice_distribution(board, pub, current_player); search can ask for later rolls.
ChanceDist dice_distribution(const Board& board, const PublicState& pub, uint8_t roller);

// Whether `seat` is protected by the friendly robber now: the rules have one and the seat's
// public VP is below Rules::friendly_robber_vp. Public.
bool robber_protected(const Board& board, const PublicState& pub, uint8_t seat);

}  // namespace catan
