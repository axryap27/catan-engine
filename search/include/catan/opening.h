#pragma once
#include <cstdint>

#include "catan/action.h"
#include "catan/belief.h"
#include "catan/board.h"
#include "catan/decision.h"
#include "catan/evaluator.h"
#include "catan/search.h"
#include "catan/state.h"

// The opening planner: a second opinion on a 2-player game's setup placements (settlement, road,
// in the order 1-2-2-1). It takes the plain search's move and replaces it only when another
// placement is significantly better once the setup is complete.
//
// Why. A search of a few dozen simulations rarely sees the end of the setup from the first
// placements, so it compares half-built setups by the value head. The planner instead plays every
// candidate on through all remaining placements and `turns` turns of play, and reads the
// value head there. The method follows jvstokes/catan's opening solver (candidates from the
// search, continuations by the raw policy with sampled replies, a cut-off value, successive
// halving); the gate on fresh samples is ours. The code is written for this engine.
//
// A playout from a candidate placement:
//   * the searcher's later placements are the network's top moves; the opponent's are drawn from
//     the network's move probabilities;
//   * after the setup both sides play the network's top moves until pub.turn reaches `turns`;
//   * it is worth the network's P(win) for the searcher at the first decision with a choice from
//     there on (1 - P(win) of the opponent when it is the one to move), or the result of a game
//     that ended (1/2 at the cap).
// Sample i uses the same dice, draws and opponent's random numbers for every candidate (common
// random numbers), so candidates are compared by the mean of paired differences.
//
// The choice, for the search's move b and the candidates (b and the next moves by visits, then
// prior):
//   1. screening: `screen` samples of every candidate. The best mean is the challenger c; if it is
//      b, b is played;
//   2. the gate: `confirm` fresh samples of b and c. With g the mean of c - b and se its standard
//      error, c is played if g > max(min_gain, z * se), else b. Fresh samples, because the
//      screening mean of the best of several candidates is biased upward.
//
// Measured (README, 1v1): better than the 64-simulation search it reviews, but no better than a
// plain search given the planner's evaluations. Hence off by default.
//
// The gate covers sampling noise only, not errors of the network's play or values.
//
// Hidden information: during the setup nothing is hidden (no development card is held, and hands
// come from the board), so playouts start from the true state. Deterministic: sample i draws
// from key random_u64(seed, 14, i).

namespace catan {

inline constexpr uint64_t OPENING_STREAM = 14;  // after search.h's 7..9, 11 and 13

struct OpeningConfig {
    bool enabled = false;
    int candidates = 6;      // moves compared, the search's included; >= 2
    int screen = 32;         // samples per candidate in the screening; >= 1
    int confirm = 128;       // fresh samples per move at the gate; >= 2
    int turns = 8;           // turns played after the setup before the value is read
    double z = 2;            // the gate, in standard errors
    double min_gain = 0.01;  // the gate, in P(win)
};

struct OpeningPlan {
    Action action{};      // the move to play: `challenger` if overridden, else `baseline`
    Action baseline{};    // the search's move
    Action challenger{};  // the screening's best (the baseline when it held)
    bool overridden = false;
    double gain = 0;      // mean of challenger - baseline at the gate, in P(win); 0 if not reached
    double std_error = 0;
    int samples = 0;      // playouts
    int evaluations = 0;  // network forward passes
};

// The gate's rule (see above).
bool significant_gain(double gain, double std_error, const OpeningConfig& config);

class OpeningPlanner {
public:
    // std::invalid_argument for a setting out of range or a network without a value head.
    // `evaluator` must outlive this.
    OpeningPlanner(const PositionEvaluator& evaluator, const OpeningConfig& config);

    // Whether plan() applies: a setup decision with a choice.
    static bool applies(const Decision& d) {
        return d.kind == DecisionKind::PLAYER && d.phase == Phase::SETUP && d.n_legal > 1;
    }

    // d.player's placement, given the plain search's result for the same decision.
    // std::invalid_argument when applies(d) is false, the game does not have 2 players or
    // `search` holds no root moves (a search of 0 or 1 simulations).
    OpeningPlan plan(const Board& board, const GameState& state, const BeliefState& belief,
                     const Decision& d, const SearchResult& search, uint64_t seed);

private:
    double playout(const Board& board, GameState s, BeliefState b, uint8_t me, Action first,
                   uint64_t key);

    const PositionEvaluator& eval_;
    OpeningConfig config_;
    EvalScratch scratch_;
    int evaluations_ = 0;
};

}  // namespace catan
