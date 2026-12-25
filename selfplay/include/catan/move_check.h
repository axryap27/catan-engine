#pragma once
#include <cstdint>

#include "catan/evaluator.h"
#include "catan/players.h"
#include "catan/playout.h"

// The move check: a second opinion by playouts on the search's moves after the setup of a 2-player
// game. The search's costly errors are mostly moves it is sure about, which more simulations do
// not correct; a few turns of actual play from each candidate sometimes do.
//
// The candidates are the search's move and the next candidates - 1 by visits, then prior. A
// playout (playout.h) plays a candidate and then the network's top moves in both seats, and is
// worth the network's P(win) at the first choice `turns` turns on. Playout i has the same hidden
// cards, dice and draws for every candidate.
//   1. screening: `screen` playouts each. The best mean of the others is the challenger; unless
//      it is at least min_gain above the search's move, that move is played;
//   2. the gate: `confirm` fresh playouts of both. With g the mean gain and se its standard
//      error, the challenger is played if g > max(min_gain, z * se).
//
// The two-stage check of the searched move against close alternatives by paired policy rollouts
// follows jvstokes/catan's opening_player.py (_check); candidates, horizon and gate are ours, and
// so is the code.
//
// No cheating: every playout starts from hidden cards dealt afresh from the searcher's belief
// (resample_hidden), so the check is a function of what the searcher knows (test_move_check).
// Deterministic, as playout.h: seeded by the decision's.

namespace catan {

struct MoveCheckConfig {
    int candidates = 4;       // moves compared, the search's included; >= 2
    int screen = 32;          // playouts per candidate in the screening; >= 1
    int confirm = 96;         // fresh playouts per move at the gate; >= 2
    int turns = 8;            // turns until the value is read; >= 0
    double z = 1;             // the gate, in standard errors
    double min_gain = 0.005;  // the gate, in P(win)
    int batch = 128;          // playouts run at once: no effect on the result
    BatchForward forward;     // as PlayoutOptions': evaluates in the network's place
    int max_batch = 128;
    int threads = 1;           // that run the playouts, `batch` each: for one game at a time. The
                               // result can differ in near-ties (batch composition under BLAS)
    int local_sixteenths = 0;  // as PlayoutOptions': the share of the CPU beside `forward`
};

class MoveCheck final : public MoveReview {
public:
    // std::invalid_argument for a setting out of range or a network without a value head.
    // `evaluator` must outlive this.
    MoveCheck(const PositionEvaluator& evaluator, const MoveCheckConfig& config);

    // A choice after the setup that begins a move: not a step inside one (Year of Plenty's and
    // Monopoly's picks, what a bank trade receives).
    bool applies(const Board& board, const Decision& d) const override;
    ReviewedMove review(const Board& board, const GameState& state, const BeliefState& belief,
                        const Decision& d, const SearchResult& search, uint64_t seed) override;

private:
    const PositionEvaluator& eval_;
    MoveCheckConfig config_;
};

}  // namespace catan
