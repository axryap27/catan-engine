#pragma once
#include <cstdint>
#include <memory>

#include "catan/evaluator.h"
#include "catan/network.h"
#include "catan/opening.h"
#include "catan/policy.h"
#include "catan/search.h"

// The network and search players for eval's matches (play_game, run_match, catan_match). Both
// read their seat's belief, so they implement Policy::choose_with_belief, which play_game calls;
// plain choose() throws std::logic_error, since without the belief there is no observation to
// encode. A player keeps working memory and counters, so each thread needs its own (run_match's
// LineupFactory builds one per worker); the network itself is shared and must outlive it.

namespace catan {

// What a player has done so far, for per-move timing.
struct PlayerStats {
    int64_t decisions = 0;    // every call, forced moves included
    int64_t searched = 0;     // decisions with a choice (a forward pass or a search)
    int64_t simulations = 0;
    int64_t evaluations = 0;  // network forward passes
    int64_t planned = 0;      // setup decisions given to the opening planner
    int64_t overrides = 0;    // ... whose searched move it replaced
    double seconds = 0;       // wall time spent on the searched decisions

    PlayerStats& operator+=(const PlayerStats& o);
};

// The plain network: its top move (sample.h's top_move, actions.mode), or a move sampled from
// its distribution with u_type = unit_interval(random_u64(rng, 0, 0)) and u_arg likewise with
// index 1. A forced move is played without a forward pass.
class NetworkPlayer final : public Policy {
public:
    NetworkPlayer(const Network& net, bool sample);
    // Any network behind a PositionEvaluator (a GraphNet: GraphEvaluator), which must outlive
    // the player.
    NetworkPlayer(const PositionEvaluator& evaluator, bool sample);
    const char* name() const override { return sample_ ? "net-sample" : "net"; }
    Action choose(const Board& board, const GameState& state, const Decision& d,
                  uint64_t rng) override;
    Action choose_with_belief(const Board& board, const GameState& state,
                              const BeliefState& belief, const Decision& d,
                              uint64_t rng) override;
    const PlayerStats& stats() const { return stats_; }

private:
    std::unique_ptr<ObsEvaluator> owned_;
    const PositionEvaluator& eval_;
    bool sample_;
    EvalScratch scratch_;
    PlayerStats stats_;
};

// Search (search.h) for every decision, seeded with play_game's rng; with opening.enabled, the
// opening planner (opening.h) then reviews each setup placement of a 2-player game.
class SearchPlayer final : public Policy {
public:
    // std::invalid_argument for a bad configuration, or an opening planner with fewer than 2
    // simulations (it starts from a searched decision).
    SearchPlayer(const Network& net, const SearchConfig& config,
                 const OpeningConfig& opening = {});
    SearchPlayer(const PositionEvaluator& evaluator, const SearchConfig& config,
                 const OpeningConfig& opening = {});
    const char* name() const override { return "search"; }
    Action choose(const Board& board, const GameState& state, const Decision& d,
                  uint64_t rng) override;
    Action choose_with_belief(const Board& board, const GameState& state,
                              const BeliefState& belief, const Decision& d,
                              uint64_t rng) override;
    const PlayerStats& stats() const { return stats_; }
    const SearchResult& last() const { return last_; }  // the latest decision's search
    // The planner's review of the latest decision, or null if it had none.
    const OpeningPlan* last_plan() const { return reviewed_ ? &plan_ : nullptr; }

private:
    SearchPlayer(std::unique_ptr<ObsEvaluator> owned, const PositionEvaluator* evaluator,
                 const SearchConfig& config, const OpeningConfig& opening);

    std::unique_ptr<ObsEvaluator> owned_;  // when built from a Network
    Search search_;
    std::unique_ptr<OpeningPlanner> planner_;  // null unless enabled
    OpeningPlan plan_;
    bool reviewed_ = false;
    PlayerStats stats_;
    SearchResult last_;
};

}  // namespace catan
