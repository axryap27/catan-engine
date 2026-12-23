#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "catan/evaluator.h"
#include "catan/search.h"
#include "catan/served_evaluator.h"
#include "catan/types.h"
#include "catan/variant.h"

// Search self-play for AlphaZero-style expert iteration (train/catan_rl/mlx_net/az.py): one
// network behind a PositionEvaluator (the 1v1 GraphNet through GraphEvaluator) plays every seat,
// each of its decisions with a choice chosen by search (search.h), and the search's conclusions
// are recorded as training targets.
//
// The games: game g on board seed first_seed + g (or the variant's standard board), from its
// start to its end, driven like batch_rollout.h's (chance from the board seed, every observer's
// belief tracked from the events). Forced decisions are played without a search and not
// recorded.
//
// Per decision with a choice (decision n of game g, counting every player decision, forced ones
// included; key = random_u64(seed, AZ_STREAM, g)):
//   * playout cap randomization (Wu 2019, KataGo): a FULL search (search.simulations, with the
//     config's root noise) when fast_simulations is 0 or unit_interval(random_u64(key, n, 0)) <
//     full_fraction, else a FAST one (fast_simulations, no root noise unless fast_noise). Only
//     full searches give policy targets (the `full` flag); fast ones are recorded too, with the
//     same fields, for value targets only (record_fast);
//   * setup decisions (Phase::SETUP: few, and they decide much of the game) are always searched
//     in full, with setup_multiplier times the simulations;
//   * with a Gumbel root (search.root) the exploration is the Gumbel draws: a fast search has
//     none unless fast_noise, and temperature_turns must be 0;
//   * the search runs with seed random_u64(key, n, 1);
//   * the move: while pub.turn < temperature_turns (the setup is turn 0), drawn from the root
//     moves with probability proportional to visits^(1 / temperature), by inverse CDF at
//     unit_interval(random_u64(key, n, 2)); afterwards (or with temperature 0) the search's own
//     choice (the most visited move; SearchConfig::temperature should then be 0).
//
// Recorded per searched decision, in play order: the decider's network input (encode_input of
// its own view; half floats with half_inputs), the legal mask and the policy target, both in the
// network's own mask layout (mask_layout()); the target is expert.h's visit_target (the root's
// visits as the two-part move distribution: type shares in the type entries, the type's
// argument shares in its section) mapped into that layout; the phase (pub.phase, what
// actions.phase_of reads), the seat, the move played, full, the searcher's visit-weighted root
// value (its P(win) after the search); what completed-Q policy targets and lambda-return value
// targets need (train/catan_rl/mlx_net/az.py), from the search's RootMoves in the same layout:
// the net's own log-probabilities (`logits`: log P(type) in the type entries, log P(arg | type)
// in the type's section), the completed Q of every legal move (`q`: at its argument's entry, or
// at the type entry of a type without argument; P(win) for the decider), the search's improved
// policy (`improved`, two-part like the visit target), the completed Q of the move played
// (`played_q`) and the net's value of the position (`net_value`); the seat's step (its searched decisions so far) and the
// turn. Per game: the winner (-1: a cap ended it), capped, every seat's true final VP, turns,
// actions, and counts.
//
// Batching: each worker thread keeps `batch` games in slots, each with its own Search driven in
// steps (Search::start / requests / answer); every round the positions every slot's search
// waits on are evaluated in one forward pass. Each search is the same as Search::run's whatever
// it is batched with, so a game depends only on (seed, g, its board, the network) and not on
// the threads or the batch, exactly with GraphNet's portable backend (bit-exact in any batch);
// the BLAS backend may round a logit differently in another batch (about 1e-7), which can flip
// a near-tie. So may AzOptions::forward (a GPU in half precision), in any batch.
//
// Hidden information: each search reads only what its decider may know (search.h: SO-ISMCTS
// over determinizations of the decider's belief), so the policy targets and root values are
// functions of the decider's information; the value target the trainer builds is the game's
// true result.

namespace catan {

inline constexpr uint64_t AZ_STREAM = 12;  // after expert.h's 10 and search.h's root noise 11

struct AzOptions {
    Variant variant = Variant::DCOG_1V1;
    uint64_t first_seed = 1;  // game g on board seed first_seed + g
    bool standard_board = false;
    uint64_t seed = 0;
    int threads = 1;          // worker threads (capped at the number of games)
    int batch = 8;            // games each thread searches together
    SearchConfig search;      // the full search: simulations >= 2
    int fast_simulations = 0;     // 0: every search full; else >= 2
    double full_fraction = 1.0;   // P(full search) when fast_simulations > 0
    bool fast_noise = false;      // root noise on fast searches too
    double temperature = 1.0;     // > 0 while pub.turn < temperature_turns
    int temperature_turns = 0;    // 0: always the search's choice
    bool record = true;
    bool record_fast = true;      // record fast searches (value-only rows)
    bool half_inputs = false;     // record a float input as IEEE half floats
    int setup_multiplier = 1;     // setup decisions: full searches of this many x simulations
    // Null: each worker thread runs the net itself. Else the calling thread runs `forward` on
    // the workers' positions, all that wait merged into one batch of at most max_batch
    // (served_evaluator.h); `net` then only encodes. For a GPU, which needs hundreds of
    // positions at once: threads x batch games are searched together.
    BatchForward forward;
    int max_batch = 1024;
    // With `forward`: this many more worker threads that run `net` themselves, each on
    // local_batch games (a hybrid of CPU and GPU evaluation; which games go where depends on
    // timing, so the games are then reproducible only up to the two nets' rounding).
    // Once every game has started, games move between threads so that none idles: threads on
    // `forward` keep the local ones at local_batch, and one left with fewer than served_min
    // games (too small a batch to be worth the GPU) runs them on `net` itself.
    int local_threads = 0;
    int local_batch = 16;
    int served_min = 32;
    // > 0: stop after this many seconds, unfinished games left as they are (winner -1, not
    // capped). For benchmarks, whose games would otherwise thin out at the end.
    double stop_after = 0;
};

struct AzGame {
    // One row per recorded decision.
    std::vector<uint8_t> input;   // rows x recorded input bytes
    std::vector<uint8_t> mask;    // rows x mask_layout().size()
    std::vector<float> target;    // rows x mask_layout().size()
    std::vector<uint8_t> phase, seat, type, arg, full;
    std::vector<float> root_value;
    std::vector<float> logits, q, improved;  // rows x mask_layout().size(), 0 where illegal
    std::vector<float> played_q, net_value;
    std::vector<uint16_t> step, turn;
    int64_t searches = 0;         // decisions searched (full and fast)
    int64_t full_searches = 0;
    int64_t forced = 0;
    int64_t simulations = 0;
    int64_t evaluations = 0;      // positions evaluated by the network
    int8_t winner = -1;
    bool capped = false;
    std::array<uint8_t, NUM_PLAYERS> vp{};
    uint16_t turns = 0;
    uint16_t actions = 0;
};

// Where the time went, summed over the worker threads (thread seconds).
struct AzStats {
    double encode_seconds = 0;
    double forward_seconds = 0;
    double total_seconds = 0;
    int64_t positions = 0;  // positions evaluated
    int64_t forwards = 0;   // forward passes (batches)
    // With AzOptions::forward, its share of the above, and the time it waited for a request.
    int64_t served_positions = 0, served_forwards = 0;
    double served_seconds = 0, served_idle_seconds = 0;
};

// The root visits as visit_target's distribution (expert.h) in `layout` (layout.size()
// floats): entry i is visit_target's entry layout.engine_index(i).
void visit_target_in_layout(const SearchResult& result, Phase phase, const MaskLayout& layout,
                            float* target);

// The network's log-probabilities and the completed Q of the root's legal moves in `layout`
// (AzGame::logits and ::q; layout.size() floats each, 0 at illegal entries and, for q, at the
// type entry of a type with arguments).
void root_in_layout(const SearchResult& result, Phase phase, const MaskLayout& layout,
                    float* logits, float* q);

// Plays `games` games (see above). std::invalid_argument for games < 1, threads or batch < 1,
// search.simulations < 2, fast_simulations 1 or negative, full_fraction outside [0, 1],
// temperature <= 0 with temperature_turns > 0, half_inputs with a non-float input, a config
// Search refuses, setup_multiplier < 1, temperature_turns > 0 with a Gumbel root, or first_seed + games past 2^63.
std::vector<AzGame> run_az_selfplay(const PositionEvaluator& net, int games,
                                    const AzOptions& options, AzStats* stats = nullptr);

}  // namespace catan
