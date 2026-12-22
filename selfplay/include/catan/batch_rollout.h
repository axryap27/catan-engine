#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "catan/evaluator.h"
#include "catan/types.h"
#include "catan/variant.h"

// Self-play for PPO with any network behind evaluator.h's PositionEvaluator (the 1v1 GraphNet
// through GraphEvaluator, or the MLP / tiles networks through ObsEvaluator), under any rules
// variant (dcog1v1 by default), with the games of a thread stepped in lockstep so each network
// evaluates several positions per forward pass.
//
// Who plays: lineup[g * S + s] (S = the variant's num_players) is seat s of game g: k >= 0 the
// evaluator evaluators[k] (0, the learner, is the one recorded; any seat may be the learner,
// both for self-play), GREEDY_CONTROLLER eval's greedy bot, RANDOM_CONTROLLER rollout.h's random
// bot.
//
// The games: game g is played on board seed first_seed + g (or the variant's standard board),
// from its start to its end (a win, or the variant's turn or action cap), driven exactly as
// rollout.h's games are (chance from the board seed, every observer's belief tracked).
//
// Forced decisions (one legal move) are played without asking anyone and are not recorded. At
// every other decision of a network seat, the network evaluates the decider's position (its own
// encoder), and a move is sampled from its two-part distribution (sample.h) with
//
//     u_type = unit_interval(random_u64(key, n, 0)), u_arg = unit_interval(random_u64(key, n, 1)),
//     key    = random_u64(seed, ROLLOUT_STREAM, g)
//
// where n counts the game's player decisions so far, forced ones included; the bots draw as in
// rollout.h. So game g depends only on (seed, g, its board, its lineup row, the networks), not on
// the thread, the batch or the other games: with the portable GraphNet backend (bit-exact in
// any batch) exactly. GraphNet's BLAS backend may round a logit differently (about 1e-7) in
// another batch composition, which can flip a draw sitting at a probability boundary; but the
// batches are a function of (batch, group) (see BatchOptions::group), so with BLAS too the
// games are reproducible for any thread count, given the same batch and group.
//
// Recorded, for each learner decision with a choice (BatchOptions::record), in play order:
// the learner's network input (input_bytes() bytes, its encoder's), the legal mask in the
// learner network's own layout (mask_layout(), e.g. GRAPH_MASK_SECTIONS for a 1v1 GraphNet), the
// phase (pub.phase: what actions.phase_of reads), the move (type, arg), its log-probability
// under the learner, the learner's P(win) for the decider, the seat, the seat's step (its
// recorded decisions so far in the game) and the turn. Per game: the winner (-1: a cap ended
// it), whether a cap ended it, every seat's true final VP, turns, actions, and the final
// owner of every corner and edge (for the network's aux targets).

namespace catan {

struct BatchOptions {
    Variant variant = Variant::DCOG_1V1;
    uint64_t first_seed = 1;     // game g on board seed first_seed + g
    bool standard_board = false;
    uint64_t seed = 0;           // the sampling draws' seed
    int threads = 1;             // worker threads (capped at the number of games)
    int batch = 8;               // games each thread steps together
    // Games are dealt to the threads in groups of `group` consecutive games (0: 4 x batch); a
    // thread plays a group's games through its `batch` slots in order, so what each forward pass
    // batches depends on (batch, group) only, never on the thread count or timing.
    int group = 0;
    bool record = true;
    // Record a GRAPH (float32) input as IEEE half floats (2 bytes per feature, round to
    // nearest even): half the memory; the encoder's features are scaled to about [0, 4], where
    // half keeps 11 significant bits. The network itself always sees the float32 input.
    bool half_inputs = false;
};

// Bytes of one recorded input row for these options.
size_t recorded_input_bytes(const PositionEvaluator& learner, const BatchOptions& options);

// IEEE 754 binary16 bits of x, rounded to nearest even (overflow to infinity).
uint16_t float_to_half(float x);

struct BatchGame {
    // One row per recorded learner decision.
    std::vector<uint8_t> input;   // rows x recorded_input_bytes()
    std::vector<uint8_t> mask;    // rows x evaluators[0]->mask_layout().size()
    std::vector<uint8_t> phase, seat, type, arg;
    std::vector<float> log_prob, value;
    std::vector<uint16_t> step, turn;
    int64_t decisions = 0;        // learner decisions with a choice (recorded or not)
    int64_t forced = 0;           // learner decisions without one
    int8_t winner = -1;
    bool capped = false;          // ended by the turn or action cap
    std::array<uint8_t, NUM_PLAYERS> vp{};
    uint16_t turns = 0;
    uint16_t actions = 0;
    // Final owner: corner 0 empty, else 1 + 2 * seat + (1 if a city); edge 0 empty, else 1 + seat.
    std::array<uint8_t, NUM_VERTICES> final_corner{};
    std::array<uint8_t, NUM_EDGES> final_edge{};
};

// Where the time went, summed over the worker threads (thread seconds).
struct BatchStats {
    double encode_seconds = 0;   // encode_input
    double forward_seconds = 0;  // the networks' forward passes
    double total_seconds = 0;    // everything the workers did (the rest: engine, belief,
                                 // bots, sampling, recording)
    int64_t positions = 0;       // positions evaluated
    int64_t forwards = 0;        // forward calls (batches)
};

// Plays lineup.size() / S games. std::invalid_argument for no evaluators, a null one, a lineup
// that is empty or not a multiple of S, an unknown id, threads or batch < 1, half_inputs with a
// learner whose input is not float (OBSERVATION).
std::vector<BatchGame> run_batch_rollout(const std::vector<const PositionEvaluator*>& evaluators,
                                         const std::vector<int8_t>& lineup,
                                         const BatchOptions& options,
                                         BatchStats* stats = nullptr);

}  // namespace catan
