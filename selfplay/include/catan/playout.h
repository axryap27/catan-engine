#pragma once
#include <cstdint>
#include <vector>

#include "catan/action.h"
#include "catan/belief.h"
#include "catan/board.h"
#include "catan/evaluator.h"
#include "catan/search.h"
#include "catan/served_evaluator.h"
#include "catan/state.h"

// Playouts of given positions in bulk: what a position, or a move from it, is worth, averaged
// over many continuations. For value labels and for measuring the errors of values and searches;
// one network plays both seats of a 2-player game.
//
// Playout i of a job:
//   * the hidden cards are dealt afresh from what job.seat has seen (resample_hidden, as search's
//     determinizations), so the result does not use what the seat cannot know;
//   * job.first is played, then every decision with a choice is the network's top move, or with
//     search.simulations >= 2 the move of a search of its own;
//   * chance outcomes come from sample_chance: dice keyed by the turn, development draws by the
//     cards drawn.
// The deal, the dice and the draws depend on (seed, job.stream, i) only, so jobs of one stream
// (the moves of one decision) are compared under common random numbers: use paired differences.
//
// It returns the result for job.seat (1 won, 0 lost, 1/2 at a cap) and, for each h in `horizons`,
// the network's P(win) for job.seat at the first decision with a choice whose turn is at least
// the job's turn + h (1 - P(win) of the opponent when it is the one to move), or the result of a
// playout that ended before. A later horizon has more noise and less of the value head's error.
//
// What a playout measures is the win rate under the playout policy, not under best play.
//
// Deterministic for a deterministic network whatever the threads and batch (the network may give
// slightly different numbers in different batches: MLXForward).

namespace catan {

inline constexpr uint64_t PLAYOUT_STREAM = 15;  // after opening.h's 14

struct PlayoutJob {
    const Board* board = nullptr;  // must outlive the run
    GameState state;
    BeliefState belief;
    uint8_t seat = 0;           // whose result, and whose knowledge the deals respect
    std::vector<Action> first;  // played in order, each at a player decision
    uint64_t stream = 0;
};

struct PlayoutOptions {
    int samples = 1;       // playouts per job
    int first_sample = 0;  // numbered first_sample, first_sample + 1, ...
    uint64_t seed = 0;
    std::vector<int> horizons;  // ascending, >= 0
    bool to_end = true;         // false: stop at the last horizon (`result` is then its value)
    // Record the network's input at the first horizon's decision (training rows for its value)
    // of each job's first `record` samples. 0 .. samples; needs a horizon, a float (graph) input
    // and top-move playouts.
    int record = 0;
    SearchConfig search{.simulations = 0};  // 0 or 1: the network's top move
    int threads = 1;
    int batch = 64;  // playouts a thread runs at once
    // As in az.h: when set, the threads' positions are merged into batches of at most max_batch
    // for it, called on run_playouts' own thread.
    BatchForward forward;
    int max_batch = 1024;
    // With `forward`: of every 16 consecutive samples, the first this many are evaluated by the
    // network itself on `local_threads` more threads (CPU and GPU together). By sample number, so
    // the moves of one decision stay paired within one of the two and the split never depends on
    // timing. 0 .. 15.
    int local_sixteenths = 0;
    int local_threads = 1;
};

struct PlayoutResults {
    std::vector<float> result;        // jobs x samples
    std::vector<float> value;         // jobs x samples x horizons
    std::vector<int32_t> evaluations;  // jobs x samples: positions the network was asked about
    // Rows of forward passes run for them. Playouts of one thread that wait on the same input
    // (common until the first roll, where only hidden cards differ) share its row, so this is
    // smaller, and depends on threads and batch.
    int64_t rows = 0;
    // jobs x record: half-float inputs (input_bytes() / 4 each), and who decided there: 1 the
    // job's seat, 0 its opponent, NONE if the playout ended before (the input is then 0).
    std::vector<uint16_t> input;
    std::vector<uint8_t> input_mine;
};

// std::invalid_argument for options out of range, a network without a value head, a game that
// does not have 2 players, or a job with an illegal first move.
PlayoutResults run_playouts(const PositionEvaluator& net, const std::vector<PlayoutJob>& jobs,
                            const PlayoutOptions& options);

}  // namespace catan
