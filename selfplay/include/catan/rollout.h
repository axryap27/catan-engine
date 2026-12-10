#pragma once
#include <array>
#include <concepts>
#include <cstdint>
#include <vector>

#include "catan/network.h"
#include "catan/types.h"

// Plays a batch of games to the end, many at once on several threads, with networks and bots in
// the seats, and records what the learner saw and did: the training loop's games, without
// Python in the loop. train/catan_rl/cpp_rollout.py turns the result into the trainer's
// Episodes, exactly as rollout.play_lineup does for games played from Python.
//
// Who plays: a lineup gives a controller id for each seat of each game, with the meanings of
// rollout.play_lineup: k >= 0 is network nets[k] (0, the learner, is the one recorded),
// GREEDY_CONTROLLER the greedy bot (eval/greedy.cpp), RANDOM_CONTROLLER the random bot of
// rollout.py (a uniformly random legal type, then a uniformly random legal argument:
// sample.h's uniform_legal_move).
//
// The games: game i is a Game of the Python module on board seed first_seed + i (the standard
// board if asked), and is played from its start to its end; each game is independent, so there
// are no restarts. Chance (dice, dev cards, steals) is resolved from the board seed as VecGames
// does, every observer's belief is tracked from the events, and a network sees encode() of its
// seat: byte for byte what VecGames.observe() gives in the same state. The greedy bot draws its
// tie-breaking value as VecGames.greedy_actions does.
//
// Randomness: everything else random, the networks' sampling and the random bot, comes from the
// engine's counter-based generator (rng.h). The n-th player decision of game i (n = 0, 1, ...,
// every seat's, forced moves included) uses
//
//     r_type = random_u64(key, n, 0), r_arg = random_u64(key, n, 1),
//     key    = random_u64(seed, ROLLOUT_STREAM, i)
//
// so a game's moves depend only on (seed, i, its board seed, the lineup row, the nets), never on
// the thread that played it or the other games: the result is the same for any thread count.
//
// Order: the result keeps each game's record separately, in game order; a game's moves are in
// the order they were played.

namespace catan {

inline constexpr int RANDOM_CONTROLLER = -1;   // rollout.RANDOM
inline constexpr int GREEDY_CONTROLLER = -2;   // rollout.GREEDY
inline constexpr uint64_t ROLLOUT_STREAM = 6;  // after rng.h's game streams (BOARD .. RESAMPLE)

struct RolloutOptions {
    uint64_t first_seed = 1;  // game i is played on board seed first_seed + i
    bool standard_board = false;
    uint64_t seed = 0;   // the sampling draws' seed (see above)
    int threads = 1;     // worker threads (capped at the number of games)
    bool record = true;  // keep the learner's moves
    bool trace = false;  // keep every player decision of every game (for tests)
};

// One move the learner (controller 0) made.
struct RecordedMove {
    uint8_t seat = 0;  // who moved
    uint8_t type = 0;
    uint8_t arg = 0;
    float log_prob = 0;  // log P(type, arg) under nets[0] when it was played
};

// One player decision of a game, whoever made it (RolloutOptions::trace).
struct TracedMove {
    uint8_t seat = 0;
    int8_t controller = 0;  // lineup id of the seat
    uint8_t type = 0;
    uint8_t arg = 0;
    float log_prob = 0;  // under nets[controller]; NaN for a bot's move
};

struct GameRecord {
    // The learner's moves in play order (only with record): moves[m] was chosen seeing
    // obs[m * OBS_SIZE ...] and mask[m * MASK_SIZE ...].
    std::vector<RecordedMove> moves;
    std::vector<uint8_t> obs;
    std::vector<uint8_t> mask;
    int64_t decisions = 0;  // the learner's moves, recorded or not
    int8_t winner = -1;     // the seat that won, or -1 if the turn cap ended the game
    std::array<uint8_t, NUM_PLAYERS> vp{};  // every seat's true final VP (VP cards included)
    uint16_t turns = 0;
    std::vector<TracedMove> trace;  // every player decision (only with trace)
};

// Plays lineup.size() / 4 games: seat s of game i by controller lineup[4 * i + s]. nets[k] plays
// controller k and must outlive the call; any network (mlp.h's Mlp, tilenet.h's TileNet), in any
// mix. Throws std::invalid_argument for no nets, a null net, a lineup that is empty or not a
// multiple of 4 long, an id that is not GREEDY_CONTROLLER, RANDOM_CONTROLLER or
// 0 .. nets.size() - 1, or threads < 1.
std::vector<GameRecord> run_rollout(const std::vector<const Network*>& nets,
                                    const std::vector<int8_t>& lineup,
                                    const RolloutOptions& options);

// The same, for networks held as pointers to one architecture (a std::vector<const Mlp*>, say).
template <std::derived_from<Network> Net>
std::vector<GameRecord> run_rollout(const std::vector<const Net*>& nets,
                                    const std::vector<int8_t>& lineup,
                                    const RolloutOptions& options) {
    return run_rollout(std::vector<const Network*>(nets.begin(), nets.end()), lineup, options);
}

}  // namespace catan
