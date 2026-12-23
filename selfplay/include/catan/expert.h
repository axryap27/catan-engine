#pragma once
#include <array>
#include <cstdint>
#include <vector>

#include "catan/network.h"
#include "catan/search.h"
#include "catan/types.h"

// Expert-iteration data (AlphaZero-style distillation of search into the network): games in
// which search (search.h) guided by a network plays one seat against three greedy bots, and for
// every searched decision of that seat a record of what the network saw and what the search
// concluded. train/catan_rl/expert.py trains the network toward those conclusions.
//
// The games: game i is played on board seed first_seed + i (never the standard board), the
// searcher in seat i % 4 and eval's greedy bot in the other three, from the game's start to its
// end, driven like rollout.h's games (chance from the board seed, every observer's belief
// tracked from the events, the greedy bot's tie-breaking draw as rollout.h's).
//
// A record is made at each of the searcher's decisions with at least two legal moves (forced
// moves are played without a search and not recorded):
//   * obs, mask: encode() of the searcher's seat and encode_mask(), byte for byte rollout.h's;
//   * target: the search's root visit distribution in the network's move space (visit_target);
//   * the move played: the search's choice (with SearchConfig::temperature 0, the most visited);
//   * index: the searcher's decision number in its game, forced moves included (the same count
//     as rollout.h's recorded moves, which is what the trainer discounts the outcome over);
//   * root_value: the searcher's visit-weighted mean backed-up value at the root.
// Each game also records its winner, every seat's final VP, its turns and the searcher's
// decision count, so the outcome can be turned into a value target.
//
// Randomness: decision n of game i (every seat's player decisions counted, from 0) is searched
// with seed random_u64(key, n, 0), key = random_u64(seed, EXPERT_STREAM, i), so a game depends
// only on (net, config, seed, i, first_seed + i): the result is the same for any thread count.

namespace catan {

inline constexpr uint64_t EXPERT_STREAM = 10;  // after search.h's 7..9

struct ExpertOptions {
    uint64_t first_seed = 1'000'000;  // game i on board seed first_seed + i
    uint64_t seed = 0;                // the searches' seeds (see above)
    int threads = 1;                  // worker threads (capped at the number of games)
    SearchConfig search;              // simulations >= 2: every recorded decision is searched
};

struct ExpertGame {
    uint8_t seat = 0;  // the searcher's seat, i % 4
    // One entry per searched decision, in play order: obs[k * OBS_SIZE ...],
    // mask[k * MASK_SIZE ...], target[k * MASK_SIZE ...].
    std::vector<uint8_t> obs;
    std::vector<uint8_t> mask;
    std::vector<float> target;
    std::vector<uint8_t> type;      // the move played
    std::vector<uint8_t> arg;
    std::vector<uint16_t> index;    // the searcher's decision number (forced moves counted)
    std::vector<float> root_value;  // sum over root moves of visits * value[seat] / visits
    int64_t decisions = 0;          // the searcher's decisions, forced included
    int64_t simulations = 0;
    int64_t evaluations = 0;        // forward passes
    int8_t winner = -1;             // the seat that won, -1 if the turn cap ended the game
    std::array<uint8_t, NUM_PLAYERS> vp{};  // every seat's true final VP
    uint16_t turns = 0;
};

// The search's root visit counts as the network's two-part move distribution (sample.h), into
// target[MASK_SIZE]: entry MASK_TYPE + t is the share of the visits that went to moves of type
// t, and entry offset + a of t's argument section (arg_section(phase, t)) is the share of t's
// visits that went to argument a. Every other entry is 0. So P(t, a) = target[t] * target[arg
// entry] is the visit share of move (t, a), a distribution over the root's moves with visits;
// and for a type with visits the section entries sum to 1. std::logic_error if no move was
// visited, or if two types with visits share an argument section (the engine never makes such
// types legal together).
void visit_target(const SearchResult& result, Phase phase, float* target);

// The search's improved policy (RootMove::policy) in the same two-part form.
void improved_target(const SearchResult& result, Phase phase, float* target);

// Plays `games` games (see above) with `net`, which needs a value head for value leaves and must
// outlive the call. std::invalid_argument for games < 1, threads < 1, simulations < 2, or a
// first_seed + games past 2^63.
std::vector<ExpertGame> run_expert(const Network& net, int games, const ExpertOptions& options);

}  // namespace catan
