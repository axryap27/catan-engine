#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "catan/policy.h"
#include "catan/variant.h"

// Matches with paired seeds and full seat rotation: every lineup is played on the same boards
// and dice (dice are keyed by turn, boards by seed) with each policy in every seat.

namespace catan {

struct GameResult {
    uint64_t seed = 0;
    uint8_t winner = NONE;            // seat, NONE if the turn or action cap ended the game
    std::array<uint8_t, NUM_PLAYERS> vp{};  // final VP incl. hidden VP cards
    uint16_t turns = 0;
    uint16_t decisions = 0;
};

// Plays one game on random_board(seed, variant) (or standard_board(variant) if `standard`).
// Chance outcomes come from sample_chance(..., seed); seat s's policy gets
// rng = random_u64(seed, 100 + s, ply). Every seat's belief is tracked from the events and
// handed to Policy::choose_with_belief. Seats at or above the variant's player count are not
// used (may be null).
GameResult play_game(uint64_t seed, const std::array<Policy*, NUM_PLAYERS>& seats,
                     bool standard = false, Variant variant = Variant::STANDARD);

// Per-entrant totals over a match. An entrant is one slot of the lineup (a policy may be
// entered in several slots; stats are per slot).
struct EntrantStats {
    const char* name = "";
    int games = 0;
    int wins = 0;
    double mean_vp = 0;
    double win_rate() const { return games ? static_cast<double>(wins) / games : 0; }
    // 95% Wilson score interval for the win rate.
    double ci_low() const;
    double ci_high() const;
};

struct MatchResult {
    std::array<EntrantStats, NUM_PLAYERS> entrant;  // the first `players` are used
    int players = NUM_PLAYERS;  // entrants (the variant's player count)
    int games = 0;
    int capped = 0;  // games ended by the turn or action cap
    std::vector<GameResult> results;  // in play order (seed-major, then rotation)
};

// For each seed in [first_seed, first_seed + n_seeds), plays the lineup in all n cyclic
// rotations, n the variant's player count (entrant i sits in seat (i + k) % n in rotation k),
// so n * n_seeds games. Only the lineup's first n entrants play (the rest may be null): in the
// dcog 1v1 variant entrants 0 and 1 play each seed twice, once from each seat.
MatchResult run_match(const std::array<Policy*, NUM_PLAYERS>& lineup, int n_seeds,
                      uint64_t first_seed = 1, Variant variant = Variant::STANDARD);

// Builds a lineup's policies. Called once per worker thread, so a policy is only ever used by one
// thread (a slot may share its object with another slot of the same lineup).
using LineupFactory = std::function<std::array<std::shared_ptr<Policy>, NUM_PLAYERS>()>;

// run_match on `threads` worker threads, each with its own lineup from `make`. The 4 * n_seeds
// games are dealt to the workers one at a time; each is played exactly as run_match plays it, so
// with deterministic policies the result (results in run_match's order, names from the first
// lineup built) is the same for any thread count. Names must outlive the policies (literals).
// A policy's exception stops the match and is rethrown here.
MatchResult run_match(const LineupFactory& make, int n_seeds, uint64_t first_seed, int threads,
                      Variant variant = Variant::STANDARD);

}  // namespace catan
