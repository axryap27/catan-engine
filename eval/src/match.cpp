// Game loop and paired-seed matches with seat rotation.
#include "catan/match.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "catan/belief.h"
#include "catan/board.h"
#include "catan/chance.h"
#include "catan/check.h"
#include "catan/rng.h"
#include "catan/rules.h"

using namespace std;

namespace catan {

namespace {

// Wilson score interval bound; sign = -1 for the lower end, +1 for the upper.
double wilson(int wins, int games, int sign) {
    if (games == 0) return 0;
    const double z = 1.96;
    const double n = games;
    const double p = wins / n;
    const double z2 = z * z;
    const double center = p + z2 / (2 * n);
    const double margin = z * sqrt(p * (1 - p) / n + z2 / (4 * n * n));
    return (center + sign * margin) / (1 + z2 / n);
}

}  // namespace

double EntrantStats::ci_low() const { return wilson(wins, games, -1); }
double EntrantStats::ci_high() const { return wilson(wins, games, +1); }

GameResult play_game(uint64_t seed, const array<Policy*, NUM_PLAYERS>& seats, bool standard) {
    const Board board = standard ? standard_board() : random_board(seed);
    GameState s = initial_state(board);
    BeliefState belief = initial_belief();
    GameResult r;
    r.seed = seed;
    int decisions = 0;

    for (Decision d = next_decision(board, s); d.kind != DecisionKind::TERMINAL;
         d = next_decision(board, s)) {
        EventList events;
        if (d.kind == DecisionKind::CHANCE) {
            events = apply_chance(board, s, sample_chance(d.chance, s, seed));
        } else {
            const Action a = seats[d.player]->choose_with_belief(
                board, s, belief, d, random_u64(seed, 100 + d.player, s.pub.ply));
            CATAN_CHECK(is_legal(d.mask, d.phase, a));
            events = apply(board, s, a);
        }
        observe(belief, s.pub, events);
        ++decisions;
        for (const Event& e : events) {
            if (e.type == EventType::GAME_OVER) r.winner = e.player;
        }
    }

    for (int p = 0; p < NUM_PLAYERS; ++p) {
        r.vp[p] = static_cast<uint8_t>(s.pub.public_vp[p] +
                                       s.hid.dev_held[p][static_cast<int>(DevCard::VICTORY_POINT)]);
    }
    r.turns = s.pub.turn;
    r.decisions = static_cast<uint16_t>(decisions);
    return r;
}

namespace {

// Game j of a match: seed first_seed + j / 4, rotation k = j % 4 (entrant i in seat (i + k) % 4).
GameResult play_rotation(const array<Policy*, NUM_PLAYERS>& lineup, uint64_t first_seed,
                         int j) {
    const int k = j % NUM_PLAYERS;
    array<Policy*, NUM_PLAYERS> seats{};
    for (int i = 0; i < NUM_PLAYERS; ++i) seats[(i + k) % NUM_PLAYERS] = lineup[i];
    return play_game(first_seed + static_cast<uint64_t>(j / NUM_PLAYERS), seats);
}

// Totals over results in play order (game j in rotation j % 4).
MatchResult tally(const array<const char*, NUM_PLAYERS>& names, vector<GameResult> results) {
    MatchResult m;
    array<long, NUM_PLAYERS> vp_sum{};
    for (int i = 0; i < NUM_PLAYERS; ++i) m.entrant[i].name = names[i];
    for (size_t j = 0; j < results.size(); ++j) {
        const GameResult& r = results[j];
        const int k = static_cast<int>(j % NUM_PLAYERS);
        ++m.games;
        if (r.winner == NONE) ++m.capped;
        for (int i = 0; i < NUM_PLAYERS; ++i) {
            const int seat = (i + k) % NUM_PLAYERS;
            ++m.entrant[i].games;
            vp_sum[i] += r.vp[seat];
            if (r.winner == seat) ++m.entrant[i].wins;
        }
    }
    for (int i = 0; i < NUM_PLAYERS; ++i) {
        EntrantStats& e = m.entrant[i];
        if (e.games) e.mean_vp = static_cast<double>(vp_sum[i]) / e.games;
    }
    m.results = std::move(results);
    return m;
}

}  // namespace

MatchResult run_match(const array<Policy*, NUM_PLAYERS>& lineup, int n_seeds,
                      uint64_t first_seed) {
    vector<GameResult> results;
    results.reserve(static_cast<size_t>(n_seeds) * NUM_PLAYERS);
    for (int j = 0; j < n_seeds * NUM_PLAYERS; ++j) {
        results.push_back(play_rotation(lineup, first_seed, j));
    }
    array<const char*, NUM_PLAYERS> names{};
    for (int i = 0; i < NUM_PLAYERS; ++i) names[i] = lineup[i]->name();
    return tally(names, std::move(results));
}

MatchResult run_match(const LineupFactory& make, int n_seeds, uint64_t first_seed, int threads) {
    if (threads < 1) throw invalid_argument("run_match: threads must be at least 1");
    const int games = n_seeds * NUM_PLAYERS;
    vector<GameResult> results(static_cast<size_t>(max(games, 0)));
    array<const char*, NUM_PLAYERS> names{};
    atomic<int> next{0};
    exception_ptr error;
    mutex mu;

    const auto work = [&](bool first) {
        try {
            const auto owned = make();
            array<Policy*, NUM_PLAYERS> lineup{};
            for (int i = 0; i < NUM_PLAYERS; ++i) {
                if (!owned[i]) throw invalid_argument("run_match: the factory gave a null policy");
                lineup[i] = owned[i].get();
                if (first) names[i] = lineup[i]->name();
            }
            for (int j = next.fetch_add(1); j < games; j = next.fetch_add(1)) {
                results[j] = play_rotation(lineup, first_seed, j);
            }
        } catch (...) {
            const lock_guard<mutex> lock(mu);
            if (!error) error = current_exception();
            next.store(games);  // the other workers stop after their current game
        }
    };

    vector<thread> pool;
    const int workers = max(1, min(threads, games));
    pool.reserve(workers - 1);
    for (int t = 1; t < workers; ++t) pool.emplace_back(work, false);
    work(true);  // the calling thread is worker 0
    for (thread& t : pool) t.join();
    if (error) rethrow_exception(error);
    return tally(names, std::move(results));
}

}  // namespace catan
