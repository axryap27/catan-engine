// Expert-iteration games (see expert.h): worker threads take games from a shared counter, each
// with its own Search, and play each to the end, writing only that game's record.

#include "catan/expert.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include "catan/encode.h"
#include "catan/mask.h"
#include "catan/policy.h"
#include "catan/rng.h"
#include "catan/sample.h"
#include "game.h"

using namespace std;

namespace catan {

using selfplay_detail::Game;

namespace {

// The root moves' weights (>= 0) as the two-part distribution of expert.h.
template <class Weight>
void two_part_target(const SearchResult& result, Phase phase, Weight weight, float* target) {
    fill(target, target + MASK_SIZE, 0.0f);
    double total = 0;
    array<double, NUM_ACTION_TYPES> by_type{};
    for (const RootMove& m : result.root) {
        total += weight(m);
        by_type[idx(m.action.type)] += weight(m);
    }
    if (total <= 0) throw logic_error("visit_target: no root move was visited");
    // Which type with weight owns each argument section (by its offset).
    array<int, MASK_SIZE> owner;
    owner.fill(-1);
    for (int t = 0; t < NUM_ACTION_TYPES; ++t) {
        if (by_type[t] <= 0) continue;
        target[MASK_TYPE + t] = static_cast<float>(by_type[t] / total);
        const ArgSection s = arg_section(phase, t);
        if (s.size == 0) continue;
        if (owner[s.offset] >= 0) {
            throw logic_error("visit_target: types " + to_string(owner[s.offset]) + " and " +
                              to_string(t) + " share an argument section");
        }
        owner[s.offset] = t;
    }
    for (const RootMove& m : result.root) {
        const double w = weight(m);
        if (w <= 0) continue;
        const int t = idx(m.action.type);
        const ArgSection s = arg_section(phase, t);
        if (s.size == 0) continue;
        target[s.offset + m.action.arg] += static_cast<float>(w / by_type[t]);
    }
}

}  // namespace

void visit_target(const SearchResult& result, Phase phase, float* target) {
    two_part_target(result, phase, [](const RootMove& m) { return double(m.visits); }, target);
}

void improved_target(const SearchResult& result, Phase phase, float* target) {
    two_part_target(result, phase, [](const RootMove& m) { return m.policy; }, target);
}

namespace {

struct Worker {
    unique_ptr<Policy> greedy = make_greedy_policy();
    Search search;
    Observation obs{};
    MaskBuffer mask{};
    float target[MASK_SIZE] = {};

    Worker(const Network& net, const SearchConfig& config) : search(net, config) {}
};

void play_game(int i, const ExpertOptions& options, Worker& w, ExpertGame& record) {
    Game g(options.first_seed + static_cast<uint64_t>(i), false);
    const uint64_t key = random_u64(options.seed, EXPERT_STREAM, static_cast<uint64_t>(i));
    const uint8_t me = static_cast<uint8_t>(i % NUM_PLAYERS);
    record.seat = me;

    for (uint64_t n = 0; g.decision.kind == DecisionKind::PLAYER; ++n) {
        const uint8_t seat = g.decision.player;
        Action action{};
        if (seat != me) {
            const uint64_t rng = random_u64(g.seed, 100 + seat, g.state.pub.ply);
            action = w.greedy->choose(g.board, g.state, g.decision, rng);
        } else if (g.decision.n_legal == 1) {
            action = nth_legal(g.decision.mask, g.decision.phase, 0);
            ++record.decisions;
        } else {
            // The phase the observation's one-hot carries (what actions.phase_of reads).
            const Phase phase = g.state.pub.phase;
            encode(g.board, g.state, g.belief, seat, w.obs);
            encode_mask(g.decision, w.mask);
            const SearchResult r =
                w.search.run(g.board, g.state, g.belief, g.decision, random_u64(key, n, 0));
            visit_target(r, phase, w.target);
            action = r.action;
            double visits = 0, value = 0;
            for (const RootMove& m : r.root) {
                visits += m.visits;
                value += m.visits * m.value[me];
            }
            record.obs.insert(record.obs.end(), w.obs.begin(), w.obs.end());
            record.mask.insert(record.mask.end(), w.mask.begin(), w.mask.end());
            record.target.insert(record.target.end(), w.target, w.target + MASK_SIZE);
            record.type.push_back(static_cast<uint8_t>(idx(action.type)));
            record.arg.push_back(action.arg);
            record.index.push_back(static_cast<uint16_t>(record.decisions));
            record.root_value.push_back(static_cast<float>(value / visits));
            record.simulations += r.simulations;
            record.evaluations += r.evaluations;
            ++record.decisions;
        }
        if (!is_legal(g.decision.mask, g.decision.phase, action)) {
            throw logic_error("run_expert: seat " + to_string(seat) +
                              " chose an illegal move in game " + to_string(i));
        }
        g.act(action);
    }

    record.winner = g.winner == NONE ? int8_t{-1} : static_cast<int8_t>(g.winner);
    for (int p = 0; p < NUM_PLAYERS; ++p) {
        record.vp[p] = static_cast<uint8_t>(g.state.pub.public_vp[p] +
                                            g.state.hid.dev_held[p][idx(DevCard::VICTORY_POINT)]);
    }
    record.turns = g.state.pub.turn;
}

}  // namespace

vector<ExpertGame> run_expert(const Network& net, int games, const ExpertOptions& options) {
    if (games < 1) throw invalid_argument("run_expert: games must be at least 1");
    if (options.threads < 1) throw invalid_argument("run_expert: threads must be at least 1");
    if (options.search.simulations < 2) {
        throw invalid_argument("run_expert: simulations must be at least 2 (a real search)");
    }
    if (options.first_seed > (uint64_t{1} << 63) - static_cast<uint64_t>(games)) {
        throw invalid_argument("run_expert: first_seed + games is past 2^63");
    }
    Search check(net, options.search);  // the config's own checks, before any thread starts

    vector<ExpertGame> records(games);
    atomic<int> next{0};
    exception_ptr error;
    mutex error_mutex;

    const auto work = [&] {
        try {
            Worker w(net, options.search);
            for (int i = next.fetch_add(1); i < games; i = next.fetch_add(1)) {
                play_game(i, options, w, records[i]);
            }
        } catch (...) {
            const lock_guard<mutex> lock(error_mutex);
            if (!error) error = current_exception();
            next.store(games);
        }
    };

    const int threads = min(options.threads, games);
    vector<thread> pool;
    pool.reserve(threads - 1);
    for (int t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (thread& t : pool) t.join();
    if (error) rethrow_exception(error);
    return records;
}

}  // namespace catan
