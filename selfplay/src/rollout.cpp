// The batched rollout (see rollout.h): worker threads take games from a shared counter and play
// each to the end on their own, writing only that game's record.
//
// A game is driven exactly as the Python module's Game with auto_chance (bind/python/module.cpp)
// drives it: apply the decider's action, feed the events to every observer's belief, then
// resolve chance from the board seed until a player must act or the game is over. Nothing about
// a game depends on which thread plays it or when, so the records come out the same for any
// number of threads.

#include "catan/rollout.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include "catan/belief.h"
#include "catan/board.h"
#include "catan/chance.h"
#include "catan/encode.h"
#include "catan/policy.h"
#include "catan/rng.h"
#include "catan/rules.h"
#include "catan/sample.h"

using namespace std;

namespace catan {

namespace {

// One game: board, true state, every observer's belief, the pending decision.
struct Game {
    uint64_t seed;
    Board board;
    GameState state;
    BeliefState belief;
    Decision decision;
    uint8_t winner = NONE;  // from the GAME_OVER event; NONE if the turn cap ended the game

    Game(uint64_t seed_, bool standard)
        : seed(seed_),
          board(standard ? standard_board() : random_board(seed_)),
          state(initial_state(board)),
          belief(initial_belief()),
          decision(next_decision(board, state)) {
        resolve_chance();
    }

    void absorb(const EventList& events) {
        observe(belief, state.pub, events);
        for (const Event& e : events) {
            if (e.type == EventType::GAME_OVER) winner = e.player;
        }
    }

    void resolve_chance() {
        while (decision.kind == DecisionKind::CHANCE) {
            absorb(apply_chance(board, state, sample_chance(decision.chance, state, seed)));
            decision = next_decision(board, state);
        }
    }

    void act(Action a) {
        absorb(apply(board, state, a));
        decision = next_decision(board, state);
        resolve_chance();
    }
};

// What one worker thread reuses from game to game.
struct Worker {
    unique_ptr<Policy> greedy = make_greedy_policy();
    Network::Scratch scratch;
    Observation obs{};
    MaskBuffer mask{};
    float logits[MASK_SIZE] = {};
};

void play_game(int i, const vector<const Network*>& nets, const int8_t* seats,
               const RolloutOptions& options, Worker& w, GameRecord& record) {
    Game g(options.first_seed + static_cast<uint64_t>(i), options.standard_board);
    const uint64_t key = random_u64(options.seed, ROLLOUT_STREAM, static_cast<uint64_t>(i));
    if (options.record) {
        record.moves.reserve(256);
        record.obs.reserve(256 * OBS_SIZE);
        record.mask.reserve(256 * MASK_SIZE);
    }

    for (uint64_t n = 0; g.decision.kind == DecisionKind::PLAYER; ++n) {
        const uint8_t seat = g.decision.player;
        const int controller = seats[seat];
        // The phase the observation's one-hot carries (what actions.phase_of reads).
        const Phase phase = g.state.pub.phase;
        Action action{};
        float log_prob = NAN;
        if (controller == GREEDY_CONTROLLER) {
            const uint64_t rng = random_u64(g.seed, 100 + seat, g.state.pub.ply);
            action = w.greedy->choose(g.board, g.state, g.decision, rng);
        } else {
            encode_mask(g.decision, w.mask);
            const uint64_t r_type = random_u64(key, n, 0);
            const uint64_t r_arg = random_u64(key, n, 1);
            if (controller == RANDOM_CONTROLLER) {
                action = uniform_legal_move(w.mask.data(), phase, r_type, r_arg);
            } else {
                encode(g.board, g.state, g.belief, seat, w.obs);
                nets[controller]->forward(w.obs.data(), w.logits, nullptr, w.scratch);
                const SampledMove m = sample_move(w.logits, w.mask.data(), phase,
                                                  unit_interval(r_type), unit_interval(r_arg));
                action = {static_cast<ActionType>(m.type), m.arg};
                log_prob = m.log_prob;
                if (controller == 0 && options.record) {
                    record.moves.push_back({seat, m.type, m.arg, m.log_prob});
                    record.obs.insert(record.obs.end(), w.obs.begin(), w.obs.end());
                    record.mask.insert(record.mask.end(), w.mask.begin(), w.mask.end());
                }
            }
        }
        if (controller == 0) ++record.decisions;
        if (options.trace) {
            record.trace.push_back({seat, static_cast<int8_t>(controller),
                                    static_cast<uint8_t>(idx(action.type)), action.arg, log_prob});
        }
        // Every controller only ever picks legal moves; checked anyway, since an illegal one
        // would corrupt the game silently in a release build.
        if (!is_legal(g.decision.mask, g.decision.phase, action)) {
            throw logic_error("rollout: controller " + to_string(controller) +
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

vector<GameRecord> run_rollout(const vector<const Network*>& nets, const vector<int8_t>& lineup,
                               const RolloutOptions& options) {
    if (nets.empty()) throw invalid_argument("run_rollout: need at least one net (the learner)");
    for (const Network* net : nets) {
        if (!net) throw invalid_argument("run_rollout: a net is null");
    }
    if (lineup.empty() || lineup.size() % NUM_PLAYERS != 0) {
        throw invalid_argument("run_rollout: the lineup needs 4 seats per game, got " +
                               to_string(lineup.size()) + " entries");
    }
    for (const int8_t id : lineup) {
        if (id < GREEDY_CONTROLLER || id >= static_cast<int>(nets.size())) {
            throw invalid_argument("run_rollout: controller id " + to_string(id) +
                                   " is not GREEDY (-2), RANDOM (-1) or a net 0.." +
                                   to_string(nets.size() - 1));
        }
    }
    if (options.threads < 1) {
        throw invalid_argument("run_rollout: threads must be at least 1, got " +
                               to_string(options.threads));
    }

    const int games = static_cast<int>(lineup.size() / NUM_PLAYERS);
    vector<GameRecord> records(games);
    atomic<int> next{0};
    exception_ptr error;
    mutex error_mutex;

    const auto work = [&] {
        try {
            Worker w;
            for (int i = next.fetch_add(1); i < games; i = next.fetch_add(1)) {
                play_game(i, nets, lineup.data() + static_cast<size_t>(i) * NUM_PLAYERS, options, w,
                          records[i]);
            }
        } catch (...) {
            const lock_guard<mutex> lock(error_mutex);
            if (!error) error = current_exception();
            next.store(games);  // the other workers stop after their current game
        }
    };

    const int threads = min(options.threads, games);
    vector<thread> pool;
    pool.reserve(threads - 1);
    for (int t = 1; t < threads; ++t) pool.emplace_back(work);
    work();  // the calling thread is worker 0
    for (thread& t : pool) t.join();
    if (error) rethrow_exception(error);
    return records;
}

}  // namespace catan
