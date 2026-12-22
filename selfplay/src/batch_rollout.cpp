// The lockstep batched rollout (see batch_rollout.h). Each worker keeps up to `batch` games in
// slots; every round it advances each game to its next network decision (bots and forced moves
// are played on the way), evaluates the waiting positions network by network in one forward
// pass each, samples, and applies. A finished game's slot takes the next game from a shared
// counter.

#include "catan/batch_rollout.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cmath>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

#include "catan/encode.h"
#include "catan/policy.h"
#include "catan/rng.h"
#include "catan/rollout.h"
#include "catan/rules.h"
#include "catan/sample.h"
#include "game.h"

using namespace std;

namespace catan {

using selfplay_detail::Game;

namespace {

using Clock = chrono::steady_clock;

double seconds(Clock::time_point a, Clock::time_point b) {
    return chrono::duration<double>(b - a).count();
}

struct Slot {
    int index = -1;  // game index, -1 when empty
    optional<Game> game;
    uint64_t key = 0;
    uint64_t n = 0;  // player decisions so far
    array<uint16_t, NUM_PLAYERS> steps{};
    bool waiting = false;  // at a network decision
};

class Worker {
public:
    Worker(const vector<const PositionEvaluator*>& evals, const vector<int8_t>& lineup,
           const BatchOptions& options, vector<BatchGame>& out, atomic<int>& next_group,
           int games)
        : evals_(evals), lineup_(lineup), options_(options), out_(out), next_group_(next_group),
          games_(games), seats_(rules_of(options.variant).num_players),
          slots_(static_cast<size_t>(options.batch)) {}

    // Takes groups from the shared counter until none is left.
    void run() {
        const auto t0 = Clock::now();
        const int group = options_.group > 0 ? options_.group : 4 * options_.batch;
        for (;;) {
            const int k = next_group_.fetch_add(1);
            const int64_t lo = static_cast<int64_t>(k) * group;
            if (k < 0 || lo >= games_) break;
            next_ = static_cast<int>(lo);
            end_ = static_cast<int>(min<int64_t>(lo + group, games_));
            run_group();
        }
        stats_.total_seconds = seconds(t0, Clock::now());
    }

    const BatchStats& stats() const { return stats_; }

private:
    // Plays games next_ .. end_ - 1 in the slots, in order: what each forward pass batches
    // depends only on the group, never on the threads.
    void run_group() {
        for (;;) {
            bool any = false;
            for (Slot& s : slots_) {
                // A game that ends here (a bot or forced move last) frees the slot for the next.
                for (;;) {
                    if (s.index < 0) load(s);
                    if (s.index < 0) break;
                    advance(s);
                    if (s.index >= 0) {
                        any = true;
                        break;
                    }
                }
            }
            if (!any) break;
            for (int c = 0; c < static_cast<int>(evals_.size()); ++c) evaluate(c);
        }
    }

    int controller(const Slot& s, uint8_t seat) const {
        return lineup_[static_cast<size_t>(s.index) * seats_ + seat];
    }

    void load(Slot& s) {
        if (next_ >= end_) return;
        const int i = next_++;
        s.index = i;
        s.game.emplace(options_.first_seed + static_cast<uint64_t>(i), options_.standard_board,
                       options_.variant);
        s.key = random_u64(options_.seed, ROLLOUT_STREAM, static_cast<uint64_t>(i));
        s.n = 0;
        s.steps.fill(0);
        s.waiting = false;
        if (options_.record) {
            BatchGame& r = out_[i];
            r.input.reserve(256 * recorded_input_bytes(*evals_[0], options_));
            r.mask.reserve(256 * static_cast<size_t>(evals_[0]->mask_layout().size()));
        }
    }

    // Plays forced moves and bot moves until a network must choose (waiting) or the game ends
    // (the slot is freed after its record is finished).
    void advance(Slot& s) {
        Game& g = *s.game;
        while (g.decision.kind == DecisionKind::PLAYER) {
            const uint8_t seat = g.decision.player;
            const int c = controller(s, seat);
            if (g.decision.n_legal == 1) {
                if (c == 0) ++out_[s.index].forced;
                play(s, nth_legal(g.decision.mask, g.decision.phase, 0));
                continue;
            }
            if (c == GREEDY_CONTROLLER) {
                const uint64_t rng = random_u64(g.seed, 100 + seat, g.state.pub.ply);
                play(s, greedy_->choose(g.board, g.state, g.decision, rng));
                continue;
            }
            if (c == RANDOM_CONTROLLER) {
                encode_mask(g.decision, mask_);
                play(s, uniform_legal_move(mask_.data(), g.state.pub.phase,
                                           random_u64(s.key, s.n, 0), random_u64(s.key, s.n, 1)));
                continue;
            }
            s.waiting = true;
            return;
        }
        finish(s);
    }

    void play(Slot& s, Action a) {
        Game& g = *s.game;
        if (!is_legal(g.decision.mask, g.decision.phase, a)) {
            throw logic_error("batch rollout: an illegal move in game " + to_string(s.index));
        }
        ++s.n;
        g.act(a);
    }

    void finish(Slot& s) {
        const Game& g = *s.game;
        BatchGame& r = out_[s.index];
        const PublicState& pub = g.state.pub;
        r.winner = g.winner == NONE ? int8_t{-1} : static_cast<int8_t>(g.winner);
        r.capped = ended_by_cap(g.board, pub);
        for (int p = 0; p < NUM_PLAYERS; ++p) {
            r.vp[p] = static_cast<uint8_t>(pub.public_vp[p] +
                                           g.state.hid.dev_held[p][idx(DevCard::VICTORY_POINT)]);
        }
        r.turns = pub.turn;
        r.actions = pub.actions;
        for (int v = 0; v < NUM_VERTICES; ++v) {
            const uint8_t x = pub.vertex[v];
            r.final_corner[v] = vertex_occupied(x)
                                    ? static_cast<uint8_t>(1 + 2 * vertex_owner(x) +
                                                           (vertex_is_city(x) ? 1 : 0))
                                    : uint8_t{0};
        }
        for (int e = 0; e < NUM_EDGES; ++e) {
            for (int p = 0; p < NUM_PLAYERS; ++p) {
                if (edge_set_has(pub.roads[p], e)) r.final_edge[e] = static_cast<uint8_t>(1 + p);
            }
        }
        s.index = -1;
        s.game.reset();
    }

    // One forward pass over every slot waiting on controller c.
    void evaluate(int c) {
        pending_.clear();
        for (int k = 0; k < static_cast<int>(slots_.size()); ++k) {
            const Slot& s = slots_[k];
            if (s.index >= 0 && s.waiting && controller(s, s.game->decision.player) == c) {
                pending_.push_back(k);
            }
        }
        const int n = static_cast<int>(pending_.size());
        if (n == 0) return;
        const PositionEvaluator& ev = *evals_[c];
        const size_t bytes = ev.input_bytes();
        inputs_.resize(bytes * n);
        masks_.resize(static_cast<size_t>(MASK_SIZE) * n);
        logits_.resize(static_cast<size_t>(MASK_SIZE) * n);
        values_.resize(n);

        const auto t0 = Clock::now();
        for (int j = 0; j < n; ++j) {
            const Game& g = *slots_[pending_[j]].game;
            const EvalPosition p{&g.board, &g.state, &g.belief, g.decision.player};
            ev.encode_input(p, inputs_.data() + bytes * j);
        }
        const auto t1 = Clock::now();
        for (int j = 0; j < n; ++j) {
            MaskBuffer m;
            encode_mask(slots_[pending_[j]].game->decision, m);
            copy(m.begin(), m.end(), masks_.begin() + static_cast<ptrdiff_t>(MASK_SIZE) * j);
        }
        const bool value = c == 0 && ev.has_value();
        const auto t2 = Clock::now();
        ev.forward(inputs_.data(), n, masks_.data(), logits_.data(), value ? values_.data() : nullptr,
                   scratch_);
        const auto t3 = Clock::now();
        stats_.encode_seconds += seconds(t0, t1);
        stats_.forward_seconds += seconds(t2, t3);
        stats_.positions += n;
        ++stats_.forwards;

        for (int j = 0; j < n; ++j) {
            Slot& s = slots_[pending_[j]];
            Game& g = *s.game;
            const Phase phase = g.state.pub.phase;
            const uint8_t* mask = masks_.data() + static_cast<size_t>(MASK_SIZE) * j;
            const SampledMove m = sample_move(logits_.data() + static_cast<size_t>(MASK_SIZE) * j,
                                              mask, phase, unit_interval(random_u64(s.key, s.n, 0)),
                                              unit_interval(random_u64(s.key, s.n, 1)));
            if (c == 0) {
                BatchGame& r = out_[s.index];
                ++r.decisions;
                if (options_.record) {
                    const uint8_t seat = g.decision.player;
                    const uint8_t* in = inputs_.data() + bytes * j;
                    if (options_.half_inputs) {
                        const size_t at = r.input.size();
                        const size_t count = bytes / sizeof(float);
                        r.input.resize(at + 2 * count);
                        for (size_t f = 0; f < count; ++f) {
                            float x;
                            memcpy(&x, in + sizeof(float) * f, sizeof x);
                            const uint16_t h = float_to_half(x);
                            memcpy(r.input.data() + at + 2 * f, &h, 2);
                        }
                    } else {
                        r.input.insert(r.input.end(), in, in + bytes);
                    }
                    const MaskLayout& layout = ev.mask_layout();
                    const size_t at = r.mask.size();
                    r.mask.resize(at + layout.size());
                    layout.from_engine(mask, r.mask.data() + at);
                    r.phase.push_back(static_cast<uint8_t>(phase));
                    r.seat.push_back(seat);
                    r.type.push_back(m.type);
                    r.arg.push_back(m.arg);
                    r.log_prob.push_back(m.log_prob);
                    r.value.push_back(value ? values_[j] : NAN);
                    r.step.push_back(s.steps[seat]++);
                    r.turn.push_back(g.state.pub.turn);
                }
            }
            s.waiting = false;
            play(s, {static_cast<ActionType>(m.type), m.arg});
        }
    }

    const vector<const PositionEvaluator*>& evals_;
    const vector<int8_t>& lineup_;
    const BatchOptions& options_;
    vector<BatchGame>& out_;
    atomic<int>& next_group_;
    int games_;
    int next_ = 0, end_ = 0;  // the current group's next game and end
    int seats_;
    vector<Slot> slots_;
    unique_ptr<Policy> greedy_ = make_greedy_policy();
    EvalScratch scratch_;
    MaskBuffer mask_{};
    vector<int> pending_;
    vector<uint8_t> inputs_;
    vector<uint8_t> masks_;
    vector<float> logits_;
    vector<float> values_;
    BatchStats stats_;
};

}  // namespace

uint16_t float_to_half(float x) {
    uint32_t f;
    memcpy(&f, &x, sizeof f);
    const uint32_t sign = (f >> 16) & 0x8000u;
    const uint32_t abs = f & 0x7fffffffu;
    if (abs >= 0x7f800000u) {  // inf or NaN
        return static_cast<uint16_t>(sign | 0x7c00u | (abs > 0x7f800000u ? 0x200u : 0u));
    }
    if (abs >= 0x477ff000u) return static_cast<uint16_t>(sign | 0x7c00u);  // rounds past 65504
    if (abs < 0x38800000u) {  // below the smallest normal half: a subnormal (or zero)
        // value = abs as float; half subnormal unit = 2^-24.
        float a;
        memcpy(&a, &abs, sizeof a);
        const float scaled = a * 16777216.0f;  // exact (power of two)
        // round to nearest even
        const float r = nearbyintf(scaled);  // default rounding mode: to nearest even
        return static_cast<uint16_t>(sign | static_cast<uint32_t>(r));
    }
    // Normal: rebias the exponent (127 -> 15), round the 23-bit mantissa to 10 bits.
    const uint32_t mant = abs & 0x7fffffu;
    uint32_t h = ((abs >> 23) - 112) << 10 | (mant >> 13);
    const uint32_t rest = mant & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) ++h;  // may carry into the exponent
    return static_cast<uint16_t>(sign | h);
}

size_t recorded_input_bytes(const PositionEvaluator& learner, const BatchOptions& options) {
    return options.half_inputs ? learner.input_bytes() / 2 : learner.input_bytes();
}

vector<BatchGame> run_batch_rollout(const vector<const PositionEvaluator*>& evaluators,
                                    const vector<int8_t>& lineup, const BatchOptions& options,
                                    BatchStats* stats) {
    if (evaluators.empty()) {
        throw invalid_argument("run_batch_rollout: need at least one evaluator (the learner)");
    }
    for (const PositionEvaluator* e : evaluators) {
        if (!e) throw invalid_argument("run_batch_rollout: an evaluator is null");
    }
    const size_t seats = rules_of(options.variant).num_players;
    if (lineup.empty() || lineup.size() % seats != 0) {
        throw invalid_argument("run_batch_rollout: the lineup needs " + to_string(seats) +
                               " seats per game, got " + to_string(lineup.size()) + " entries");
    }
    for (const int8_t id : lineup) {
        if (id < GREEDY_CONTROLLER || id >= static_cast<int>(evaluators.size())) {
            throw invalid_argument("run_batch_rollout: controller id " + to_string(id) +
                                   " is not GREEDY (-2), RANDOM (-1) or an evaluator 0.." +
                                   to_string(evaluators.size() - 1));
        }
    }
    if (options.half_inputs && evaluators[0]->input_kind() != InputKind::GRAPH) {
        throw invalid_argument("run_batch_rollout: half_inputs needs a float (graph) input");
    }
    if (options.threads < 1 || options.batch < 1 || options.group < 0) {
        throw invalid_argument(
            "run_batch_rollout: threads and batch must be at least 1, group at least 0");
    }

    const int games = static_cast<int>(lineup.size() / seats);
    vector<BatchGame> records(games);
    atomic<int> next{0};
    exception_ptr error;
    mutex lock;
    BatchStats total;

    const auto work = [&] {
        try {
            Worker w(evaluators, lineup, options, records, next, games);
            w.run();
            const lock_guard<mutex> g(lock);
            const BatchStats& s = w.stats();
            total.encode_seconds += s.encode_seconds;
            total.forward_seconds += s.forward_seconds;
            total.total_seconds += s.total_seconds;
            total.positions += s.positions;
            total.forwards += s.forwards;
        } catch (...) {
            const lock_guard<mutex> g(lock);
            if (!error) error = current_exception();
            next.store(games + 1);
        }
    };
    const int64_t group = options.group > 0 ? options.group : 4 * int64_t{options.batch};
    const int threads = static_cast<int>(min<int64_t>(options.threads, (games + group - 1) / group));
    vector<thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (thread& t : pool) t.join();
    if (error) rethrow_exception(error);
    if (stats) *stats = total;
    return records;
}

}  // namespace catan
