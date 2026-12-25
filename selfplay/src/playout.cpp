// Playouts in bulk (see playout.h). Each worker keeps `batch` playouts in slots; every round it
// gathers the positions they wait on, evaluates them in one forward pass and plays each on to its
// next choice. A finished slot takes the next playout from a shared counter.

#include "catan/playout.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>

#include "catan/batch_rollout.h"
#include "catan/chance.h"
#include "catan/encode.h"
#include "catan/mask.h"
#include "catan/rng.h"
#include "catan/rules.h"
#include "catan/sample.h"

using namespace std;

namespace catan {

namespace {

struct Slot {
    int64_t index = -1;  // job * samples + sample, -1 when idle
    const PlayoutJob* job = nullptr;
    GameState state{};
    BeliefState belief{};
    Decision decision{};
    uint64_t key = 0;
    size_t next_horizon = 0;
    int evaluations = 0;
    uint64_t searches = 0;
    size_t row = 0;  // where this round's forward pass has its (first) position
    unique_ptr<Search> search;  // null: the network's top moves
};

// Applies chance until a player decides or the game is over.
void resolve(const Board& board, GameState& s, BeliefState& b, Decision& d, uint64_t key) {
    d = next_decision(board, s);
    while (d.kind == DecisionKind::CHANCE) {
        observe(b, s.pub, apply_chance(board, s, sample_chance(d.chance, s, key)));
        d = next_decision(board, s);
    }
}

class Worker {
public:
    Worker(const PositionEvaluator& net, const PositionEvaluator& served,
           const vector<PlayoutJob>& jobs, const PlayoutOptions& options, bool local,
           atomic<int64_t>& next, PlayoutResults& out)
        : net_(net), served_(served), jobs_(jobs), options_(options), local_(local), next_(next),
          out_(out), slots_(static_cast<size_t>(options.batch)) {
        if (options.search.simulations >= 2) {
            for (Slot& s : slots_) s.search = make_unique<Search>(net, options.search);
        }
    }

    void run() {
        for (Slot& s : slots_) {
            if (load(s)) advance(s);
        }
        while (round()) {
        }
    }

    int64_t rows() const { return rows_; }

private:
    // Whether playout i is this worker's group's (local_sixteenths).
    bool mine(int64_t i) const {
        const int64_t sample = options_.first_sample + i % options_.samples;
        return !options_.forward || local_ == (sample % 16 < options_.local_sixteenths);
    }

    bool load(Slot& s) {
        const auto samples = static_cast<int64_t>(options_.samples);
        const int64_t total = static_cast<int64_t>(jobs_.size()) * samples;
        int64_t i = next_.fetch_add(1);
        while (i < total && !mine(i)) i = next_.fetch_add(1);
        s.index = -1;
        if (i >= total) return false;
        s.index = i;
        s.job = &jobs_[static_cast<size_t>(i / samples)];
        s.key = random_u64(random_u64(options_.seed, PLAYOUT_STREAM, s.job->stream), 0,
                           static_cast<uint64_t>(options_.first_sample + i % samples));
        s.state = resample_hidden(*s.job->board, s.job->state, s.job->belief, s.job->seat, s.key);
        s.belief = resampled_belief(s.job->belief, s.state, s.job->seat);
        s.next_horizon = 0;
        s.evaluations = 0;
        s.searches = 0;
        s.decision = next_decision(*s.job->board, s.state);
        for (const Action a : s.job->first) play(s, a);
        return true;
    }

    void play(Slot& s, Action a) {
        observe(s.belief, s.state.pub, apply(*s.job->board, s.state, a));
        resolve(*s.job->board, s.state, s.belief, s.decision, s.key);
    }

    // To the slot's next choice, taking further playouts as they end; idle when none is left.
    void advance(Slot& s) {
        for (;;) {
            if (s.decision.kind == DecisionKind::TERMINAL) {
                const uint8_t w = winner(*s.job->board, s.state.pub);
                finish(s, w == NONE ? 0.5f : w == s.job->seat ? 1.0f : 0.0f);
                if (!load(s)) return;
            } else if (s.decision.n_legal == 1) {
                play(s, nth_legal(s.decision.mask, s.decision.phase, 0));
            } else {
                if (s.search) {
                    s.search->start(*s.job->board, s.state, s.belief, s.decision,
                                    random_u64(s.key, 1, s.searches++));
                }
                return;
            }
        }
    }

    void finish(Slot& s, float result) {
        const size_t h = options_.horizons.size(), i = static_cast<size_t>(s.index);
        out_.result[i] = result;
        for (; s.next_horizon < h; ++s.next_horizon) out_.value[i * h + s.next_horizon] = result;
        out_.evaluations[i] = s.evaluations;
    }

    // Records the slot's network input if its first horizon is reached here (see `record`).
    void record(const Slot& s, const uint8_t* input) {
        const auto k = static_cast<size_t>(s.index % options_.samples);
        if (k >= static_cast<size_t>(options_.record) || s.next_horizon > 0 ||
            s.state.pub.turn < s.job->state.pub.turn + options_.horizons[0]) {
            return;
        }
        const size_t row = static_cast<size_t>(s.index / options_.samples) *
                               static_cast<size_t>(options_.record) + k;
        const size_t width = net_.input_bytes() / sizeof(float);
        for (size_t f = 0; f < width; ++f) {
            float x;
            memcpy(&x, input + sizeof(float) * f, sizeof x);
            out_.input[row * width + f] = float_to_half(x);
        }
        out_.input_mine[row] = s.decision.player == s.job->seat ? 1 : 0;
    }

    // Records the horizons reached at the slot's decision, whose player's P(win) is `win`; true
    // if the playout ends here.
    bool reached(Slot& s, double win) {
        const size_t h = options_.horizons.size();
        const float v = static_cast<float>(s.decision.player == s.job->seat ? win : 1 - win);
        while (s.next_horizon < h && s.state.pub.turn >= s.job->state.pub.turn +
                                                             options_.horizons[s.next_horizon]) {
            out_.value[static_cast<size_t>(s.index) * h + s.next_horizon++] = v;
        }
        if (options_.to_end || s.next_horizon < h) return false;
        finish(s, v);
        return true;
    }

    // One forward pass for every running slot; false when none runs.
    bool round() {
        const size_t bytes = net_.input_bytes();
        const auto width = static_cast<size_t>(MASK_SIZE);
        size_t most = 0;
        for (const Slot& s : slots_) {
            if (s.index >= 0) most += s.search ? s.search->requests().size() : 1;
        }
        if (most == 0) return false;
        inputs_.resize(most * bytes);
        size_t rows = 0;
        seen_.clear();
        for (Slot& s : slots_) {
            if (s.index < 0) continue;
            s.row = rows;
            if (s.search) {
                for (const EvalPosition& p : s.search->requests()) {
                    net_.encode_input(p, inputs_.data() + bytes * rows++);
                }
            } else {
                uint8_t* input = inputs_.data() + bytes * rows;
                net_.encode_input({s.job->board, &s.state, &s.belief, s.decision.player}, input);
                const string_view key(reinterpret_cast<const char*>(input), bytes);
                const auto [it, fresh] = seen_.try_emplace(key, rows);
                s.row = it->second;
                rows += fresh;
            }
        }
        rows_ += static_cast<int64_t>(rows);
        logits_.resize(rows * width);
        values_.resize(rows);
        served_.forward(inputs_.data(), static_cast<int>(rows), nullptr, logits_.data(),
                        values_.data(), scratch_);
        for (Slot& s : slots_) {
            if (s.index < 0) continue;
            const float* logits = logits_.data() + width * s.row;
            const float* values = values_.data() + s.row;
            Action a;
            double win;
            if (s.search) {
                s.search->answer(logits, values);
                if (!s.search->done()) continue;
                const SearchResult& r = s.search->result();
                s.evaluations += r.evaluations;
                a = r.action;
                win = r.root_value;
            } else {
                if (options_.record > 0) record(s, inputs_.data() + bytes * s.row);
                ++s.evaluations;
                encode_mask(s.decision, mask_);
                a = top_move(logits, mask_.data(), s.decision.phase);
                win = clamp(static_cast<double>(*values), 0.0, 1.0);
            }
            if (reached(s, win)) {
                if (!load(s)) continue;
            } else {
                play(s, a);
            }
            advance(s);
        }
        return true;
    }

    const PositionEvaluator& net_;
    const PositionEvaluator& served_;
    const vector<PlayoutJob>& jobs_;
    const PlayoutOptions& options_;
    bool local_;
    atomic<int64_t>& next_;
    PlayoutResults& out_;
    vector<Slot> slots_;
    EvalScratch scratch_;
    MaskBuffer mask_{};
    vector<uint8_t> inputs_;
    unordered_map<string_view, size_t> seen_;  // this round's inputs -> row (keys into inputs_)
    int64_t rows_ = 0;
    vector<float> logits_;
    vector<float> values_;
};

void check(const PositionEvaluator& net, const vector<PlayoutJob>& jobs,
           const PlayoutOptions& o) {
    if (o.samples < 1 || o.first_sample < 0) {
        throw invalid_argument("run_playouts: samples must be >= 1 and first_sample >= 0");
    }
    if (o.threads < 1 || o.batch < 1 || o.max_batch < 1) {
        throw invalid_argument("run_playouts: threads, batch and max_batch must be >= 1");
    }
    if (o.local_sixteenths < 0 || o.local_sixteenths > 15 || o.local_threads < 1) {
        throw invalid_argument(
            "run_playouts: local_sixteenths must be 0 .. 15, local_threads >= 1");
    }
    if (!net.has_value()) throw invalid_argument("run_playouts: needs a value head");
    if (!is_sorted(o.horizons.begin(), o.horizons.end()) ||
        (!o.horizons.empty() && o.horizons[0] < 0)) {
        throw invalid_argument("run_playouts: horizons must be ascending and >= 0");
    }
    if (!o.to_end && o.horizons.empty()) {
        throw invalid_argument("run_playouts: to_end = false needs a horizon");
    }
    if (o.record < 0 || o.record > o.samples) {
        throw invalid_argument("run_playouts: record must be 0 .. samples");
    }
    if (o.record > 0 && (o.horizons.empty() || o.search.simulations >= 2 ||
                         net.input_kind() != InputKind::GRAPH)) {
        throw invalid_argument("run_playouts: record needs a horizon, a graph network and no search");
    }
    if (o.search.simulations < 0) throw invalid_argument("run_playouts: simulations >= 0");
    if (o.search.simulations >= 2) Search checked(net, o.search);
    for (const PlayoutJob& job : jobs) {
        if (!job.board || job.board->rules.num_players != 2 || job.seat > 1) {
            throw invalid_argument("run_playouts: needs positions of a 2-player game");
        }
        GameState s = job.state;
        BeliefState b = job.belief;
        Decision d = next_decision(*job.board, s);
        for (size_t i = 0; i < job.first.size(); ++i) {
            const Action a = job.first[i];
            // Moves of the seat itself are legal in every deal or in none.
            if (d.kind != DecisionKind::PLAYER || d.player != job.seat ||
                !is_legal(d.mask, d.phase, a)) {
                throw invalid_argument("run_playouts: an illegal first move");
            }
            observe(b, s.pub, apply(*job.board, s, a));
            d = next_decision(*job.board, s);
            if (d.kind == DecisionKind::CHANCE && i + 1 < job.first.size()) {
                throw invalid_argument("run_playouts: chance between the first moves");
            }
        }
    }
}

}  // namespace

PlayoutResults run_playouts(const PositionEvaluator& net, const vector<PlayoutJob>& jobs,
                            const PlayoutOptions& options) {
    check(net, jobs, options);
    const size_t total = jobs.size() * static_cast<size_t>(options.samples);
    PlayoutResults out;
    out.result.resize(total);
    out.value.resize(total * options.horizons.size());
    out.evaluations.resize(total);
    const size_t recorded = jobs.size() * static_cast<size_t>(options.record);
    out.input.resize(recorded * (net.input_bytes() / sizeof(float)));
    out.input_mine.resize(recorded, NONE);
    if (total == 0) return out;

    atomic<int64_t> next{0}, local_next{0};
    optional<ServedEvaluator> served;
    if (options.forward) served.emplace(net, options.max_batch);
    exception_ptr error;
    mutex lock;
    const auto work = [&](bool local) {
        try {
            Worker w(net, served && !local ? static_cast<const PositionEvaluator&>(*served) : net,
                     jobs, options, local, local ? local_next : next, out);
            w.run();
            const lock_guard<mutex> g(lock);
            out.rows += w.rows();
        } catch (...) {
            const lock_guard<mutex> g(lock);
            if (!error) error = current_exception();
            next.store(static_cast<int64_t>(total));
            local_next.store(static_cast<int64_t>(total));
        }
        if (served && !local) served->worker_done();
    };
    vector<thread> pool;
    if (served) {
        for (int t = 0; t < options.threads; ++t) pool.emplace_back(work, false);
        if (options.local_sixteenths > 0) {
            for (int t = 0; t < options.local_threads; ++t) pool.emplace_back(work, true);
        }
        exception_ptr failure;  // the forward's own error, rather than the workers' echo of it
        try {
            served->serve(options.forward, options.threads);
        } catch (...) {
            failure = current_exception();
        }
        for (thread& t : pool) t.join();
        if (failure) rethrow_exception(failure);
    } else {
        for (int t = 1; t < options.threads; ++t) pool.emplace_back(work, false);
        work(false);
        for (thread& t : pool) t.join();
    }
    if (error) rethrow_exception(error);
    return out;
}

}  // namespace catan
