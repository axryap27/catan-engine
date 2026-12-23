// Search self-play (see az.h). Each worker keeps `batch` games in slots, each slot with a full
// and a fast Search driven in steps; every round it gathers the positions the slots' searches
// wait on, evaluates them in one forward pass, and hands each search its answers. A search that
// finishes plays its move, and the slot's game advances to its next choice (or the slot takes the
// next game from a shared counter) and starts the next search at once, so its first requests
// join the next round. Once the games have all started, slots pass between the workers (Handover).

#include "catan/az.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

#include "catan/batch_rollout.h"
#include "catan/encode.h"
#include "catan/expert.h"
#include "catan/rng.h"
#include "catan/rules.h"
#include "catan/sample.h"
#include "game.h"

using namespace std;

namespace catan {

using selfplay_detail::Game;

namespace {

// engine (encode.h's MASK_SIZE entries) -> layout. An engine entry with mass but no place in the
// layout would be a move the net cannot express; masks catch that first
// (MaskLayout::from_engine), this is the target's check.
void to_layout(const float* engine, const MaskLayout& layout, float* out) {
    for (int i = 0; i < layout.size(); ++i) out[i] = engine[layout.engine_index(i)];
    double kept = 0, all = 0;
    for (int k = 0; k < MASK_SIZE; ++k) {
        all += fabs(engine[k]);
        if (layout.index_of(k) >= 0) kept += fabs(engine[k]);
    }
    if (kept + 1e-6 < all) {
        throw logic_error("az: weight on a move the layout cannot express");
    }
}

}  // namespace

void visit_target_in_layout(const SearchResult& result, Phase phase, const MaskLayout& layout,
                            float* target) {
    float engine[MASK_SIZE];
    visit_target(result, phase, engine);
    to_layout(engine, layout, target);
}

void root_in_layout(const SearchResult& result, Phase phase, const MaskLayout& layout,
                    float* logits, float* q) {
    float l[MASK_SIZE] = {}, v[MASK_SIZE] = {};
    array<double, NUM_ACTION_TYPES> top, log_type{};
    top.fill(-INFINITY);
    for (const RootMove& m : result.root) {
        double& t = top[idx(m.action.type)];
        t = max(t, m.log_prior);
    }
    for (const RootMove& m : result.root) {
        const int t = idx(m.action.type);
        log_type[t] += exp(m.log_prior - top[t]);
    }
    for (int t = 0; t < NUM_ACTION_TYPES; ++t) {
        if (log_type[t] <= 0) continue;
        log_type[t] = top[t] + log(log_type[t]);
        l[MASK_TYPE + t] = static_cast<float>(log_type[t]);
    }
    for (const RootMove& m : result.root) {
        const int t = idx(m.action.type);
        const ArgSection s = arg_section(phase, t);
        if (s.size == 0) {
            v[MASK_TYPE + t] = static_cast<float>(m.q);
        } else {
            l[s.offset + m.action.arg] = static_cast<float>(m.log_prior - log_type[t]);
            v[s.offset + m.action.arg] = static_cast<float>(m.q);
        }
    }
    to_layout(l, layout, logits);
    to_layout(v, layout, q);
}

namespace {

using Clock = chrono::steady_clock;

double seconds(Clock::time_point a, Clock::time_point b) {
    return chrono::duration<double>(b - a).count();
}

struct Slot {
    int index = -1;  // game index, -1 when empty
    optional<Game> game;
    unique_ptr<Search> full, fast, setup;
    Search* active = nullptr;  // the search in progress, if any
    bool is_full = false;
    uint64_t key = 0;
    uint64_t n = 0;  // player decisions so far
    array<uint16_t, NUM_PLAYERS> steps{};
};

// Games in progress on their way from one worker to another, once no new game is left. A slot's
// searches read its own game and the net's encoding, neither of which depends on the worker, so
// any worker can carry a slot on.
class Handover {
public:
    explicit Handover(int workers) : workers_(workers) {}

    // Called by a worker between rounds with its running slots: takes slots others left, or
    // leaves some of its own. room: how many it would like to run; 0 for a worker on the served
    // forward, which gives to those below theirs. A worker with none is given half of another's
    // first. wanted is the caller's to keep between calls (0 at first). Blocks while the worker
    // has no slot and others still do; false once nobody has one, or after stop().
    bool exchange(vector<unique_ptr<Slot>>& mine, int room, int& wanted) {
        unique_lock<mutex> lock(mu_);
        want_ -= wanted;
        wanted = 0;
        while (mine.empty()) {
            if (stopped_) return false;
            if (!pool_.empty()) {
                take(mine, max(1, static_cast<int>(pool_.size()) / (idle_ + 1)));
                break;
            }
            if (++idle_ == workers_) {
                stopped_ = true;
                changed_.notify_all();
                return false;
            }
            changed_.wait(lock, [&] { return stopped_ || !pool_.empty(); });
            --idle_;
        }
        if (stopped_) return false;
        const auto n = static_cast<int>(mine.size());
        const auto left = static_cast<int>(pool_.size());
        int give = idle_ > left ? n / 2 : 0;
        if (room == 0) give = max(give, min(n - 1, want_ - left));
        if (give > 0) {
            for (int i = 0; i < give; ++i) {
                pool_.push_back(std::move(mine.back()));
                mine.pop_back();
            }
            changed_.notify_all();
        } else {
            take(mine, min(room - n, left - idle_));
        }
        wanted = max(0, room - static_cast<int>(mine.size()));
        want_ += wanted;
        return true;
    }

    void stop() {
        const lock_guard<mutex> lock(mu_);
        stopped_ = true;
        changed_.notify_all();
    }

private:
    void take(vector<unique_ptr<Slot>>& mine, int n) {
        for (; n > 0; --n) {
            mine.push_back(std::move(pool_.back()));
            pool_.pop_back();
        }
    }

    mutex mu_;
    condition_variable changed_;
    vector<unique_ptr<Slot>> pool_;
    int workers_;
    int idle_ = 0;  // workers waiting for a slot
    int want_ = 0;  // slots the running workers are short of
    bool stopped_ = false;
};

// A worker's part in a ServedEvaluator's count of workers, given up exactly once.
struct Serving {
    ServedEvaluator* eval;
    void leave() {
        if (eval) eval->worker_done();
        eval = nullptr;
    }
    ~Serving() { leave(); }
};

class Worker {
public:
    // base encodes and evaluates; served.eval, if any, evaluates in its place until too few games
    // are left for it.
    Worker(const PositionEvaluator& base, Serving& served, const AzOptions& options,
           vector<AzGame>& out, atomic<int>& next, int games, int batch, Handover& handover)
        : net_(base), served_(served), options_(options), out_(out), next_(next), games_(games),
          handover_(handover), layout_(base.mask_layout()) {
        SearchConfig fast = options.search;
        fast.simulations = options.fast_simulations;
        if (!options.fast_noise) fast.root_noise = fast.gumbel_scale = 0;
        SearchConfig setup = options.search;
        setup.simulations *= options.setup_multiplier;
        for (int k = 0; k < batch; ++k) {
            auto s = make_unique<Slot>();
            s->full = make_unique<Search>(base, options.search);
            if (options.fast_simulations > 0) s->fast = make_unique<Search>(base, fast);
            if (options.setup_multiplier > 1) s->setup = make_unique<Search>(base, setup);
            slots_.push_back(std::move(s));
        }
    }

    void run() {
        const auto t0 = Clock::now();
        for (auto& s : slots_) prepare(*s);
        int wanted = 0;
        for (;;) {
            if (options_.stop_after > 0 && seconds(t0, Clock::now()) > options_.stop_after) {
                handover_.stop();
                break;
            }
            if (next_.load() >= games_) {
                erase_if(slots_, [](const unique_ptr<Slot>& s) { return !s->active; });
                if (served_.eval && static_cast<int>(slots_.size()) < options_.served_min) {
                    served_.leave();
                }
                const int room = served_.eval       ? 0
                                 : options_.forward ? options_.local_batch
                                                    : options_.batch;
                if (!handover_.exchange(slots_, room, wanted)) break;
            }
            size_t rows = 0;
            for (const auto& s : slots_) {
                if (s->active) rows += s->active->requests().size();
            }
            if (rows > 0) evaluate(rows);
        }
        stats_.total_seconds = seconds(t0, Clock::now());
    }

    const AzStats& stats() const { return stats_; }

private:
    // Takes games and plays forced moves until the slot's game has a search waiting on the
    // network, or there is no game left for it.
    void prepare(Slot& s) {
        for (;;) {
            if (s.index < 0 && !load(s)) return;
            Game& g = *s.game;
            if (g.decision.kind != DecisionKind::PLAYER) {
                finish(s);
                continue;
            }
            if (g.decision.n_legal == 1) {
                ++out_[s.index].forced;
                play(s, nth_legal(g.decision.mask, g.decision.phase, 0));
                continue;
            }
            const bool setup = g.state.pub.phase == Phase::SETUP;
            s.is_full = !s.fast || (setup && options_.setup_multiplier > 1) ||
                        unit_interval(random_u64(s.key, s.n, 0)) < options_.full_fraction;
            s.active = !s.is_full ? s.fast.get() : setup && s.setup ? s.setup.get() : s.full.get();
            s.active->start(g.board, g.state, g.belief, g.decision, random_u64(s.key, s.n, 1));
            if (!s.active->done()) return;
            complete(s);  // never with >= 2 simulations, but cheap to allow
        }
    }

    bool load(Slot& s) {
        const int i = next_.fetch_add(1);
        if (i >= games_) return false;
        s.index = i;
        s.game.emplace(options_.first_seed + static_cast<uint64_t>(i), options_.standard_board,
                       options_.variant);
        s.key = random_u64(options_.seed, AZ_STREAM, static_cast<uint64_t>(i));
        s.n = 0;
        s.steps.fill(0);
        s.active = nullptr;
        return true;
    }

    void play(Slot& s, Action a) {
        Game& g = *s.game;
        if (!is_legal(g.decision.mask, g.decision.phase, a)) {
            throw logic_error("az selfplay: an illegal move in game " + to_string(s.index));
        }
        ++s.n;
        g.act(a);
    }

    void finish(Slot& s) {
        const Game& g = *s.game;
        AzGame& r = out_[s.index];
        const PublicState& pub = g.state.pub;
        r.winner = g.winner == NONE ? int8_t{-1} : static_cast<int8_t>(g.winner);
        r.capped = ended_by_cap(g.board, pub);
        for (int p = 0; p < NUM_PLAYERS; ++p) {
            r.vp[p] = static_cast<uint8_t>(pub.public_vp[p] +
                                           g.state.hid.dev_held[p][idx(DevCard::VICTORY_POINT)]);
        }
        r.turns = pub.turn;
        r.actions = pub.actions;
        s.index = -1;
        s.game.reset();
        s.active = nullptr;
    }

    // The move from a finished search: the search's own, or drawn by visits^(1/T) early on.
    Action choose(const Slot& s, const SearchResult& r) const {
        const Game& g = *s.game;
        if (options_.temperature_turns <= 0 || g.state.pub.turn >= options_.temperature_turns ||
            r.root.empty()) {
            return r.action;
        }
        uint32_t top = 0;
        for (const RootMove& m : r.root) top = max(top, m.visits);
        if (top == 0) return r.action;
        const double inv = 1.0 / options_.temperature;
        double total = 0;
        for (const RootMove& m : r.root) {
            if (m.visits) total += pow(static_cast<double>(m.visits) / top, inv);
        }
        const double target = unit_interval(random_u64(s.key, s.n, 2)) * total;
        double cum = 0;
        Action pick = r.action;
        for (const RootMove& m : r.root) {
            if (!m.visits) continue;
            pick = m.action;
            cum += pow(static_cast<double>(m.visits) / top, inv);
            if (cum >= target) break;
        }
        return pick;
    }

    void record(Slot& s, const SearchResult& r, Action played) {
        Game& g = *s.game;
        AzGame& out = out_[s.index];
        const uint8_t seat = g.decision.player;
        const Phase phase = g.state.pub.phase;
        const size_t bytes = net_.input_bytes();
        row_.resize(bytes);
        const EvalPosition p{&g.board, &g.state, &g.belief, seat};
        net_.encode_input(p, row_.data());
        if (options_.half_inputs) {
            const size_t count = bytes / sizeof(float);
            const size_t at = out.input.size();
            out.input.resize(at + 2 * count);
            for (size_t f = 0; f < count; ++f) {
                float x;
                memcpy(&x, row_.data() + sizeof(float) * f, sizeof x);
                const uint16_t h = float_to_half(x);
                memcpy(out.input.data() + at + 2 * f, &h, 2);
            }
        } else {
            out.input.insert(out.input.end(), row_.begin(), row_.end());
        }
        encode_mask(g.decision, mask_);
        const size_t m = static_cast<size_t>(layout_.size());
        size_t at = out.mask.size();
        out.mask.resize(at + m);
        layout_.from_engine(mask_.data(), out.mask.data() + at);
        at = out.target.size();
        out.target.resize(at + m);
        visit_target_in_layout(r, phase, layout_, out.target.data() + at);
        improved_target(r, phase, engine_.data());
        for (vector<float>* v : {&out.logits, &out.q, &out.improved}) v->resize(at + m);
        to_layout(engine_.data(), layout_, out.improved.data() + at);
        root_in_layout(r, phase, layout_, out.logits.data() + at, out.q.data() + at);
        double visits = 0, value = 0, played_q = NAN;
        for (const RootMove& mv : r.root) {
            if (mv.action.type == played.type && mv.action.arg == played.arg) played_q = mv.q;
            visits += mv.visits;
            value += mv.visits * mv.value[seat];
        }
        out.phase.push_back(static_cast<uint8_t>(phase));
        out.seat.push_back(seat);
        out.type.push_back(static_cast<uint8_t>(idx(played.type)));
        out.arg.push_back(played.arg);
        out.full.push_back(s.is_full ? 1 : 0);
        out.root_value.push_back(visits > 0 ? static_cast<float>(value / visits) : NAN);
        out.played_q.push_back(static_cast<float>(played_q));
        out.net_value.push_back(static_cast<float>(r.root_value));
        out.step.push_back(s.steps[seat]++);
        out.turn.push_back(g.state.pub.turn);
    }

    void complete(Slot& s) {
        const SearchResult& r = s.active->result();
        AzGame& out = out_[s.index];
        ++out.searches;
        if (s.is_full) ++out.full_searches;
        out.simulations += r.simulations;
        out.evaluations += r.evaluations;
        const Action a = choose(s, r);
        if (options_.record && (s.is_full || options_.record_fast)) record(s, r, a);
        s.active = nullptr;
        play(s, a);
    }

    // One forward pass over every waiting search's requests, then the answers.
    void evaluate(size_t rows) {
        const size_t bytes = net_.input_bytes();
        inputs_.resize(bytes * rows);
        logits_.resize(static_cast<size_t>(MASK_SIZE) * rows);
        values_.resize(rows);
        const auto t0 = Clock::now();
        size_t j = 0;
        for (const auto& s : slots_) {
            if (!s->active) continue;
            for (const EvalPosition& p : s->active->requests()) {
                net_.encode_input(p, inputs_.data() + bytes * j++);
            }
        }
        const auto t1 = Clock::now();
        const PositionEvaluator& eval = served_.eval ? *served_.eval : net_;
        eval.forward(inputs_.data(), static_cast<int>(rows), nullptr, logits_.data(),
                     values_.data(), scratch_);
        const auto t2 = Clock::now();
        stats_.encode_seconds += seconds(t0, t1);
        stats_.forward_seconds += seconds(t1, t2);
        stats_.positions += static_cast<int64_t>(rows);
        ++stats_.forwards;
        j = 0;
        for (const auto& slot : slots_) {
            Slot& s = *slot;
            if (!s.active) continue;
            const size_t n = s.active->requests().size();
            s.active->answer(logits_.data() + static_cast<size_t>(MASK_SIZE) * j,
                             values_.data() + j);
            j += n;
            if (s.active->done()) {
                complete(s);
                prepare(s);
            }
        }
    }

    const PositionEvaluator& net_;
    Serving& served_;
    const AzOptions& options_;
    vector<AzGame>& out_;
    atomic<int>& next_;
    int games_;
    Handover& handover_;
    const MaskLayout& layout_;
    vector<unique_ptr<Slot>> slots_;
    EvalScratch scratch_;
    MaskBuffer mask_{};
    array<float, MASK_SIZE> engine_{};
    vector<uint8_t> inputs_;
    vector<uint8_t> row_;
    vector<float> logits_;
    vector<float> values_;
    AzStats stats_;
};

}  // namespace

vector<AzGame> run_az_selfplay(const PositionEvaluator& net, int games, const AzOptions& options,
                               AzStats* stats) {
    if (games < 1) throw invalid_argument("run_az_selfplay: games must be at least 1");
    if (options.threads < 1 || options.batch < 1) {
        throw invalid_argument("run_az_selfplay: threads and batch must be at least 1");
    }
    if (options.search.simulations < 2) {
        throw invalid_argument("run_az_selfplay: simulations must be at least 2 (a real search)");
    }
    if (options.fast_simulations < 0 || options.fast_simulations == 1) {
        throw invalid_argument("run_az_selfplay: fast_simulations must be 0 (off) or >= 2");
    }
    if (!(options.full_fraction >= 0 && options.full_fraction <= 1)) {
        throw invalid_argument("run_az_selfplay: full_fraction must be in [0, 1]");
    }
    if (options.temperature_turns > 0 && !(options.temperature > 0)) {
        throw invalid_argument("run_az_selfplay: temperature must be > 0");
    }
    if (options.temperature_turns > 0 && options.search.root == RootMode::GUMBEL) {
        throw invalid_argument("run_az_selfplay: a Gumbel root explores by its own draws; "
                               "temperature_turns must be 0");
    }
    if (options.setup_multiplier < 1 ||
        options.setup_multiplier > (1 << 24) / options.search.simulations) {
        throw invalid_argument("run_az_selfplay: setup_multiplier must be >= 1, and the setup "
                               "searches at most 2^24 simulations");
    }
    if (options.served_min < 0) throw invalid_argument("run_az_selfplay: served_min >= 0");
    if (options.local_threads < 0 || options.local_batch < 1 || options.max_batch < 1) {
        throw invalid_argument("run_az_selfplay: local_threads >= 0, local_batch and max_batch "
                               ">= 1");
    }
    if (options.half_inputs && net.input_kind() != InputKind::GRAPH) {
        throw invalid_argument("run_az_selfplay: half_inputs needs a float (graph) input");
    }
    if (options.first_seed > (uint64_t{1} << 63) - static_cast<uint64_t>(games)) {
        throw invalid_argument("run_az_selfplay: first_seed + games is past 2^63");
    }
    {  // the configs' own checks, before any thread starts
        Search check(net, options.search);
        if (options.fast_simulations > 0) {
            SearchConfig fast = options.search;
            fast.simulations = options.fast_simulations;
            Search check_fast(net, fast);
        }
    }

    vector<AzGame> records(games);
    atomic<int> next{0};
    exception_ptr error;
    mutex lock;
    AzStats total;
    optional<ServedEvaluator> served;
    if (options.forward) served.emplace(net, options.max_batch);
    const int threads = min(options.threads, games);
    Handover handover(threads + (served ? options.local_threads : 0));
    const auto work = [&](bool local) {
        Serving serving{served && !local ? &*served : nullptr};
        try {
            Worker w(net, serving, options, records, next, games,
                     served && local ? options.local_batch : options.batch, handover);
            w.run();
            const lock_guard<mutex> g(lock);
            const AzStats& s = w.stats();
            total.encode_seconds += s.encode_seconds;
            total.forward_seconds += s.forward_seconds;
            total.total_seconds += s.total_seconds;
            total.positions += s.positions;
            total.forwards += s.forwards;
        } catch (...) {
            const lock_guard<mutex> g(lock);
            if (!error) error = current_exception();
            next.store(games + 1);
            handover.stop();
        }
    };
    vector<thread> pool;
    if (served) {
        for (int t = 0; t < threads; ++t) pool.emplace_back(work, false);
        for (int t = 0; t < options.local_threads; ++t) pool.emplace_back(work, true);
        exception_ptr failure;  // the forward's own error, rather than the workers' echo of it
        try {
            served->serve(options.forward, threads);
        } catch (...) {
            failure = current_exception();
        }
        for (thread& t : pool) t.join();
        if (failure) rethrow_exception(failure);
        total.served_positions = served->rows();
        total.served_forwards = served->batches();
        total.served_seconds = served->seconds();
        total.served_idle_seconds = served->idle_seconds();
    } else {
        for (int t = 1; t < threads; ++t) pool.emplace_back(work, false);
        work(false);
        for (thread& t : pool) t.join();
    }
    if (error) rethrow_exception(error);
    if (stats) *stats = total;
    return records;
}

}  // namespace catan
