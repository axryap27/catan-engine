// Search self-play (see az.h). Each worker keeps `batch` games in slots, each slot with a full
// and a fast Search driven in steps; every round it gathers the positions the slots' searches
// wait on, evaluates them in one forward pass, and hands each search its answers. A search that
// finishes plays its move, and the slot's game advances to its next choice (or the slot takes the
// next game from a shared counter) and starts the next search at once, so its first requests
// join the next round.

#include "catan/az.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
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

void visit_target_in_layout(const SearchResult& result, Phase phase, const MaskLayout& layout,
                            float* target) {
    float engine[MASK_SIZE];
    visit_target(result, phase, engine);
    for (int i = 0; i < layout.size(); ++i) target[i] = engine[layout.engine_index(i)];
    // An engine entry with mass but no place in the layout would be a move the net cannot
    // express; masks catch that first (MaskLayout::from_engine), this is the target's check.
    double kept = 0, all = 0;
    for (int k = 0; k < MASK_SIZE; ++k) {
        all += engine[k];
        if (layout.index_of(k) >= 0) kept += engine[k];
    }
    if (kept + 1e-6 < all) {
        throw logic_error("visit_target_in_layout: visits on a move the layout cannot express");
    }
}

namespace {

using Clock = chrono::steady_clock;

double seconds(Clock::time_point a, Clock::time_point b) {
    return chrono::duration<double>(b - a).count();
}

struct Slot {
    int index = -1;  // game index, -1 when empty
    optional<Game> game;
    unique_ptr<Search> full, fast;
    Search* active = nullptr;  // the search in progress, if any
    bool is_full = false;
    uint64_t key = 0;
    uint64_t n = 0;  // player decisions so far
    array<uint16_t, NUM_PLAYERS> steps{};
};

class Worker {
public:
    Worker(const PositionEvaluator& net, const AzOptions& options, vector<AzGame>& out,
           atomic<int>& next, int games)
        : net_(net), options_(options), out_(out), next_(next), games_(games),
          layout_(net.mask_layout()), slots_(static_cast<size_t>(options.batch)) {
        SearchConfig fast = options.search;
        fast.simulations = options.fast_simulations;
        if (!options.fast_noise) fast.root_noise = 0;
        for (Slot& s : slots_) {
            s.full = make_unique<Search>(net, options.search);
            if (options.fast_simulations > 0) s.fast = make_unique<Search>(net, fast);
        }
    }

    void run() {
        const auto t0 = Clock::now();
        for (Slot& s : slots_) prepare(s);
        for (;;) {
            pending_.clear();
            size_t rows = 0;
            for (int k = 0; k < static_cast<int>(slots_.size()); ++k) {
                const Slot& s = slots_[k];
                if (!s.active) continue;
                pending_.push_back(k);
                rows += s.active->requests().size();
            }
            if (pending_.empty()) break;
            evaluate(rows);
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
            s.is_full = !s.fast ||
                        unit_interval(random_u64(s.key, s.n, 0)) < options_.full_fraction;
            s.active = s.is_full ? s.full.get() : s.fast.get();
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
        double visits = 0, value = 0;
        for (const RootMove& mv : r.root) {
            visits += mv.visits;
            value += mv.visits * mv.value[seat];
        }
        out.phase.push_back(static_cast<uint8_t>(phase));
        out.seat.push_back(seat);
        out.type.push_back(static_cast<uint8_t>(idx(played.type)));
        out.arg.push_back(played.arg);
        out.full.push_back(s.is_full ? 1 : 0);
        out.root_value.push_back(visits > 0 ? static_cast<float>(value / visits) : NAN);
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
        for (const int k : pending_) {
            for (const EvalPosition& p : slots_[k].active->requests()) {
                net_.encode_input(p, inputs_.data() + bytes * j++);
            }
        }
        const auto t1 = Clock::now();
        net_.forward(inputs_.data(), static_cast<int>(rows), nullptr, logits_.data(),
                     values_.data(), scratch_);
        const auto t2 = Clock::now();
        stats_.encode_seconds += seconds(t0, t1);
        stats_.forward_seconds += seconds(t1, t2);
        stats_.positions += static_cast<int64_t>(rows);
        ++stats_.forwards;
        j = 0;
        for (const int k : pending_) {
            Slot& s = slots_[k];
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
    const AzOptions& options_;
    vector<AzGame>& out_;
    atomic<int>& next_;
    int games_;
    const MaskLayout& layout_;
    vector<Slot> slots_;
    EvalScratch scratch_;
    MaskBuffer mask_{};
    vector<int> pending_;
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
    const auto work = [&] {
        try {
            Worker w(net, options, records, next, games);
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
        }
    };
    const int threads = min(options.threads, games);
    vector<thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (thread& t : pool) t.join();
    if (error) rethrow_exception(error);
    if (stats) *stats = total;
    return records;
}

}  // namespace catan
