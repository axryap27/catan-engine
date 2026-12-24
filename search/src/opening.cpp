// The opening planner (see opening.h).

#include "catan/opening.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "catan/chance.h"
#include "catan/encode.h"
#include "catan/mask.h"
#include "catan/rng.h"
#include "catan/rules.h"
#include "catan/sample.h"

using namespace std;

namespace catan {

bool significant_gain(double gain, double std_error, const OpeningConfig& config) {
    return gain > max(config.min_gain, config.z * std_error);
}

OpeningPlanner::OpeningPlanner(const PositionEvaluator& evaluator, const OpeningConfig& config)
    : eval_(evaluator), config_(config) {
    if (config.candidates < 2) throw invalid_argument("OpeningPlanner: candidates must be >= 2");
    if (config.screen < 1) throw invalid_argument("OpeningPlanner: screen must be >= 1");
    if (config.confirm < 2) throw invalid_argument("OpeningPlanner: confirm must be >= 2");
    if (config.turns < 0) throw invalid_argument("OpeningPlanner: turns must be >= 0");
    if (!(config.z >= 0) || !(config.min_gain >= 0)) {
        throw invalid_argument("OpeningPlanner: z and min_gain must be >= 0");
    }
    if (!evaluator.has_value()) {
        throw invalid_argument("OpeningPlanner: needs a network with a value head");
    }
}

double OpeningPlanner::playout(const Board& board, GameState s, BeliefState b, uint8_t me,
                               Action first, uint64_t key) {
    const uint64_t replies = random_u64(key, 0, 0);
    observe(b, s.pub, apply(board, s, first));
    MaskBuffer mask;
    float logits[MASK_SIZE];
    for (;;) {
        const Decision d = next_decision(board, s);
        if (d.kind == DecisionKind::TERMINAL) {
            const uint8_t w = winner(board, s.pub);
            return w == NONE ? 0.5 : w == me ? 1.0 : 0.0;
        }
        EventList events;
        if (d.kind == DecisionKind::CHANCE) {
            events = apply_chance(board, s, sample_chance(d.chance, s, key));
        } else if (d.n_legal == 1) {
            events = apply(board, s, nth_legal(d.mask, d.phase, 0));
        } else {
            const bool setup = d.phase == Phase::SETUP;
            const bool leaf = !setup && s.pub.turn >= config_.turns;
            const EvalPosition p{&board, &s, &b, d.player};
            float value = 0;
            encode_mask(d, mask);
            eval_.evaluate(&p, 1, mask.data(), logits, leaf ? &value : nullptr, scratch_);
            ++evaluations_;
            if (leaf) {
                const double v = clamp(static_cast<double>(value), 0.0, 1.0);
                return d.player == me ? v : 1 - v;
            }
            Action a;
            if (setup && d.player != me) {
                const SampledMove m =
                    sample_move(logits, mask.data(), d.phase,
                                unit_interval(random_u64(replies, 0, s.pub.ply)),
                                unit_interval(random_u64(replies, 1, s.pub.ply)));
                a = {static_cast<ActionType>(m.type), m.arg};
            } else {
                a = top_move(logits, mask.data(), d.phase);
            }
            events = apply(board, s, a);
        }
        observe(b, s.pub, events);
    }
}

OpeningPlan OpeningPlanner::plan(const Board& board, const GameState& state,
                                 const BeliefState& belief, const Decision& d,
                                 const SearchResult& search, uint64_t seed) {
    if (!applies(d)) throw invalid_argument("OpeningPlanner: not a setup decision with a choice");
    if (board.rules.num_players != 2) {
        throw invalid_argument("OpeningPlanner: needs a 2-player game");
    }
    if (search.root.empty()) throw invalid_argument("OpeningPlanner: needs a searched decision");
    const auto same = [](Action a, Action b) { return a.type == b.type && a.arg == b.arg; };

    // The search's move first, then the others by visits, then prior.
    vector<RootMove> moves = search.root;
    stable_sort(moves.begin(), moves.end(), [&](const RootMove& x, const RootMove& y) {
        const bool bx = same(x.action, search.action), by = same(y.action, search.action);
        if (bx != by) return bx;
        return x.visits != y.visits ? x.visits > y.visits : x.prior > y.prior;
    });
    moves.resize(min(moves.size(), static_cast<size_t>(config_.candidates)));

    OpeningPlan out;
    out.action = out.baseline = out.challenger = search.action;
    evaluations_ = 0;
    const auto sample = [&](Action a, int i) {
        ++out.samples;
        return playout(board, state, belief, d.player, a,
                       random_u64(seed, OPENING_STREAM, static_cast<uint64_t>(i)));
    };

    size_t best = 0;
    double best_total = 0;
    for (size_t m = 0; m < moves.size(); ++m) {
        double total = 0;
        for (int i = 0; i < config_.screen; ++i) total += sample(moves[m].action, i);
        if (m == 0 || total > best_total) {  // ties keep the earlier move
            best = m;
            best_total = total;
        }
    }
    if (best != 0) {
        out.challenger = moves[best].action;
        const int n = config_.confirm;
        double sum = 0, squares = 0;
        for (int i = config_.screen; i < config_.screen + n; ++i) {
            const double diff = sample(out.challenger, i) - sample(out.baseline, i);
            sum += diff;
            squares += diff * diff;
        }
        out.gain = sum / n;
        out.std_error = sqrt(max(0.0, squares / n - out.gain * out.gain) / (n - 1));
        out.overridden = significant_gain(out.gain, out.std_error, config_);
        if (out.overridden) out.action = out.challenger;
    }
    out.evaluations = evaluations_;
    return out;
}

}  // namespace catan
