// The move check (see move_check.h).

#include "catan/move_check.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

using namespace std;

namespace catan {

MoveCheck::MoveCheck(const PositionEvaluator& evaluator, const MoveCheckConfig& config)
    : eval_(evaluator), config_(config) {
    if (config.candidates < 2) throw invalid_argument("MoveCheck: candidates must be >= 2");
    if (config.screen < 1) throw invalid_argument("MoveCheck: screen must be >= 1");
    if (config.confirm < 2) throw invalid_argument("MoveCheck: confirm must be >= 2");
    if (config.turns < 0) throw invalid_argument("MoveCheck: turns must be >= 0");
    if (!(config.z >= 0) || !(config.min_gain >= 0)) {
        throw invalid_argument("MoveCheck: z and min_gain must be >= 0");
    }
    if (config.batch < 1 || config.max_batch < 1) {
        throw invalid_argument("MoveCheck: batch and max_batch must be >= 1");
    }
    if (config.threads < 1) throw invalid_argument("MoveCheck: threads must be >= 1");
    if (config.local_sixteenths < 0 || config.local_sixteenths > 15) {
        throw invalid_argument("MoveCheck: local_sixteenths must be 0 .. 15");
    }
    if (!evaluator.has_value()) throw invalid_argument("MoveCheck: needs a value head");
}

bool MoveCheck::applies(const Board& board, const Decision& d) const {
    return board.rules.num_players == 2 && d.kind == DecisionKind::PLAYER && d.n_legal > 1 &&
           d.phase != Phase::SETUP && d.phase != Phase::YOP_PICK &&
           d.phase != Phase::MONOPOLY_PICK && d.phase != Phase::EXCHANGE_RECV;
}

ReviewedMove MoveCheck::review(const Board& board, const GameState& state,
                               const BeliefState& belief, const Decision& d,
                               const SearchResult& search, uint64_t seed) {
    if (!applies(board, d)) throw invalid_argument("MoveCheck: not a decision it applies to");
    if (search.root.empty()) throw invalid_argument("MoveCheck: needs a searched decision");
    const auto same = [](Action a, Action b) { return a.type == b.type && a.arg == b.arg; };
    vector<RootMove> moves = search.root;
    stable_sort(moves.begin(), moves.end(), [&](const RootMove& x, const RootMove& y) {
        const bool bx = same(x.action, search.action), by = same(y.action, search.action);
        if (bx != by) return bx;
        return x.visits != y.visits ? x.visits > y.visits : x.prior > y.prior;
    });
    moves.resize(min(moves.size(), static_cast<size_t>(config_.candidates)));

    ReviewedMove out;
    out.action = out.challenger = search.action;
    PlayoutOptions o;
    o.seed = seed;
    o.horizons = {config_.turns};
    o.to_end = false;
    o.batch = config_.batch;
    o.forward = config_.forward;
    o.max_batch = config_.max_batch;
    o.local_sixteenths = config_.local_sixteenths;
    o.threads = config_.threads;
    // Paired playouts of `actions`; their results, moves x samples.
    const auto play = [&](const vector<Action>& actions, int first, int samples) {
        vector<PlayoutJob> jobs;
        for (const Action a : actions) jobs.push_back({&board, state, belief, d.player, {a}, 0});
        o.first_sample = first;
        o.samples = samples;
        const int playouts = static_cast<int>(jobs.size()) * samples;
        o.batch = min(config_.batch, (playouts + o.threads - 1) / o.threads);
        const PlayoutResults r = run_playouts(eval_, jobs, o);
        out.samples += static_cast<int>(r.result.size());
        for (const int32_t e : r.evaluations) out.evaluations += e;
        out.rows += r.rows;
        return r.result;
    };

    vector<Action> actions;
    for (const RootMove& m : moves) actions.push_back(m.action);
    const vector<float> screened = play(actions, 0, config_.screen);
    const auto n = static_cast<size_t>(config_.screen);
    vector<double> mean(actions.size());
    for (size_t m = 0; m < actions.size(); ++m) {
        for (size_t i = 0; i < n; ++i) mean[m] += static_cast<double>(screened[m * n + i]);
        mean[m] /= static_cast<double>(n);
    }
    const auto best = static_cast<size_t>(max_element(mean.begin() + 1, mean.end()) - mean.begin());
    if (mean[best] - mean[0] < config_.min_gain) return out;

    out.challenger = actions[best];
    const auto c = static_cast<size_t>(config_.confirm);
    const vector<float> gate =
        play({search.action, out.challenger}, config_.screen, config_.confirm);
    double sum = 0, squares = 0;
    for (size_t i = 0; i < c; ++i) {
        const double diff = static_cast<double>(gate[c + i]) - static_cast<double>(gate[i]);
        sum += diff;
        squares += diff * diff;
    }
    const auto k = static_cast<double>(c);
    out.gain = sum / k;
    out.std_error = sqrt(max(0.0, squares / k - out.gain * out.gain) / (k - 1));
    out.overridden = out.gain > max(config_.min_gain, config_.z * out.std_error);
    if (out.overridden) out.action = out.challenger;
    return out;
}

}  // namespace catan
