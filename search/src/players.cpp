// The network and search players (see players.h).

#include "catan/players.h"

#include <chrono>
#include <stdexcept>

#include "catan/encode.h"
#include "catan/mask.h"
#include "catan/rng.h"
#include "catan/sample.h"

using namespace std;

namespace catan {

namespace {

double since(chrono::steady_clock::time_point t0) {
    return chrono::duration<double>(chrono::steady_clock::now() - t0).count();
}

[[noreturn]] void needs_belief(const char* who) {
    throw logic_error(string(who) + " needs the seat's belief: call choose_with_belief");
}

}  // namespace

PlayerStats& PlayerStats::operator+=(const PlayerStats& o) {
    decisions += o.decisions;
    searched += o.searched;
    simulations += o.simulations;
    evaluations += o.evaluations;
    planned += o.planned;
    overrides += o.overrides;
    reviewed += o.reviewed;
    replaced += o.replaced;
    review_rows += o.review_rows;
    seconds += o.seconds;
    return *this;
}

NetworkPlayer::NetworkPlayer(const Network& net, bool sample)
    : owned_(make_unique<ObsEvaluator>(net)), eval_(*owned_), sample_(sample) {}

NetworkPlayer::NetworkPlayer(const PositionEvaluator& evaluator, bool sample)
    : eval_(evaluator), sample_(sample) {}

Action NetworkPlayer::choose(const Board&, const GameState&, const Decision&, uint64_t) {
    needs_belief("NetworkPlayer");
}

Action NetworkPlayer::choose_with_belief(const Board& board, const GameState& state,
                                         const BeliefState& belief, const Decision& d,
                                         uint64_t rng) {
    ++stats_.decisions;
    if (d.n_legal == 1) return nth_legal(d.mask, d.phase, 0);
    const auto t0 = chrono::steady_clock::now();
    MaskBuffer mask;
    float logits[MASK_SIZE];
    encode_mask(d, mask);
    const EvalPosition p{&board, &state, &belief, d.player};
    eval_.evaluate(&p, 1, mask.data(), logits, nullptr, scratch_);
    Action a;
    if (sample_) {
        const SampledMove m = sample_move(logits, mask.data(), d.phase,
                                          unit_interval(random_u64(rng, 0, 0)),
                                          unit_interval(random_u64(rng, 0, 1)));
        a = {static_cast<ActionType>(m.type), m.arg};
    } else {
        a = top_move(logits, mask.data(), d.phase);
    }
    ++stats_.searched;
    ++stats_.evaluations;
    stats_.seconds += since(t0);
    return a;
}

SearchPlayer::SearchPlayer(const Network& net, const SearchConfig& config,
                           const OpeningConfig& opening)
    : SearchPlayer(make_unique<ObsEvaluator>(net), nullptr, config, opening) {}

SearchPlayer::SearchPlayer(const PositionEvaluator& evaluator, const SearchConfig& config,
                           const OpeningConfig& opening)
    : SearchPlayer(nullptr, &evaluator, config, opening) {}

SearchPlayer::SearchPlayer(unique_ptr<ObsEvaluator> owned, const PositionEvaluator* evaluator,
                           const SearchConfig& config, const OpeningConfig& opening)
    : owned_(std::move(owned)), search_(owned_ ? *owned_ : *evaluator, config) {
    if (!opening.enabled) return;
    if (config.simulations < 2) {
        throw invalid_argument("SearchPlayer: the opening planner needs at least 2 simulations");
    }
    planner_ = make_unique<OpeningPlanner>(owned_ ? *owned_ : *evaluator, opening);
}

void SearchPlayer::set_review(MoveReview* review) {
    if (review && search_.config().simulations < 2) {
        throw invalid_argument("SearchPlayer: a move review needs at least 2 simulations");
    }
    review_ = review;
}

Action SearchPlayer::choose(const Board&, const GameState&, const Decision&, uint64_t) {
    needs_belief("SearchPlayer");
}

Action SearchPlayer::choose_with_belief(const Board& board, const GameState& state,
                                        const BeliefState& belief, const Decision& d,
                                        uint64_t rng) {
    ++stats_.decisions;
    reviewed_ = checked_ = false;
    if (d.n_legal == 1) return nth_legal(d.mask, d.phase, 0);
    const auto t0 = chrono::steady_clock::now();
    last_ = search_.run(board, state, belief, d, rng);
    ++stats_.searched;
    stats_.simulations += last_.simulations;
    stats_.evaluations += last_.evaluations;
    Action a = last_.action;
    reviewed_ = planner_ && OpeningPlanner::applies(d);
    if (reviewed_) {
        plan_ = planner_->plan(board, state, belief, d, last_, rng);
        ++stats_.planned;
        stats_.overrides += plan_.overridden;
        stats_.evaluations += plan_.evaluations;
        a = plan_.action;
    }
    checked_ = review_ && review_->applies(board, d);
    if (checked_) {
        check_ = review_->review(board, state, belief, d, last_, rng);
        ++stats_.reviewed;
        stats_.replaced += check_.overridden;
        stats_.evaluations += check_.evaluations;
        stats_.review_rows += check_.rows;
        a = check_.action;
    }
    stats_.seconds += since(t0);
    return a;
}

}  // namespace catan
