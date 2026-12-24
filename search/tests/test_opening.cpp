// Tests for opening.h (the opening planner) and its use by SearchPlayer, written from the header.
//
// The planner reads only a PositionEvaluator, so the tests use a fake one whose values are known:
// constant until the setup is complete, then set by who holds one chosen vertex. A search cut
// short of the end of the setup cannot tell the placements apart; the planner can.

#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>

#include "catan/belief.h"
#include "catan/board.h"
#include "catan/chance.h"
#include "catan/encode.h"
#include "catan/mask.h"
#include "catan/opening.h"
#include "catan/players.h"
#include "catan/rng.h"
#include "catan/rules.h"
#include "catan/sample.h"
#include "catan/search.h"
#include "mlp_testing.h"

using namespace std;
using namespace catan;
using namespace catan::test;

namespace {

bool same(Action a, Action b) { return a.type == b.type && a.arg == b.arg; }

// Equal logits everywhere but +2 on vertex `liked`, and P(win) from a function of the position.
class Fake final : public PositionEvaluator {
public:
    using Value = function<double(const GameState&, uint8_t seat)>;
    Fake(int liked, Value value) : liked_(liked), value_(std::move(value)) {}
    bool has_value() const override { return true; }
    InputKind input_kind() const override { return InputKind::OBSERVATION; }
    size_t input_bytes() const override { return sizeof(EvalPosition); }
    const MaskLayout& mask_layout() const override { return layout_; }
    void encode_input(const EvalPosition& p, void* input) const override {
        memcpy(input, &p, sizeof p);
    }
    void forward(const void* inputs, int n, const uint8_t*, float* logits, float* win_prob,
                 EvalScratch&) const override {
        for (int i = 0; i < n; ++i) {
            EvalPosition p;
            memcpy(&p, static_cast<const uint8_t*>(inputs) + i * sizeof p, sizeof p);
            float* l = logits + i * MASK_SIZE;
            fill(l, l + MASK_SIZE, 0.0f);
            if (liked_ >= 0) l[MASK_SETTLEMENT + liked_] = 2;
            if (win_prob) win_prob[i] = static_cast<float>(value_(*p.state, p.seat));
            ++calls;
        }
    }
    mutable int calls = 0;

private:
    int liked_;
    Value value_;
    MaskLayout layout_;
};

// 1/2 during the setup; afterwards 1/2 +- edge for the holder of `target` and the other seat.
Fake::Value holder_wins(int target, double edge) {
    return [=](const GameState& s, uint8_t seat) {
        if (s.pub.phase == Phase::SETUP || s.pub.vertex[target] == 0) return 0.5;
        return 0.5 + (vertex_owner(s.pub.vertex[target]) == seat ? edge : -edge);
    };
}

struct Start {
    Board board = random_board(3, Variant::DCOG_1V1);
    GameState state = initial_state(board);
    BeliefState belief = initial_belief();
    Decision d = next_decision(board, state);
};

SearchConfig sims(int n) {
    SearchConfig c;
    c.simulations = n;
    return c;
}

OpeningConfig planner(int turns = 0) {
    OpeningConfig c;
    c.enabled = true;
    c.candidates = 60;  // every vertex
    c.screen = 4;
    c.confirm = 16;
    c.turns = turns;
    return c;
}

}  // namespace

TEST_CASE("the gate asks for more than its noise and more than the least gain") {
    OpeningConfig c;
    c.z = 2;
    c.min_gain = 0.01;
    CHECK(significant_gain(0.05, 0.02, c));
    CHECK_FALSE(significant_gain(0.05, 0.025, c));  // exactly z standard errors
    CHECK_FALSE(significant_gain(0.05, 0.03, c));
    CHECK_FALSE(significant_gain(0.01, 0, c));  // exactly the least gain
    CHECK(significant_gain(0.011, 0, c));
    CHECK_FALSE(significant_gain(-0.5, 0.01, c));
}

TEST_CASE("the planner finds the opening whose worth shows only once the setup is complete") {
    const Start p;
    const int liked = 10, target = 40;
    for (const int turns : {0, 2}) {
        const Fake net(liked, holder_wins(target, 0.3));
        SearchPlayer plain(net, sims(16));
        SearchPlayer planned(net, sims(16), planner(turns));
        const Action by_search = plain.choose_with_belief(p.board, p.state, p.belief, p.d, 5);
        CHECK(same(by_search, {ActionType::BUILD_SETTLEMENT, liked}));
        const Action a = planned.choose_with_belief(p.board, p.state, p.belief, p.d, 5);
        CHECK(same(a, {ActionType::BUILD_SETTLEMENT, target}));
        const OpeningPlan* plan = planned.last_plan();
        REQUIRE(plan);
        CHECK(plan->overridden);
        CHECK(same(plan->baseline, by_search));
        CHECK(same(plan->challenger, a));
        // Taking the target is worth 0.8; leaving it, 0.2 or 0.5 as the opponent takes it or not.
        CHECK(plan->gain >= 0.3 - 1e-6);
        CHECK(plan->gain <= 0.6 + 1e-6);
        CHECK(plan->samples == p.d.n_legal * 4 + 2 * 16);
        CHECK(planned.stats().planned == 1);
        CHECK(planned.stats().overrides == 1);
        CHECK(planned.stats().evaluations == planned.last().evaluations + plan->evaluations);
        CHECK(plain.last_plan() == nullptr);
    }
}

TEST_CASE("the planner keeps the search's move without a clear gain") {
    const Start p;
    SECTION("no difference at all: the gate is not reached") {
        const Fake net(10, [](const GameState&, uint8_t) { return 0.5; });
        SearchPlayer player(net, sims(16), planner());
        const Action a = player.choose_with_belief(p.board, p.state, p.belief, p.d, 1);
        CHECK(same(a, player.last().action));
        CHECK(player.last_plan()->samples == p.d.n_legal * 4);
        CHECK_FALSE(player.last_plan()->overridden);
    }
    SECTION("a real gain below min_gain") {
        const Fake net(10, holder_wins(40, 0.3));
        OpeningConfig c = planner();
        c.min_gain = 0.7;
        SearchPlayer player(net, sims(16), c);
        const Action a = player.choose_with_belief(p.board, p.state, p.belief, p.d, 1);
        CHECK(same(a, player.last().action));
        CHECK(same(player.last_plan()->challenger, {ActionType::BUILD_SETTLEMENT, 40}));
        CHECK(player.last_plan()->gain > 0.2);
        CHECK_FALSE(player.last_plan()->overridden);
    }
    SECTION("noise alone rarely passes, though the screening always finds a challenger") {
        // Values are a hash of the completed setup: no placement is better than another.
        const Fake net(10, [](const GameState& s, uint8_t seat) {
            if (s.pub.phase == Phase::SETUP) return 0.5;
            uint64_t h = 0;
            for (int v = 0; v < NUM_VERTICES; ++v) h = random_u64(h, 0, s.pub.vertex[v]);
            const double x = unit_interval(random_u64(h, 1, s.pub.dice));
            return seat == 0 ? x : 1 - x;
        });
        int reached = 0, overridden = 0;
        SearchPlayer player(net, sims(16), planner());
        for (uint64_t seed = 0; seed < 200; ++seed) {
            player.choose_with_belief(p.board, p.state, p.belief, p.d, seed);
            reached += !same(player.last_plan()->challenger, player.last_plan()->baseline);
            overridden += player.last_plan()->overridden;
        }
        CHECK(reached > 150);
        CHECK(overridden <= 16);  // one-sided 2 standard errors with 16 samples: about 3%
    }
}

TEST_CASE("the planner is a function of the position and the seed") {
    const Mlp mlp = parse_tensors(random_tensors(21, 16, 1, true, 2.0f));
    const ObsEvaluator net(mlp);
    const Start p;
    OpeningConfig c = planner(3);
    c.candidates = 6;
    SearchPlayer reused(net, sims(8), c);
    int differs = 0;
    for (uint64_t seed = 1; seed <= 6; ++seed) {
        SearchPlayer fresh(net, sims(8), c);
        const Action a = reused.choose_with_belief(p.board, p.state, p.belief, p.d, seed);
        const OpeningPlan x = *reused.last_plan();
        CHECK(same(a, fresh.choose_with_belief(p.board, p.state, p.belief, p.d, seed)));
        const OpeningPlan& y = *fresh.last_plan();
        CHECK(same(x.challenger, y.challenger));
        CHECK(x.gain == y.gain);
        CHECK(x.std_error == y.std_error);
        CHECK(x.evaluations == y.evaluations);
        SearchPlayer other(net, sims(8), c);
        other.choose_with_belief(p.board, p.state, p.belief, p.d, seed + 100);
        differs += other.last_plan()->gain != x.gain;
    }
    CHECK(differs > 0);
}

TEST_CASE("whole games: every setup placement is planned, every other decision is the search's") {
    const Mlp mlp = parse_tensors(random_tensors(21, 16, 1, true, 2.0f));
    const ObsEvaluator net(mlp);
    OpeningConfig c = planner(1);
    c.candidates = 3;
    c.min_gain = 0;
    c.z = 0;
    int settlements = 0, roads = 0;
    for (uint64_t seed = 1; seed <= 3; ++seed) {
        SearchPlayer planned(net, sims(6), c), plain(net, sims(6));
        const Board board = random_board(seed, Variant::DCOG_1V1);
        GameState s = initial_state(board);
        BeliefState belief = initial_belief();
        for (Decision d = next_decision(board, s); d.kind != DecisionKind::TERMINAL;
             d = next_decision(board, s)) {
            EventList events;
            if (d.kind == DecisionKind::CHANCE) {
                events = apply_chance(board, s, sample_chance(d.chance, s, seed));
            } else {
                const uint64_t rng = random_u64(seed, 100 + d.player, s.pub.ply);
                const Action a = planned.choose_with_belief(board, s, belief, d, rng);
                REQUIRE(is_legal(d.mask, d.phase, a));
                REQUIRE((planned.last_plan() != nullptr) == OpeningPlanner::applies(d));
                if (planned.last_plan()) {
                    settlements += a.type == ActionType::BUILD_SETTLEMENT;
                    roads += a.type == ActionType::BUILD_ROAD;
                } else {
                    REQUIRE(same(a, plain.choose_with_belief(board, s, belief, d, rng)));
                }
                events = apply(board, s, a);
            }
            observe(belief, s.pub, events);
        }
        CHECK(planned.stats().planned == 8);
    }
    CHECK(settlements == 3 * 4);
    CHECK(roads == 3 * 4);
}

TEST_CASE("the planner refuses bad settings and positions it is not for") {
    const Fake net(-1, [](const GameState&, uint8_t) { return 0.5; });
    const auto refused = [&](const function<void(OpeningConfig&)>& edit) {
        OpeningConfig c = planner();
        edit(c);
        CHECK_THROWS_AS(OpeningPlanner(net, c), invalid_argument);
    };
    refused([](OpeningConfig& c) { c.candidates = 1; });
    refused([](OpeningConfig& c) { c.screen = 0; });
    refused([](OpeningConfig& c) { c.confirm = 1; });
    refused([](OpeningConfig& c) { c.turns = -1; });
    refused([](OpeningConfig& c) { c.z = -1; });
    refused([](OpeningConfig& c) { c.min_gain = -0.1; });
    const Mlp no_value = parse_tensors(random_tensors(3, 8, 1, false));
    CHECK_THROWS_AS(OpeningPlanner(ObsEvaluator(no_value), planner()), invalid_argument);
    CHECK_THROWS_AS(SearchPlayer(net, sims(1), planner()), invalid_argument);

    const Start p;
    OpeningPlanner o(net, planner());
    CHECK_THROWS_AS(o.plan(p.board, p.state, p.belief, p.d, SearchResult{}, 1), invalid_argument);
    Search search(net, sims(4));
    const SearchResult r = search.run(p.board, p.state, p.belief, p.d, 1);
    Decision main = p.d;
    main.phase = Phase::MAIN;
    CHECK_THROWS_AS(o.plan(p.board, p.state, p.belief, main, r, 1), invalid_argument);
    const Board four = random_board(3);
    const GameState s = initial_state(four);
    CHECK_THROWS_AS(o.plan(four, s, p.belief, next_decision(four, s), r, 1), invalid_argument);
}
