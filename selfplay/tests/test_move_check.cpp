// Tests for move_check.h and its use by SearchPlayer (players.h MoveReview), with small random 1v1
// GraphNets on the portable backend: against the rule written out from the header, no cheating,
// and whole games.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "catan/belief.h"
#include "catan/board.h"
#include "catan/chance.h"
#include "catan/evaluator.h"
#include "catan/graph_encode.h"
#include "catan/graphnet.h"
#include "catan/mask.h"
#include "catan/move_check.h"
#include "catan/players.h"
#include "catan/playout.h"
#include "catan/policy.h"
#include "catan/rng.h"
#include "catan/rules.h"
#include "catan/search.h"
#include "graph_testing.h"

using namespace std;
using namespace catan;

namespace {

namespace gt = catan::graph_testing;

GraphNet graph_net(uint64_t seed) {
    gt::Spec s;
    s.fc = GRAPH_CORNER_FEATURES;
    s.fe = GRAPH_EDGE_FEATURES;
    s.ft = GRAPH_TILE_FEATURES;
    s.fg = GRAPH_GLOBAL_FEATURES;
    s.feature_version = GRAPH_FEATURE_VERSION;
    s.sections.clear();
    for (const MaskSection& m : GRAPH_MASK_SECTIONS) s.sections.emplace_back(string(m.name), m.size);
    const gt::File f = gt::random_file(s, seed);
    return GraphNet::parse(f.bytes.data(), f.bytes.size());
}

bool same(Action a, Action b) { return a.type == b.type && a.arg == b.arg; }

SearchConfig sims(int n) {
    SearchConfig c;
    c.simulations = n;
    return c;
}

// A gate that random nets' small differences can pass.
MoveCheckConfig loose() {
    MoveCheckConfig c;
    c.screen = 6;
    c.confirm = 10;
    c.turns = 3;
    c.z = 0.5;
    c.min_gain = 0;
    c.batch = 7;
    return c;
}

struct Point {
    GameState state;
    BeliefState belief;
    Decision d;
};

// Every `every`-th choice of a greedy game.
vector<Point> points(const Board& board, uint64_t seed, int every) {
    vector<Point> out;
    GameState s = initial_state(board);
    BeliefState b = initial_belief();
    const auto greedy = make_greedy_policy();
    int k = 0;
    for (Decision d = next_decision(board, s); d.kind != DecisionKind::TERMINAL;
         d = next_decision(board, s)) {
        EventList ev;
        if (d.kind == DecisionKind::CHANCE) {
            ev = apply_chance(board, s, sample_chance(d.chance, s, seed));
        } else {
            if (d.n_legal > 1 && ++k % every == 0) out.push_back({s, b, d});
            ev = apply(board, s, greedy->choose(board, s, d, random_u64(seed, 1, s.pub.ply)));
        }
        observe(b, s.pub, ev);
    }
    return out;
}

}  // namespace

TEST_CASE("the defaults are the rule that was measured", "[check]") {
    const MoveCheckConfig c;
    CHECK(c.candidates == 4);
    CHECK(c.screen == 32);
    CHECK(c.confirm == 96);
    CHECK(c.turns == 8);
    CHECK(c.z == 1);
    CHECK(c.min_gain == 0.005);
}

TEST_CASE("the check follows its rule", "[check]") {
    const GraphNet net = graph_net(3);
    const GraphEvaluator ev(net);
    const Board board = random_board(5, Variant::DCOG_1V1);
    const MoveCheckConfig c = loose();
    MoveCheck check(ev, c);
    Search search(ev, sims(12));
    int overridden = 0, kept = 0, screened_out = 0;
    for (const Point& p : points(board, 5, 7)) {
        if (!check.applies(board, p.d)) continue;
        const SearchResult r = search.run(board, p.state, p.belief, p.d, 1);
        const uint64_t seed = 40 + p.state.pub.ply;
        const ReviewedMove got = check.review(board, p.state, p.belief, p.d, r, seed);

        // The search's move, then the others by visits, then prior, then legal order.
        vector<Action> moves{r.action};
        vector<bool> used(r.root.size());
        for (size_t i = 0; i < used.size(); ++i) used[i] = same(r.root[i].action, r.action);
        while (moves.size() < 4 && moves.size() < r.root.size()) {
            size_t next = used.size();
            for (size_t i = 0; i < used.size(); ++i) {
                if (used[i]) continue;
                const RootMove &m = r.root[i], *n = next < used.size() ? &r.root[next] : nullptr;
                if (!n || m.visits > n->visits || (m.visits == n->visits && m.prior > n->prior)) {
                    next = i;
                }
            }
            used[next] = true;
            moves.push_back(r.root[next].action);
        }
        int samples = 0, evaluations = 0;
        const auto value = [&](Action a, int i) {
            PlayoutOptions o;
            o.seed = seed;
            o.first_sample = i;
            o.horizons = {c.turns};
            o.to_end = false;
            const PlayoutResults x =
                run_playouts(ev, {{&board, p.state, p.belief, p.d.player, {a}, 0}}, o);
            ++samples;
            evaluations += x.evaluations[0];
            return static_cast<double>(x.result[0]);
        };
        vector<double> mean;
        for (const Action a : moves) {
            double sum = 0;
            for (int i = 0; i < c.screen; ++i) sum += value(a, i);
            mean.push_back(sum / c.screen);
        }
        size_t best = 1;
        for (size_t m = 2; m < mean.size(); ++m) {
            if (mean[m] > mean[best]) best = m;
        }
        Action want = r.action;
        if (mean[best] - mean[0] >= c.min_gain) {
            vector<double> diff;
            for (int i = c.screen; i < c.screen + c.confirm; ++i) {
                diff.push_back(value(moves[best], i) - value(r.action, i));
            }
            double g = 0, var = 0;
            for (double x : diff) g += x / c.confirm;
            for (double x : diff) var += (x - g) * (x - g) / (c.confirm - 1);
            const double se = sqrt(var / c.confirm);
            CHECK(abs(got.gain - g) < 1e-9);
            CHECK(abs(got.std_error - se) < 1e-7);
            CHECK(same(got.challenger, moves[best]));
            if (g > max(c.min_gain, c.z * se)) want = moves[best];
        } else {
            ++screened_out;
            CHECK(same(got.challenger, r.action));
        }
        REQUIRE(same(got.action, want));
        REQUIRE(got.overridden == !same(want, r.action));
        CHECK(got.samples == samples);
        CHECK(got.evaluations == evaluations);
        ++(got.overridden ? overridden : kept);
    }
    CHECK(overridden > 0);
    CHECK(kept > 0);
    CHECK(screened_out > 0);
}

TEST_CASE("the checked player does not use hidden cards", "[check]") {
    const GraphNet net = graph_net(4);
    const GraphEvaluator ev(net);
    MoveCheck check(ev, loose());
    SearchPlayer one(ev, sims(8)), two(ev, sims(8));
    one.set_review(&check);
    two.set_review(&check);
    int hidden_differs = 0, overridden = 0;
    for (uint64_t seed = 1; seed <= 3; ++seed) {
        const Board board = random_board(seed, Variant::DCOG_1V1);
        for (const Point& p : points(board, seed, 5)) {
            // Another deal of what the player cannot see: the opponent's cards and the deck.
            const GameState other =
                resample_hidden(board, p.state, p.belief, p.d.player, 1000 + p.state.pub.ply);
            const BeliefState belief = resampled_belief(p.belief, other, p.d.player);
            hidden_differs += memcmp(&other.hid, &p.state.hid, sizeof other.hid) != 0;
            const uint64_t rng = random_u64(seed, 2, p.state.pub.ply);
            const Action a = one.choose_with_belief(board, p.state, p.belief, p.d, rng);
            const Action b = two.choose_with_belief(board, other, belief, p.d, rng);
            REQUIRE(same(a, b));
            REQUIRE((one.last_review() != nullptr) == (two.last_review() != nullptr));
            if (!one.last_review()) continue;
            REQUIRE(one.last_review()->gain == two.last_review()->gain);
            REQUIRE(one.last_review()->std_error == two.last_review()->std_error);
            REQUIRE(one.last_review()->evaluations == two.last_review()->evaluations);
            overridden += one.last_review()->overridden;
        }
    }
    CHECK(hidden_differs > 10);
    CHECK(overridden > 0);
}

TEST_CASE("whole games: the check reviews moves after the setup and nothing else", "[check]") {
    const GraphNet net = graph_net(5);
    const GraphEvaluator ev(net);
    MoveCheckConfig c = loose();
    c.screen = 2;
    c.confirm = 2;
    c.turns = 1;
    MoveCheck check(ev, c);
    SearchPlayer checked(ev, sims(4)), plain(ev, sims(4));
    checked.set_review(&check);
    const Board board = random_board(2, Variant::DCOG_1V1);
    GameState s = initial_state(board);
    BeliefState belief = initial_belief();
    int64_t reviewed = 0, replaced = 0;
    for (Decision d = next_decision(board, s); d.kind != DecisionKind::TERMINAL;
         d = next_decision(board, s)) {
        EventList events;
        if (d.kind == DecisionKind::CHANCE) {
            events = apply_chance(board, s, sample_chance(d.chance, s, 2));
        } else {
            const uint64_t rng = random_u64(2, 100 + d.player, s.pub.ply);
            const Action a = checked.choose_with_belief(board, s, belief, d, rng);
            const Action b = plain.choose_with_belief(board, s, belief, d, rng);
            REQUIRE(is_legal(d.mask, d.phase, a));
            const bool inside = d.phase == Phase::YOP_PICK || d.phase == Phase::MONOPOLY_PICK ||
                                d.phase == Phase::EXCHANGE_RECV;
            const ReviewedMove* r = checked.last_review();
            REQUIRE((r != nullptr) == (d.n_legal > 1 && d.phase != Phase::SETUP && !inside));
            REQUIRE(same(a, b) == !(r && r->overridden));
            reviewed += r != nullptr;
            replaced += r && r->overridden;
            events = apply(board, s, a);
        }
        observe(belief, s.pub, events);
    }
    CHECK(replaced > 0);
    CHECK(checked.stats().reviewed == reviewed);
    CHECK(checked.stats().replaced == replaced);
    CHECK(plain.stats().reviewed == 0);
    CHECK(checked.stats().evaluations > plain.stats().evaluations);
}

TEST_CASE("the move check does not depend on its threads", "[check]") {
    const GraphNet net = graph_net(3);  // the portable backend is bit-exact in any batch
    const GraphEvaluator ev(net);
    const Board board = random_board(5, Variant::DCOG_1V1);
    MoveCheckConfig c = loose();
    MoveCheck one(ev, c);
    c.threads = 3;
    MoveCheck three(ev, c);
    Search search(ev, sims(12));
    int n = 0;
    for (const Point& p : points(board, 5, 7)) {
        if (!one.applies(board, p.d)) continue;
        const SearchResult r = search.run(board, p.state, p.belief, p.d, 1);
        const ReviewedMove a = one.review(board, p.state, p.belief, p.d, r, 9);
        const ReviewedMove b = three.review(board, p.state, p.belief, p.d, r, 9);
        CHECK(same(a.action, b.action));
        CHECK(a.gain == b.gain);
        CHECK(a.evaluations == b.evaluations);
        ++n;
    }
    CHECK(n > 5);
}

TEST_CASE("bad move check settings are refused", "[check]") {
    const GraphNet net = graph_net(6);
    const GraphEvaluator ev(net);
    const auto refused = [&](auto change) {
        MoveCheckConfig c;
        change(c);
        REQUIRE_THROWS_AS(MoveCheck(ev, c), invalid_argument);
    };
    refused([](auto& c) { c.candidates = 1; });
    refused([](auto& c) { c.screen = 0; });
    refused([](auto& c) { c.confirm = 1; });
    refused([](auto& c) { c.turns = -1; });
    refused([](auto& c) { c.z = -1; });
    refused([](auto& c) { c.min_gain = NAN; });
    refused([](auto& c) { c.batch = 0; });
    refused([](auto& c) { c.max_batch = 0; });
    refused([](auto& c) { c.threads = 0; });
    refused([](auto& c) { c.local_sixteenths = -1; });
    MoveCheck check(ev, {});
    SearchPlayer raw(ev, sims(0));
    REQUIRE_THROWS_AS(raw.set_review(&check), invalid_argument);
    const Board board = random_board(1, Variant::DCOG_1V1);
    const GameState s = initial_state(board);
    REQUIRE_THROWS_AS(
        check.review(board, s, initial_belief(), next_decision(board, s), SearchResult{}, 1),
        invalid_argument);
}
