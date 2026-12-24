// Tests for search.h (information-set MCTS) and players.h (the match players), written from the
// headers.
//
// Real positions come from games of greedy bots with every seat's belief tracked from the events,
// as play_game does; the networks are small random MLPs with a value head (mlp_testing.h), whose
// numbers mean nothing but are fixed by their seed. The hand-checkable positions are edited
// states (fixtures.h) searched with a scripted network: the same logits and value for every
// observation, so whatever the search finds comes from the tree, not the net.

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "catan/belief.h"
#include "catan/board.h"
#include "catan/chance.h"
#include "catan/encode.h"
#include "catan/mask.h"
#include "catan/match.h"
#include "catan/mlp.h"
#include "catan/players.h"
#include "catan/policy.h"
#include "catan/rng.h"
#include "catan/rules.h"
#include "catan/sample.h"
#include "catan/search.h"
#include "catan/topology.h"
#include "mlp_testing.h"
#include "support/fixtures.h"

using namespace std;
using namespace catan;
using namespace catan::test;

namespace {

// ---- networks -----------------------------------------------------------------------------------

const Mlp& value_net() {
    static const Mlp net = parse_tensors(random_tensors(21, 16, 1, true, 2.0f));
    return net;
}

// Counts forward passes (single-threaded use).
class Counting final : public Network {
public:
    explicit Counting(const Network& inner) : inner_(inner) {}
    bool has_value() const override { return inner_.has_value(); }
    void forward(const uint8_t* obs, float* logits, float* value, Scratch& s) const override {
        ++calls;
        inner_.forward(obs, logits, value, s);
    }
    mutable long calls = 0;

private:
    const Network& inner_;
};

// The same output for every observation: logit 0 for every entry but the listed types', and
// `value` for every seat.
class Scripted final : public Network {
public:
    Scripted(initializer_list<pair<ActionType, float>> types, float value) : value_(value) {
        for (const auto& [t, logit] : types) logits_[MASK_TYPE + idx(t)] = logit;
    }
    bool has_value() const override { return true; }
    void forward(const uint8_t*, float* logits, float* value, Scratch&) const override {
        copy(logits_.begin(), logits_.end(), logits);
        if (value) *value = value_;
    }

private:
    array<float, MASK_SIZE> logits_{};
    float value_;
};

// ---- positions ----------------------------------------------------------------------------------

struct Position {
    uint64_t seed = 0;  // the game's seed (its board's)
    Board board;
    GameState state;
    BeliefState belief;
    Decision decision;
};

// Every `every`-th decision with a choice in `games` games of greedy bots.
vector<Position> positions(int games, int every, Variant variant = Variant::STANDARD) {
    vector<Position> out;
    const auto greedy = make_greedy_policy();
    int counter = 0;
    for (uint64_t seed = 1; seed <= static_cast<uint64_t>(games); ++seed) {
        const Board board = random_board(seed, variant);
        GameState s = initial_state(board);
        BeliefState belief = initial_belief();
        for (Decision d = next_decision(board, s); d.kind != DecisionKind::TERMINAL;
             d = next_decision(board, s)) {
            EventList events;
            if (d.kind == DecisionKind::CHANCE) {
                events = apply_chance(board, s, sample_chance(d.chance, s, seed));
            } else {
                if (d.n_legal > 1 && counter++ % every == 0) {
                    out.push_back({seed, board, s, belief, d});
                }
                const uint64_t rng = random_u64(seed, 100 + d.player, s.pub.ply);
                events = apply(board, s, greedy->choose(board, s, d, rng));
            }
            observe(belief, s.pub, events);
        }
    }
    return out;
}

const vector<Position>& some_positions() {
    static const vector<Position> p = positions(6, 13);
    return p;
}

// Every other one, for the checks that search each position many times.
const vector<Position>& fewer_positions() {
    static const vector<Position> p = [] {
        vector<Position> out;
        for (size_t i = 0; i < some_positions().size(); i += 2) out.push_back(some_positions()[i]);
        return out;
    }();
    return p;
}

// Everyone knows their own hand and nothing else of the others' (an edited position's belief).
BeliefState own_hands_only(const GameState& s) {
    BeliefState b = initial_belief();
    for (int o = 0; o < NUM_PLAYERS; ++o) {
        for (int t = 0; t < NUM_PLAYERS; ++t) {
            HandBelief& h = b.hand[o][t];
            h.known = o == t ? s.hid.hands[t] : array<uint8_t, NUM_RES>{};
            h.unknown = o == t ? 0 : s.pub.hand_size[t];
        }
    }
    return b;
}

// Seat 0 to move in MAIN on random_board(5), its two setup settlements upgraded to cities, a third
// settlement on the first free spot (`spare`), `vp_cards` VP cards, and the given hand; no other
// seat holds a card. With 4 VP cards seat 0 has 9 points, and a city at `spare` wins.
struct Edited {
    Board board = random_board(5);
    GameState state;
    BeliefState belief;
    int spare = -1;

    Edited(int vp_cards, initializer_list<pair<Resource, int>> hand) {
        state = random_setup(board, 5);
        clear_hands(state);
        for (int v = 0; v < NUM_VERTICES; ++v) {
            if (vertex_owner(state.pub.vertex[v]) == 0) place_city(state, 0, v);
        }
        for (int v = 0; v < NUM_VERTICES && spare < 0; ++v) {
            bool free = state.pub.vertex[v] == 0;
            for (const uint8_t n : topology().vertex_vertices[v]) {
                if (n != NONE && state.pub.vertex[n] != 0) free = false;
            }
            if (free) spare = v;
        }
        place_settlement(state, 0, spare);
        if (vp_cards) give_dev(state, 0, DevCard::VICTORY_POINT, vp_cards);
        set_main(state, 0);
        for (const auto& [r, n] : hand) give(state, 0, r, n);
        belief = own_hands_only(state);
    }

    Decision decision() const { return next_decision(board, state); }
};

// ---- comparisons --------------------------------------------------------------------------------

bool same_action(Action a, Action b) { return a.type == b.type && a.arg == b.arg; }

// Bit for bit: the same choice and the same tree statistics.
bool same(const SearchResult& a, const SearchResult& b) {
    if (!same_action(a.action, b.action) || a.forced != b.forced ||
        a.simulations != b.simulations || a.evaluations != b.evaluations ||
        a.nodes != b.nodes || a.max_depth != b.max_depth || a.root.size() != b.root.size()) {
        return false;
    }
    for (size_t i = 0; i < a.root.size(); ++i) {
        const RootMove& x = a.root[i];
        const RootMove& y = b.root[i];
        if (!same_action(x.action, y.action) || x.visits != y.visits ||
            memcmp(&x.prior, &y.prior, sizeof x.prior) != 0 ||
            memcmp(x.value.data(), y.value.data(), sizeof x.value) != 0) {
            return false;
        }
    }
    return true;
}

SearchConfig config(int sims, OpponentModel opponents = OpponentModel::NETWORK,
                    Leaf leaf = Leaf::VALUE) {
    SearchConfig c;
    c.simulations = sims;
    c.determinizations = 4;
    c.opponents = opponents;
    c.leaf = leaf;
    return c;
}

// The configurations every property is checked under (network rollouts are slow: fewer).
vector<SearchConfig> variants(int sims) {
    vector<SearchConfig> out = {config(sims), config(sims, OpponentModel::POLICY),
                                config(sims, OpponentModel::GREEDY),
                                config(sims, OpponentModel::NETWORK, Leaf::GREEDY_ROLLOUT),
                                config(sims, OpponentModel::GREEDY, Leaf::GREEDY_ROLLOUT)};
    SearchConfig shared = config(sims, OpponentModel::POLICY);
    shared.value_share = true;
    shared.determinizations = 1;
    out.push_back(shared);
    return out;
}

SearchResult search(const Network& net, const SearchConfig& c, const Position& p, uint64_t seed) {
    Search s(net, c);
    return s.run(p.board, p.state, p.belief, p.decision, seed);
}

uint32_t visits_of(const SearchResult& r, Action a) {
    for (const RootMove& m : r.root) {
        if (same_action(m.action, a)) return m.visits;
    }
    return 0;
}

const RootMove* root_move(const SearchResult& r, Action a) {
    for (const RootMove& m : r.root) {
        if (same_action(m.action, a)) return &m;
    }
    return nullptr;
}

}  // namespace

// ---- legality and determinism -------------------------------------------------------------------

TEST_CASE("search players choose legal moves through whole games") {
    SearchPlayer net_opponents(value_net(), config(8));
    SearchPlayer policy_opponents(value_net(), config(8, OpponentModel::POLICY));
    SearchPlayer greedy_opponents(value_net(), config(8, OpponentModel::GREEDY));
    SearchPlayer rollouts(value_net(), config(3, OpponentModel::GREEDY, Leaf::GREEDY_ROLLOUT));
    int searched = 0;
    for (uint64_t seed = 1; seed <= 2; ++seed) {
        // Four kinds of searcher, each in a different seat in each game.
        array<Policy*, NUM_PLAYERS> seats{&net_opponents, &policy_opponents, &greedy_opponents,
                                          &rollouts};
        rotate(seats.begin(), seats.begin() + seed, seats.end());
        const Board board = random_board(seed);
        GameState s = initial_state(board);
        BeliefState belief = initial_belief();
        Decision d = next_decision(board, s);
        for (; d.kind != DecisionKind::TERMINAL; d = next_decision(board, s)) {
            EventList events;
            if (d.kind == DecisionKind::CHANCE) {
                events = apply_chance(board, s, sample_chance(d.chance, s, seed));
            } else {
                const uint64_t rng = random_u64(seed, 100 + d.player, s.pub.ply);
                const Action a = seats[d.player]->choose_with_belief(board, s, belief, d, rng);
                REQUIRE(is_legal(d.mask, d.phase, a));
                events = apply(board, s, a);
            }
            observe(belief, s.pub, events);
        }
        CHECK(s.pub.phase == Phase::TERMINAL);
    }
    for (const SearchPlayer* p :
         {&net_opponents, &policy_opponents, &greedy_opponents, &rollouts}) {
        CHECK(p->stats().searched > 20);
        CHECK(p->stats().searched < p->stats().decisions);  // forced moves are not searched
        searched += static_cast<int>(p->stats().searched);
    }
    INFO("searched " << searched);
    CHECK(searched > 100);
}

TEST_CASE("the same seed gives the same search, bit for bit; another seed another") {
    REQUIRE(some_positions().size() >= 60);
    REQUIRE(fewer_positions().size() >= 30);
    for (const SearchConfig& c : variants(24)) {
        int differs = 0;
        for (const Position& p : fewer_positions()) {
            const SearchResult a = search(value_net(), c, p, 7);
            const SearchResult b = search(value_net(), c, p, 7);
            REQUIRE(same(a, b));
            REQUIRE(is_legal(p.decision.mask, p.decision.phase, a.action));
            differs += !same(a, search(value_net(), c, p, 8));
        }
        // The seed picks the deals and the chance outcomes, so it changes most searches.
        CHECK(differs > static_cast<int>(fewer_positions().size()) / 2);
    }
}

TEST_CASE("a Search object reused for many decisions gives each the fresh object's result") {
    Search reused(value_net(), config(24));
    for (const Position& p : some_positions()) {
        const SearchResult r = reused.run(p.board, p.state, p.belief, p.decision, 3);
        REQUIRE(same(r, search(value_net(), config(24), p, 3)));
    }
}

TEST_CASE("the search does not depend on the thread it runs on") {
    const vector<Position>& ps = some_positions();
    vector<SearchResult> serial;
    for (const Position& p : ps) serial.push_back(search(value_net(), config(24), p, 11));

    vector<SearchResult> parallel(ps.size());
    vector<thread> pool;
    for (int t = 0; t < 3; ++t) {
        pool.emplace_back([&, t] {
            Search s(value_net(), config(24));
            for (size_t i = t; i < ps.size(); i += 3) {
                parallel[i] = s.run(ps[i].board, ps[i].state, ps[i].belief, ps[i].decision, 11);
            }
        });
    }
    for (thread& t : pool) t.join();
    for (size_t i = 0; i < ps.size(); ++i) REQUIRE(same(serial[i], parallel[i]));
}

TEST_CASE("matches with search players do not depend on the thread count") {
    const LineupFactory make = [] {
        array<shared_ptr<Policy>, NUM_PLAYERS> lineup;
        lineup[0] = make_shared<SearchPlayer>(value_net(), config(6));
        lineup[1] = make_shared<NetworkPlayer>(value_net(), true);
        lineup[2] = make_greedy_policy();
        lineup[3] = lineup[2];
        return lineup;
    };
    const MatchResult one = run_match(make, 1, 3, 1);
    const MatchResult three = run_match(make, 1, 3, 3);
    REQUIRE(one.results.size() == 4);
    REQUIRE(three.results.size() == 4);
    for (size_t j = 0; j < one.results.size(); ++j) {
        const GameResult& a = one.results[j];
        const GameResult& b = three.results[j];
        CHECK((a.seed == b.seed && a.winner == b.winner && a.vp == b.vp && a.turns == b.turns &&
               a.decisions == b.decisions));
    }
    for (int i = 0; i < NUM_PLAYERS; ++i) {
        CHECK(one.entrant[i].wins == three.entrant[i].wins);
        CHECK(one.entrant[i].mean_vp == three.entrant[i].mean_vp);
    }
    CHECK(strcmp(one.entrant[0].name, "search") == 0);
    CHECK(strcmp(one.entrant[1].name, "net-sample") == 0);
}

// ---- no cheating --------------------------------------------------------------------------------

TEST_CASE("the search reads nothing the searcher cannot see") {
    // The truth redealt: opponents' hands, their development cards and the deck dealt again
    // consistently with the searcher's observations, and every other seat's belief row rewritten
    // to match the new deal. The searcher's observation history is unchanged, so its search must
    // be the same, bit for bit.
    int redealt = 0, compared = 0;
    uint64_t k = 0;
    for (const Position& p : some_positions()) {
        const uint8_t me = p.decision.player;
        Position other = p;
        other.state = resample_hidden(p.board, p.state, p.belief, me, 1000 + k++);
        other.belief = resampled_belief(p.belief, other.state, me);
        other.decision = next_decision(p.board, other.state);
        REQUIRE(other.decision.kind == DecisionKind::PLAYER);
        REQUIRE(other.decision.player == me);
        REQUIRE(count_legal(other.decision.mask, other.decision.phase) ==
                count_legal(p.decision.mask, p.decision.phase));
        // Observer `me` cannot tell the two apart.
        Observation a, b;
        encode(p.board, p.state, p.belief, me, a);
        encode(p.board, other.state, other.belief, me, b);
        REQUIRE(a == b);
        const bool hidden_differs =
            memcmp(&other.state.hid, &p.state.hid, sizeof(HiddenState)) != 0;
        redealt += hidden_differs;

        for (const SearchConfig& c : variants(16)) {
            const SearchResult x = search(value_net(), c, p, 5);
            const SearchResult y = search(value_net(), c, other, 5);
            REQUIRE(same(x, y));
            ++compared;
        }
    }
    INFO("redealt " << redealt << " of " << some_positions().size());
    CHECK(redealt > static_cast<int>(some_positions().size()) / 2);
    CHECK(compared >= 300);
}

TEST_CASE("network rollouts read nothing the searcher cannot see either") {
    // Slow (whole games per leaf), so a few late positions with short games ahead.
    const SearchConfig c = config(3, OpponentModel::NETWORK, Leaf::NETWORK_ROLLOUT);
    const vector<Position>& ps = some_positions();
    int compared = 0;
    for (size_t i = 0; i < ps.size() && compared < 4; ++i) {
        const Position& p = ps[i];
        if (p.state.pub.public_vp[p.state.pub.current_player] < 6) continue;
        Position other = p;
        other.state = resample_hidden(p.board, p.state, p.belief, p.decision.player, 77 + i);
        other.belief = resampled_belief(p.belief, other.state, p.decision.player);
        other.decision = next_decision(p.board, other.state);
        const SearchResult x = search(value_net(), c, p, 9);
        REQUIRE(same(x, search(value_net(), c, other, 9)));
        REQUIRE(x.evaluations > 3);  // the rollouts' forward passes
        ++compared;
    }
    CHECK(compared == 4);
}

// ---- the budget ---------------------------------------------------------------------------------

TEST_CASE("with 0 or 1 simulations the search is the network's top move") {
    Network::Scratch scratch;
    NetworkPlayer top(value_net(), false);
    for (const Position& p : some_positions()) {
        Observation obs;
        MaskBuffer mask;
        float logits[MASK_SIZE];
        encode(p.board, p.state, p.belief, p.decision.player, obs);
        encode_mask(p.decision, mask);
        value_net().forward(obs.data(), logits, nullptr, scratch);
        const Action want = top_move(logits, mask.data(), p.decision.phase);
        for (const int sims : {0, 1}) {
            for (SearchConfig c : variants(sims)) {
                const SearchResult r = search(value_net(), c, p, 1);
                REQUIRE(same_action(r.action, want));
                REQUIRE(r.simulations == 0);
                REQUIRE(r.evaluations == 1);
                REQUIRE(r.root.empty());
            }
        }
        REQUIRE(same_action(top.choose_with_belief(p.board, p.state, p.belief, p.decision, 0),
                            want));
    }
}

TEST_CASE("the budget is respected: simulations, root visits and forward passes") {
    int deep = 0;
    for (const Position& p : fewer_positions()) {
        for (const int sims : {2, 17, 40}) {
            for (const SearchConfig& c : variants(sims)) {
                Counting net(value_net());
                const SearchResult r = search(net, c, p, 2);
                REQUIRE(r.simulations == sims);
                REQUIRE(r.evaluations == net.calls);
                uint32_t visits = 0;
                double priors = 0;
                for (const RootMove& m : r.root) {
                    visits += m.visits;
                    priors += m.prior;
                }
                // The first simulation evaluates the root; every later one takes a root move.
                REQUIRE(visits == static_cast<uint32_t>(sims - 1));
                REQUIRE(r.root.size() == static_cast<size_t>(p.decision.n_legal));
                REQUIRE(fabs(priors - 1) < 1e-5);
                // One evaluation per simulation at most (none for one ending the game): 4 forward
                // passes when every seat's value is needed, 1 when only the searcher chooses.
                // Against the policy model, each opponent node also costs one when first reached
                // with a choice (its priors), so no more than one per node.
                const bool all_values = c.opponents == OpponentModel::NETWORK || c.value_share;
                const int per_leaf = c.leaf == Leaf::VALUE && all_values ? 4 : 1;
                REQUIRE(r.evaluations >= per_leaf);  // the root's
                if (c.opponents == OpponentModel::POLICY) {
                    REQUIRE(r.evaluations <= per_leaf * r.nodes);
                } else {
                    REQUIRE(r.evaluations <= per_leaf * sims);
                    if (c.leaf == Leaf::VALUE) REQUIRE(r.evaluations % per_leaf == 0);
                }
                deep += r.max_depth > 2;
            }
        }
    }
    CHECK(deep > 100);  // the trees do grow below the root
}

// ---- adaptive budgets ----------------------------------------------------------------------------

namespace {

// Visits of the most visited root move and of the runner-up.
pair<uint32_t, uint32_t> top_two(const SearchResult& r) {
    uint32_t most = 0, second = 0;
    for (const RootMove& m : r.root) {
        second = max(second, min(most, m.visits));
        most = max(most, m.visits);
    }
    return {most, second};
}

// 4-player positions and dcog1v1 ones (zero-sum values, exact chance).
const vector<Position>& both_games() {
    static const vector<Position> p = [] {
        vector<Position> out = fewer_positions();
        for (const Position& q : positions(4, 11, Variant::DCOG_1V1)) out.push_back(q);
        return out;
    }();
    return p;
}

}  // namespace

TEST_CASE("the early stop never changes the move, only the simulations spent") {
    int stopped = 0, searches = 0;
    for (const Position& p : both_games()) {
        for (const int sims : {2, 24, 65}) {
            for (const double c_puct : {0.05, 0.5}) {
                SearchConfig full = config(sims);
                full.c_puct = c_puct;
                SearchConfig early = full;
                early.early_stop = true;
                const SearchResult a = search(value_net(), full, p, 7);
                const SearchResult b = search(value_net(), early, p, 7);
                REQUIRE(same_action(a.action, b.action));
                REQUIRE(a.simulations == sims);
                REQUIRE(b.simulations <= sims);
                REQUIRE(b.evaluations <= a.evaluations);
                if (b.simulations < sims) {
                    const auto [most, second] = top_two(b);
                    REQUIRE(second + (sims - b.simulations) < most);
                    ++stopped;
                }
                ++searches;
            }
        }
    }
    INFO(stopped << " of " << searches);
    CHECK(stopped > searches / 5);
    CHECK(stopped < searches);
}

TEST_CASE("close decisions are extended, clear ones are not, and the cap holds") {
    int extended = 0, capped = 0, fixed = 0, saved = 0;
    for (const Position& p : both_games()) {
        const SearchConfig base = config(24);
        SearchConfig extend = base;
        extend.max_simulations = 60;
        SearchConfig both = extend;
        both.early_stop = true;
        const SearchResult plain = search(value_net(), base, p, 3);
        const SearchResult r = search(value_net(), extend, p, 3);
        const auto [most, second] = top_two(plain);
        if (second < base.extend_ratio * most) {
            REQUIRE(same(plain, r));
            ++fixed;
        } else {
            REQUIRE(r.simulations > 24);
            REQUIRE(r.simulations <= 60);
            const auto [m, s] = top_two(r);
            if (r.simulations < 60) REQUIRE(s < base.extend_ratio * m);
            ++extended;
            capped += r.simulations == 60;
        }
        // The early stop does not change the extended search's move either.
        const SearchResult q = search(value_net(), both, p, 3);
        REQUIRE(same_action(q.action, r.action));
        REQUIRE(q.simulations <= r.simulations);
        saved += q.simulations < r.simulations;
    }
    CHECK(extended > 5);
    CHECK(capped > 0);
    CHECK(fixed > 5);
    CHECK(saved > 5);
}

TEST_CASE("Search refuses adaptive budgets it does not define") {
    SearchConfig c = config(24);
    c.max_simulations = 23;
    CHECK_THROWS_AS(Search(value_net(), c), invalid_argument);
    c.max_simulations = 24;
    CHECK_NOTHROW(Search(value_net(), c));
    for (const double ratio : {0.0, 1.5}) {
        c.extend_ratio = ratio;
        CHECK_THROWS_AS(Search(value_net(), c), invalid_argument);
    }
    c = config(24);
    c.early_stop = true;
    c.temperature = 1;
    CHECK_THROWS_AS(Search(value_net(), c), invalid_argument);
    c.temperature = 0;
    c.root = RootMode::GUMBEL;
    CHECK_THROWS_AS(Search(value_net(), c), invalid_argument);
}

TEST_CASE("forced decisions are returned without a forward pass") {
    int forced = 0;
    const auto greedy = make_greedy_policy();
    for (uint64_t seed = 1; seed <= 2; ++seed) {
        const Board board = random_board(seed);
        GameState s = initial_state(board);
        BeliefState belief = initial_belief();
        for (Decision d = next_decision(board, s); d.kind != DecisionKind::TERMINAL;
             d = next_decision(board, s)) {
            EventList events;
            if (d.kind == DecisionKind::CHANCE) {
                events = apply_chance(board, s, sample_chance(d.chance, s, seed));
            } else {
                if (d.n_legal == 1 && forced < 40) {
                    Counting net(value_net());
                    Search search(net, config(50));
                    const SearchResult r = search.run(board, s, belief, d, 1);
                    REQUIRE(r.forced);
                    REQUIRE(same_action(r.action, nth_legal(d.mask, d.phase, 0)));
                    REQUIRE(net.calls == 0);
                    ++forced;
                }
                events = apply(board, s, greedy->choose(board, s, d, s.pub.ply));
            }
            observe(belief, s.pub, events);
        }
    }
    CHECK(forced == 40);
}

TEST_CASE("Search refuses bad configurations and non-player decisions") {
    SearchConfig c = config(8);
    c.simulations = -1;
    CHECK_THROWS_AS(Search(value_net(), c), invalid_argument);
    c = config(8);
    c.determinizations = 0;
    CHECK_THROWS_AS(Search(value_net(), c), invalid_argument);
    c = config(8);
    c.c_puct = -1;
    CHECK_THROWS_AS(Search(value_net(), c), invalid_argument);
    c = config(8);
    c.temperature = -0.5;
    CHECK_THROWS_AS(Search(value_net(), c), invalid_argument);
    const Mlp no_value = parse_tensors(random_tensors(3, 8, 1, false));
    CHECK_THROWS_AS(Search(no_value, config(8)), invalid_argument);
    CHECK_NOTHROW(Search(no_value, config(8, OpponentModel::NETWORK, Leaf::GREEDY_ROLLOUT)));

    const Position& p = some_positions()[0];
    Search s(value_net(), config(8));
    Decision chance = p.decision;
    chance.kind = DecisionKind::CHANCE;
    CHECK_THROWS_AS(s.run(p.board, p.state, p.belief, chance, 1), invalid_argument);
    // Zero-sum values are for two players; these positions have four.
    REQUIRE(p.board.rules.num_players == 4);
    SearchConfig zero_sum = config(8);
    zero_sum.values = LeafValues::ZERO_SUM;
    Search four(value_net(), zero_sum);
    CHECK_THROWS_AS(four.run(p.board, p.state, p.belief, p.decision, 1), invalid_argument);
    CHECK_THROWS_AS(leaf_values_from("zero-sum"), invalid_argument);
    CHECK_THROWS_AS(chance_mode_from("stratified"), invalid_argument);
    CHECK(leaf_values_from("zerosum") == LeafValues::ZERO_SUM);
    CHECK(chance_mode_from("exact") == ChanceMode::EXACT);
    NetworkPlayer net(value_net(), false);
    SearchPlayer searcher(value_net(), config(8));
    CHECK_THROWS_AS(net.choose(p.board, p.state, p.decision, 1), logic_error);
    CHECK_THROWS_AS(searcher.choose(p.board, p.state, p.decision, 1), logic_error);
}

// ---- values -------------------------------------------------------------------------------------

TEST_CASE("terminal values: 1 for the winner and 0 for the others; 0 for all at the turn cap") {
    // Seat 0 has 9 points and a city's cost: the city at `spare` ends the game, won.
    const Edited win(4, {{Resource::GRAIN, 2}, {Resource::ORE, 3}});
    const Action city{ActionType::BUILD_CITY, static_cast<uint8_t>(win.spare)};
    REQUIRE(is_legal(win.decision().mask, win.decision().phase, city));
    GameState after = win.state;
    apply(win.board, after, city);
    REQUIRE(after.pub.phase == Phase::TERMINAL);

    const Scripted flat({}, 0.3f);
    for (SearchConfig c : variants(64)) {
        Search s(flat, c);
        const SearchResult r = s.run(win.board, win.state, win.belief, win.decision(), 4);
        const RootMove* m = root_move(r, city);
        REQUIRE(m != nullptr);
        REQUIRE(m->visits > 0);
        CHECK(m->value == array<double, NUM_PLAYERS>{1, 0, 0, 0});
    }

    // The turn cap: the last turn's END_TURN ends the game with no winner.
    Edited cap(0, {{Resource::GRAIN, 2}, {Resource::ORE, 3}});
    cap.state.pub.turn = TURN_CAP - 1;
    const Action end{ActionType::END_TURN, 0};
    for (SearchConfig c : variants(64)) {
        Search s(flat, c);
        const SearchResult r = s.run(cap.board, cap.state, cap.belief, cap.decision(), 4);
        const RootMove* m = root_move(r, end);
        REQUIRE(m != nullptr);
        REQUIRE(m->visits > 0);
        CHECK(m->value == array<double, NUM_PLAYERS>{0, 0, 0, 0});
    }
}

TEST_CASE("search finds the winning city that the network's top move passes up") {
    // The network prefers to end the turn (logit 2 against 0: P = 0.88) and values everything
    // alike, so its top move passes. One simulation through the city reaches the end of the game
    // with value 1, against 0.3 everywhere else; PUCT tries it once END_TURN has about 7 visits,
    // and from then on the city takes the visits.
    const Edited win(4, {{Resource::GRAIN, 2}, {Resource::ORE, 3}});
    const Action city{ActionType::BUILD_CITY, static_cast<uint8_t>(win.spare)};
    const Scripted net({{ActionType::END_TURN, 2.0f}}, 0.3f);
    const Decision d = win.decision();

    Search raw(net, config(1));
    const SearchResult top = raw.run(win.board, win.state, win.belief, d, 1);
    REQUIRE(top.action.type == ActionType::END_TURN);

    Search search(net, config(64));
    const SearchResult r = search.run(win.board, win.state, win.belief, d, 1);
    CHECK(same_action(r.action, city));
    CHECK(visits_of(r, city) > visits_of(r, {ActionType::END_TURN, 0}));
}

TEST_CASE("search finds a two-step win: a bank trade for the missing ore, then the city") {
    // Seat 0 has 9 points, 2 grain, 2 ore and 4 brick: a city needs one more ore, which a 4:1 bank
    // trade of brick gives. The network prefers to end the turn (P = 0.73), so its top move passes;
    // the search sees through the trade (BANK_EXCHANGE brick, then receive ore: two decisions) to
    // the winning city, and plays all three moves.
    const Edited win(4, {{Resource::GRAIN, 2}, {Resource::ORE, 2}, {Resource::BRICK, 4}});
    const Scripted net({{ActionType::END_TURN, 1.0f}}, 0.3f);
    GameState s = win.state;
    BeliefState belief = win.belief;

    Search raw(net, config(0));
    REQUIRE(raw.run(win.board, s, belief, next_decision(win.board, s), 1).action.type ==
            ActionType::END_TURN);

    Search search(net, config(400));
    const Action want[] = {{ActionType::BANK_EXCHANGE, static_cast<uint8_t>(Resource::BRICK)},
                           {ActionType::BANK_EXCHANGE, static_cast<uint8_t>(Resource::ORE)},
                           {ActionType::BUILD_CITY, static_cast<uint8_t>(win.spare)}};
    for (const Action& a : want) {
        const Decision d = next_decision(win.board, s);
        REQUIRE(d.kind == DecisionKind::PLAYER);
        const SearchResult r = search.run(win.board, s, belief, d, 2);
        INFO("phase " << static_cast<int>(d.phase) << " chose " << idx(r.action.type) << "/"
                      << int(r.action.arg));
        REQUIRE(same_action(r.action, a));
        observe(belief, s.pub, apply(win.board, s, r.action));
    }
    CHECK(s.pub.phase == Phase::TERMINAL);
    CHECK(s.pub.current_player == 0);
}

// ---- choosing -----------------------------------------------------------------------------------

TEST_CASE("temperature draws visited root moves, deterministically by seed") {
    SearchConfig c = config(32);
    c.temperature = 1;
    int moved = 0;
    for (const Position& p : some_positions()) {
        const SearchResult a = search(value_net(), c, p, 6);
        REQUIRE(same(a, search(value_net(), c, p, 6)));
        REQUIRE(visits_of(a, a.action) > 0);
        SearchConfig greedy_choice = c;
        greedy_choice.temperature = 0;
        const SearchResult b = search(value_net(), greedy_choice, p, 6);
        // The same tree; only the final draw differs.
        REQUIRE(a.root.size() == b.root.size());
        for (size_t i = 0; i < a.root.size(); ++i) REQUIRE(a.root[i].visits == b.root[i].visits);
        uint32_t most = 0;
        for (const RootMove& m : b.root) most = max(most, m.visits);
        REQUIRE(visits_of(b, b.action) == most);
        moved += !same_action(a.action, b.action);
    }
    CHECK(moved > 0);
}

TEST_CASE("the network player: top move, or legal moves drawn from its distribution") {
    NetworkPlayer top(value_net(), false);
    NetworkPlayer sampler(value_net(), true);
    CHECK(strcmp(top.name(), "net") == 0);
    CHECK(strcmp(sampler.name(), "net-sample") == 0);
    int differs = 0;
    for (const Position& p : some_positions()) {
        const auto play = [&](Policy& who) {
            return who.choose_with_belief(p.board, p.state, p.belief, p.decision, 9);
        };
        const Action a = play(sampler);
        REQUIRE(is_legal(p.decision.mask, p.decision.phase, a));
        REQUIRE(same_action(a, play(sampler)));
        differs += !same_action(a, play(top));
    }
    CHECK(differs > 0);
    CHECK(top.stats().searched == static_cast<int64_t>(some_positions().size()));
    CHECK(top.stats().evaluations == top.stats().searched);
}
