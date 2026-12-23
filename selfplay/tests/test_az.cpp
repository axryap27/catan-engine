// Tests for az.h (search self-play for expert iteration) and the stepwise search it drives
// (search.h's start / requests / answer, and root noise), with small random 1v1 GraphNets on the
// portable backend (bit-exact in any batch).
//
//   CATAN_AZ_BENCH_NET=path     the "[.bench]" case's GraphNet file (default: a random small net)
//   CATAN_AZ_BENCH_GAMES=n      its games (default 24)

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "catan/az.h"
#include "catan/batch_rollout.h"
#include "catan/belief.h"
#include "catan/board.h"
#include "catan/chance.h"
#include "catan/encode.h"
#include "catan/evaluator.h"
#include "catan/expert.h"
#include "catan/graph_encode.h"
#include "catan/graphnet.h"
#include "catan/mask_layout.h"
#include "catan/policy.h"
#include "catan/rng.h"
#include "catan/rules.h"
#include "catan/sample.h"
#include "catan/search.h"
#include "graph_testing.h"

using namespace std;
using namespace catan;

namespace {

namespace gt = catan::graph_testing;

GraphNet graph_net(uint64_t seed, bool two_player_mask = true) {
    gt::Spec s;
    s.fc = GRAPH_CORNER_FEATURES;
    s.fe = GRAPH_EDGE_FEATURES;
    s.ft = GRAPH_TILE_FEATURES;
    s.fg = GRAPH_GLOBAL_FEATURES;
    s.feature_version = GRAPH_FEATURE_VERSION;
    if (two_player_mask) {
        s.sections.clear();
        for (const MaskSection& m : GRAPH_MASK_SECTIONS) s.sections.emplace_back(string(m.name), m.size);
    }
    const gt::File f = gt::random_file(s, seed);
    return GraphNet::parse(f.bytes.data(), f.bytes.size());
}

struct Point {
    Board board;
    GameState state;
    BeliefState belief;
    Decision decision;
};

// Decisions with a choice from a greedy dcog1v1 game, every `every` plies.
vector<Point> dcog_points(uint64_t seed, int every = 9) {
    vector<Point> out;
    const Board board = random_board(seed, Variant::DCOG_1V1);
    GameState s = initial_state(board);
    BeliefState b = initial_belief();
    const auto greedy = make_greedy_policy();
    for (Decision d = next_decision(board, s); d.kind != DecisionKind::TERMINAL;
         d = next_decision(board, s)) {
        EventList ev;
        if (d.kind == DecisionKind::CHANCE) {
            ev = apply_chance(board, s, sample_chance(d.chance, s, seed));
        } else {
            if (d.n_legal > 1 && s.pub.ply % every == 0) out.push_back({board, s, b, d});
            ev = apply(board, s, greedy->choose(board, s, d, random_u64(seed, 1, s.pub.ply)));
        }
        observe(b, s.pub, ev);
    }
    return out;
}

bool same_action(Action a, Action b) { return a.type == b.type && a.arg == b.arg; }

void require_same(const SearchResult& a, const SearchResult& b) {
    REQUIRE(same_action(a.action, b.action));
    REQUIRE(a.simulations == b.simulations);
    REQUIRE(a.evaluations == b.evaluations);
    REQUIRE(a.nodes == b.nodes);
    REQUIRE(a.root.size() == b.root.size());
    for (size_t i = 0; i < a.root.size(); ++i) {
        REQUIRE(same_action(a.root[i].action, b.root[i].action));
        REQUIRE(a.root[i].visits == b.root[i].visits);
        REQUIRE(a.root[i].prior == b.root[i].prior);
        REQUIRE(a.root[i].value == b.root[i].value);
    }
}

// Drives many searches stepwise at once, every round's requests in one forward pass.
vector<SearchResult> run_batched(const GraphEvaluator& ev, const SearchConfig& c,
                                 const vector<Point>& pts, uint64_t seed) {
    vector<unique_ptr<Search>> searches;
    for (size_t i = 0; i < pts.size(); ++i) {
        searches.push_back(make_unique<Search>(ev, c));
        const Point& p = pts[i];
        searches[i]->start(p.board, p.state, p.belief, p.decision, seed + i);
    }
    EvalScratch scratch;
    vector<uint8_t> inputs;
    vector<float> logits, values;
    for (;;) {
        size_t rows = 0;
        for (const auto& s : searches) {
            if (!s->done()) rows += s->requests().size();
        }
        if (rows == 0) break;
        inputs.resize(rows * ev.input_bytes());
        logits.resize(rows * MASK_SIZE);
        values.resize(rows);
        size_t j = 0;
        for (const auto& s : searches) {
            if (s->done()) continue;
            for (const EvalPosition& p : s->requests()) {
                ev.encode_input(p, inputs.data() + ev.input_bytes() * j++);
            }
        }
        ev.forward(inputs.data(), static_cast<int>(rows), nullptr, logits.data(), values.data(),
                   scratch);
        j = 0;
        for (const auto& s : searches) {
            if (s->done()) continue;
            const size_t n = s->requests().size();
            s->answer(logits.data() + j * MASK_SIZE, values.data() + j);
            j += n;
        }
    }
    vector<SearchResult> out;
    for (const auto& s : searches) out.push_back(s->result());
    return out;
}

AzOptions small_options() {
    AzOptions o;
    o.first_seed = 500;
    o.seed = 7;
    o.search.simulations = 8;
    o.search.determinizations = 4;
    o.search.root_noise = 0.25;
    o.fast_simulations = 3;
    o.full_fraction = 0.3;
    o.temperature_turns = 3;
    return o;
}

}  // namespace

TEST_CASE("stepwise search with batched requests gives run()'s result exactly", "[az][search]") {
    const GraphNet net = graph_net(3);
    const GraphEvaluator ev(net);
    vector<Point> pts = dcog_points(11);
    REQUIRE(pts.size() > 10);
    pts.resize(10);
    const vector<pair<LeafValues, ChanceMode>> modes = {
        {LeafValues::AUTO, ChanceMode::AUTO},
        {LeafValues::PER_SEAT, ChanceMode::SAMPLED},
        {LeafValues::ZERO_SUM, ChanceMode::SAMPLED},
        {LeafValues::PER_SEAT, ChanceMode::EXACT}};
    vector<SearchConfig> configs;
    for (const OpponentModel opp : {OpponentModel::NETWORK, OpponentModel::POLICY}) {
        for (const auto& [values, chance] : modes) {
            for (const double noise : {0.0, 0.25}) {
                SearchConfig c;
                c.simulations = 24;
                c.determinizations = 4;
                c.opponents = opp;
                c.root_noise = noise;
                c.values = values;
                c.chance = chance;
                configs.push_back(c);
            }
        }
    }
    for (const SearchConfig& c : configs) {
        const vector<SearchResult> batched = run_batched(ev, c, pts, 100);
        for (size_t i = 0; i < pts.size(); ++i) {
            Search alone(ev, c);
            const Point& p = pts[i];
            require_same(alone.run(p.board, p.state, p.belief, p.decision, 100 + i), batched[i]);
        }
    }
}

TEST_CASE("stepwise search: requests, answers and their checks", "[az][search]") {
    const GraphNet net = graph_net(3);
    const GraphEvaluator ev(net);
    const vector<Point> pts = dcog_points(12);
    const Point& p = pts.at(3);
    SearchConfig c;
    c.simulations = 6;
    c.values = LeafValues::PER_SEAT;
    Search s(ev, c);
    REQUIRE(s.done());  // nothing started
    REQUIRE_THROWS_AS(s.answer(nullptr, nullptr), logic_error);
    s.start(p.board, p.state, p.belief, p.decision, 1);
    REQUIRE_FALSE(s.done());
    REQUIRE_THROWS_AS(s.result(), logic_error);
    // The first request is the root: the searcher's own view; with OpponentModel::NETWORK and
    // per-seat values the other seat's value comes with it.
    REQUIRE(s.requests().size() == 2);
    REQUIRE(s.requests()[0].seat == p.decision.player);
    REQUIRE(s.requests()[1].seat == 1 - p.decision.player);
    vector<float> logits(2 * MASK_SIZE, 0.0f), values(2, 0.5f);
    REQUIRE_THROWS_AS(s.answer(logits.data(), nullptr), logic_error);  // value leaves
    int answers = 0;
    while (!s.done()) {
        const size_t n = s.requests().size();
        REQUIRE(n >= 1);
        logits.assign(n * MASK_SIZE, 0.0f);
        values.assign(n, 0.5f);
        s.answer(logits.data(), values.data());
        ++answers;
    }
    REQUIRE(answers <= c.simulations);
    REQUIRE(s.result().simulations == c.simulations);
    REQUIRE(is_legal(p.decision.mask, p.decision.phase, s.result().action));

    // A forced decision is done at once; 0 or 1 simulations ask for the root's logits only.
    SearchConfig one;
    one.simulations = 1;
    Search top(ev, one);
    top.start(p.board, p.state, p.belief, p.decision, 1);
    REQUIRE(top.requests().size() == 1);
}

TEST_CASE("root noise: deterministic by seed, priors still a distribution", "[az][search]") {
    const GraphNet net = graph_net(5);
    const GraphEvaluator ev(net);
    const vector<Point> pts = dcog_points(13);
    SearchConfig plain;
    plain.simulations = 16;
    SearchConfig noisy = plain;
    noisy.root_noise = 0.5;
    noisy.root_alpha = 0.3;
    int differ = 0;
    for (size_t i = 0; i < 8; ++i) {
        const Point& p = pts.at(i);
        Search a(ev, plain), b(ev, noisy), b2(ev, noisy);
        const SearchResult ra = a.run(p.board, p.state, p.belief, p.decision, 9);
        const SearchResult rb = b.run(p.board, p.state, p.belief, p.decision, 9);
        require_same(rb, b2.run(p.board, p.state, p.belief, p.decision, 9));
        const SearchResult rc = b.run(p.board, p.state, p.belief, p.decision, 10);
        double total = 0;
        bool changed = false, seed_changed = false;
        for (size_t k = 0; k < rb.root.size(); ++k) {
            total += rb.root[k].prior;
            REQUIRE(rb.root[k].prior >= 0);
            if (fabs(rb.root[k].prior - ra.root[k].prior) > 1e-4) changed = true;
            if (fabs(rb.root[k].prior - rc.root[k].prior) > 1e-4) seed_changed = true;
        }
        REQUIRE(fabs(total - 1.0) < 1e-4);
        differ += changed && seed_changed;
    }
    REQUIRE(differ == 8);
    SearchConfig bad = plain;
    bad.root_noise = 1.5;
    REQUIRE_THROWS_AS(Search(ev, bad), invalid_argument);
    bad = plain;
    bad.root_alpha = 0;
    REQUIRE_THROWS_AS(Search(ev, bad), invalid_argument);
}

// ---- 2-player search: zero-sum leaves and exact chance (search.h LeafValues, ChanceMode) ------

namespace {

// One search driven stepwise, each request evaluated alone; what was asked along the way.
struct Driven {
    SearchResult result;
    vector<size_t> sizes;  // requests per answer
    int other_seat = 0;    // answers whose first request was the other seat's
    vector<ChanceNodeStats> chance;
};

Driven drive(const GraphEvaluator& ev, Search& s, const Point& p, uint64_t seed) {
    Driven out;
    s.start(p.board, p.state, p.belief, p.decision, seed);
    EvalScratch scratch;
    vector<float> logits, values;
    while (!s.done()) {
        const vector<EvalPosition>& r = s.requests();
        const size_t n = r.size();
        logits.resize(n * MASK_SIZE);
        values.resize(n);
        for (size_t k = 0; k < n; ++k) {
            ev.evaluate(&r[k], 1, nullptr, logits.data() + k * MASK_SIZE, values.data() + k,
                        scratch);
        }
        out.sizes.push_back(n);
        if (r[0].seat != p.decision.player) ++out.other_seat;
        s.answer(logits.data(), values.data());
    }
    out.result = s.result();
    out.chance = s.chance_nodes();
    return out;
}

}  // namespace

TEST_CASE("zero-sum leaves: one forward pass per expanded leaf, the decider's", "[az][search]") {
    const GraphNet net = graph_net(21);
    const GraphEvaluator ev(net);
    vector<Point> pts = dcog_points(21);
    REQUIRE(pts.size() >= 8);
    pts.resize(8);
    for (const OpponentModel opp : {OpponentModel::NETWORK, OpponentModel::POLICY}) {
        SearchConfig c;  // values AUTO: zero-sum in a 2-player game
        c.simulations = 32;
        c.determinizations = 4;
        c.opponents = opp;
        int other = 0;
        for (size_t i = 0; i < pts.size(); ++i) {
            Search s(ev, c);
            const Driven d = drive(ev, s, pts[i], 30 + i);
            for (const size_t n : d.sizes) REQUIRE(n == 1);
            REQUIRE(d.result.evaluations == static_cast<int>(d.sizes.size()));
            // Under NETWORK every answer is a leaf (the root's the first), at most one per
            // simulation; under POLICY the opponents' nodes ask for their priors mid-descent.
            if (opp == OpponentModel::NETWORK) {
                REQUIRE(d.sizes.size() <= static_cast<size_t>(c.simulations));
            }
            other += d.other_seat;
            // The same search with ZERO_SUM spelled out.
            SearchConfig explicit_c = c;
            explicit_c.values = LeafValues::ZERO_SUM;
            Search e(ev, explicit_c);
            require_same(d.result, e.run(pts[i].board, pts[i].state, pts[i].belief,
                                         pts[i].decision, 30 + i));
        }
        // Opponents' leaves (NETWORK) and nodes (POLICY) are read from the opponent's own view.
        REQUIRE(other > 0);
    }
    // Per-seat values: both seats' value heads at every leaf, two forward passes.
    SearchConfig per_seat;
    per_seat.simulations = 32;
    per_seat.determinizations = 4;
    per_seat.values = LeafValues::PER_SEAT;
    for (size_t i = 0; i < pts.size(); ++i) {
        Search s(ev, per_seat);
        const Driven d = drive(ev, s, pts[i], 30 + i);
        for (const size_t n : d.sizes) REQUIRE(n == 2);
        REQUIRE(d.result.evaluations == 2 * static_cast<int>(d.sizes.size()));
    }
}

TEST_CASE("zero-sum values: the two seats' values sum to 1", "[az][search]") {
    const GraphNet net = graph_net(22);
    const GraphEvaluator ev(net);
    vector<Point> pts = dcog_points(22, 7);
    REQUIRE(pts.size() >= 10);
    pts.resize(10);
    int checked = 0;
    for (const OpponentModel opp : {OpponentModel::NETWORK, OpponentModel::POLICY}) {
        for (const ChanceMode chance : {ChanceMode::SAMPLED, ChanceMode::EXACT}) {
            SearchConfig c;
            c.simulations = 48;
            c.determinizations = 4;
            c.opponents = opp;
            c.chance = chance;
            for (size_t i = 0; i < pts.size(); ++i) {
                Search s(ev, c);
                const Point& p = pts[i];
                const SearchResult r = s.run(p.board, p.state, p.belief, p.decision, 50 + i);
                for (const RootMove& m : r.root) {
                    if (!m.visits) continue;
                    REQUIRE(m.value[0] >= 0);
                    REQUIRE(m.value[1] >= 0);
                    REQUIRE(fabs(m.value[0] + m.value[1] - 1.0) < 1e-9);
                    ++checked;
                }
            }
        }
    }
    REQUIRE(checked > 40);
    // Per-seat values read two value heads that need not sum to 1.
    SearchConfig per_seat;
    per_seat.simulations = 48;
    per_seat.values = LeafValues::PER_SEAT;
    double worst = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
        Search s(ev, per_seat);
        const Point& p = pts[i];
        for (const RootMove& m : s.run(p.board, p.state, p.belief, p.decision, 50 + i).root) {
            if (m.visits) worst = max(worst, fabs(m.value[0] + m.value[1] - 1.0));
        }
    }
    REQUIRE(worst > 1e-3);
}

TEST_CASE("exact chance: outcome visits follow the probabilities", "[az][search]") {
    const GraphNet net = graph_net(23);
    const GraphEvaluator ev(net);
    vector<Point> pts = dcog_points(23, 5);
    REQUIRE(pts.size() >= 12);
    pts.resize(12);
    // Per chance mode: the summed |N(o) - mass(o)| over the outcomes of well-visited chance
    // nodes, and their visits; mass(o) is p(o) summed over the node's selections, its expected
    // visit count.
    double dev[2] = {0, 0}, visits[2] = {0, 0};
    int nodes = 0;
    for (int mode = 0; mode < 2; ++mode) {
        SearchConfig c;
        c.simulations = 300;
        c.determinizations = 4;
        c.chance = mode ? ChanceMode::EXACT : ChanceMode::SAMPLED;
        for (size_t i = 0; i < pts.size(); ++i) {
            Search s(ev, c);
            const Point& p = pts[i];
            s.run(p.board, p.state, p.belief, p.decision, 70 + i);
            for (const ChanceNodeStats& st : s.chance_nodes()) {
                uint32_t sum = 0;
                double mass = 0;
                for (int o = 0; o < 11; ++o) {
                    sum += st.outcome_visits[o];
                    mass += st.mass[o];
                    if (st.mass[o] == 0) REQUIRE(st.outcome_visits[o] == 0);  // impossible
                }
                REQUIRE(sum == st.visits);
                REQUIRE(fabs(mass - st.visits) < 1e-6 * (1 + st.visits));
                if (st.visits < 30) continue;
                for (int o = 0; o < 11; ++o) {
                    const double d = fabs(st.outcome_visits[o] - st.mass[o]);
                    // Stratified: within a couple of visits of the expectation (D'Hondt-style
                    // apportionment, the probabilities varying a little between deals).
                    if (mode) REQUIRE(d <= 2.0 + 0.02 * st.visits);
                    dev[mode] += d;
                }
                visits[mode] += st.visits;
                nodes += mode;
            }
        }
    }
    REQUIRE(nodes >= 5);
    REQUIRE(visits[0] > 0);
    // Sampling's deviations are of order sqrt(N p); stratification's of order 1.
    REQUIRE(dev[1] / visits[1] < 0.5 * dev[0] / visits[0]);
}

TEST_CASE("visit_target_in_layout: visit_target's entries in the 1v1 layout", "[az]") {
    const GraphNet net = graph_net(3);
    const GraphEvaluator ev(net);
    const MaskLayout& layout = ev.mask_layout();
    const vector<Point> pts = dcog_points(14, 5);
    SearchConfig c;
    c.simulations = 20;
    Search s(ev, c);
    for (size_t i = 0; i < 12 && i < pts.size(); ++i) {
        const Point& p = pts[i];
        const SearchResult r = s.run(p.board, p.state, p.belief, p.decision, i);
        const Phase phase = p.state.pub.phase;
        float engine[MASK_SIZE];
        visit_target(r, phase, engine);
        vector<float> mine(layout.size());
        visit_target_in_layout(r, phase, layout, mine.data());
        for (int k = 0; k < layout.size(); ++k) REQUIRE(mine[k] == engine[layout.engine_index(k)]);
        // Mass only on legal entries; the type entries sum to 1.
        MaskBuffer m;
        encode_mask(p.decision, m);
        vector<uint8_t> lm(layout.size());
        layout.from_engine(m.data(), lm.data());
        double types = 0;
        for (int k = 0; k < layout.size(); ++k) {
            if (mine[k] > 0) REQUIRE(lm[k]);
            if (k < NUM_ACTION_TYPES) types += mine[k];
        }
        REQUIRE(fabs(types - 1.0) < 1e-5);
    }
}

TEST_CASE("az self-play: what is recorded, per row and per game", "[az]") {
    GraphNet net = graph_net(21);
    const GraphEvaluator ev(net);
    const int m = ev.mask_layout().size();
    AzOptions o = small_options();
    o.threads = 2;
    o.batch = 3;
    const int games = 6;
    AzStats stats;
    const vector<AzGame> out = run_az_selfplay(ev, games, o, &stats);
    REQUIRE(out.size() == games);
    REQUIRE(stats.positions > 0);
    REQUIRE(stats.forwards > 0);
    REQUIRE(stats.positions > stats.forwards);  // batched: more than one position per pass
    int64_t full = 0, rows_all = 0, evals = 0;
    for (const AzGame& g : out) {
        const size_t rows = g.type.size();
        rows_all += static_cast<int64_t>(rows);
        REQUIRE(static_cast<int64_t>(rows) == g.searches);  // record_fast: every search a row
        REQUIRE(g.input.size() == rows * ev.input_bytes());
        REQUIRE(g.mask.size() == rows * m);
        REQUIRE(g.target.size() == rows * m);
        REQUIRE(g.full.size() == rows);
        REQUIRE(g.root_value.size() == rows);
        REQUIRE(g.turns > 0);
        REQUIRE(g.forced > 0);
        evals += g.evaluations;
        int64_t f = 0;
        array<int, NUM_PLAYERS> steps{};
        for (size_t r = 0; r < rows; ++r) {
            const uint8_t* mask = g.mask.data() + r * m;
            const float* t = g.target.data() + r * m;
            double types = 0;
            for (int k = 0; k < m; ++k) {
                REQUIRE(t[k] >= 0);
                if (t[k] > 0) REQUIRE(mask[k]);
                if (k < NUM_ACTION_TYPES) types += t[k];
            }
            REQUIRE(fabs(types - 1.0) < 1e-5);
            REQUIRE(mask[g.type[r]]);  // the move played is a legal type
            REQUIRE(g.root_value[r] >= 0);
            REQUIRE(g.root_value[r] <= 1);
            REQUIRE(g.step[r] == steps[g.seat[r]]++);
            f += g.full[r];
        }
        REQUIRE(f == g.full_searches);
        full += f;
        if (g.winner >= 0) {
            REQUIRE_FALSE(g.capped);
            REQUIRE(g.vp[g.winner] >= rules_of(Variant::DCOG_1V1).vp_to_win);
        }
    }
    REQUIRE(evals == stats.positions);
    // Playout cap randomization: about full_fraction of the searches are full.
    const double share = static_cast<double>(full) / rows_all;
    REQUIRE(share > 0.15);
    REQUIRE(share < 0.45);

    // Without record_fast only the full searches are rows.
    AzOptions only_full = o;
    only_full.record_fast = false;
    const vector<AzGame> out2 = run_az_selfplay(ev, games, only_full);
    for (int g = 0; g < games; ++g) {
        REQUIRE(static_cast<int64_t>(out2[g].type.size()) == out2[g].full_searches);
        REQUIRE(out2[g].full_searches == out[g].full_searches);  // the same games
        for (const uint8_t f : out2[g].full) REQUIRE(f == 1);
    }
}

TEST_CASE("az self-play does not depend on threads or batch (portable backend)", "[az]") {
    GraphNet net = graph_net(22);
    const GraphEvaluator ev(net);
    AzOptions a = small_options();
    a.half_inputs = true;
    const int games = 3;
    a.threads = 1;
    a.batch = 1;
    const vector<AzGame> one = run_az_selfplay(ev, games, a);
    AzOptions b = a;
    b.threads = 3;
    b.batch = 4;
    const vector<AzGame> many = run_az_selfplay(ev, games, b);
    for (int g = 0; g < games; ++g) {
        REQUIRE(one[g].input == many[g].input);
        REQUIRE(one[g].input.size() == one[g].type.size() * ev.input_bytes() / 2);
        REQUIRE(one[g].mask == many[g].mask);
        REQUIRE(one[g].target == many[g].target);
        REQUIRE(one[g].type == many[g].type);
        REQUIRE(one[g].arg == many[g].arg);
        REQUIRE(one[g].full == many[g].full);
        REQUIRE(one[g].winner == many[g].winner);
        REQUIRE(one[g].turns == many[g].turns);
    }
    // Another seed, other games.
    AzOptions c = a;
    c.seed = 8;
    const vector<AzGame> other = run_az_selfplay(ev, games, c);
    bool differ = false;
    for (int g = 0; g < games; ++g) differ |= other[g].type != one[g].type;
    REQUIRE(differ);
}

TEST_CASE("az self-play: the early moves follow the visits, later the search's choice", "[az]") {
    GraphNet net = graph_net(23);
    const GraphEvaluator ev(net);
    AzOptions o;
    o.first_seed = 77;
    o.search.simulations = 6;
    o.temperature_turns = 0;  // always the search's choice
    const vector<AzGame> greedy = run_az_selfplay(ev, 2, o);
    // With no temperature the played move is the target's most likely move's type.
    for (const AzGame& g : greedy) {
        const int m = ev.mask_layout().size();
        for (size_t r = 0; r < g.type.size(); ++r) {
            const float* t = g.target.data() + r * m;
            REQUIRE(t[g.type[r]] > 0);
        }
    }
    // Temperature in the first turns changes the games.
    o.temperature_turns = 1000;
    o.temperature = 1.0;
    const vector<AzGame> warm = run_az_selfplay(ev, 2, o);
    REQUIRE((warm[0].type != greedy[0].type || warm[1].type != greedy[1].type));
}

TEST_CASE("az self-play refuses bad options", "[az]") {
    GraphNet net = graph_net(24);
    const GraphEvaluator ev(net);
    const AzOptions ok = small_options();
    REQUIRE_THROWS_AS(run_az_selfplay(ev, 0, ok), invalid_argument);
    AzOptions o = ok;
    o.search.simulations = 1;
    REQUIRE_THROWS_AS(run_az_selfplay(ev, 1, o), invalid_argument);
    o = ok;
    o.fast_simulations = 1;
    REQUIRE_THROWS_AS(run_az_selfplay(ev, 1, o), invalid_argument);
    o = ok;
    o.full_fraction = 1.5;
    REQUIRE_THROWS_AS(run_az_selfplay(ev, 1, o), invalid_argument);
    o = ok;
    o.temperature = 0;
    REQUIRE_THROWS_AS(run_az_selfplay(ev, 1, o), invalid_argument);
    o = ok;
    o.batch = 0;
    REQUIRE_THROWS_AS(run_az_selfplay(ev, 1, o), invalid_argument);
    o = ok;
    o.search.root_noise = -1;
    REQUIRE_THROWS_AS(run_az_selfplay(ev, 1, o), invalid_argument);
}

// ---- the Gumbel root (search.h RootMode) ------------------------------------------------------

namespace {

SearchConfig gumbel_config(int sims, double scale = 0) {
    SearchConfig c;
    c.simulations = sims;
    c.determinizations = 4;
    c.root = RootMode::GUMBEL;
    c.gumbel_scale = scale;
    return c;
}

// The visit counts a schedule leaves, largest first: at every step the moves that need `v`
// visits exist.
vector<int> schedule_visits(int m, int sims) {
    vector<int> n(m, 0);
    for (const int need : halving_schedule(m, sims)) {
        const auto it = find(n.begin(), n.end(), need);
        REQUIRE(it != n.end());
        ++*it;
    }
    sort(n.rbegin(), n.rend());
    return n;
}

// Values a fixed function of who asks: P(seat 0 wins) = 0.8 in every position, uniform logits.
class SeatValue final : public PositionEvaluator {
public:
    explicit SeatValue(const PositionEvaluator& base) : base_(base) {}
    bool has_value() const override { return true; }
    InputKind input_kind() const override { return base_.input_kind(); }
    size_t input_bytes() const override { return sizeof(float); }
    const MaskLayout& mask_layout() const override { return base_.mask_layout(); }
    void encode_input(const EvalPosition& p, void* input) const override {
        const float v = p.seat == 0 ? 0.8f : 0.2f;
        memcpy(input, &v, sizeof v);
    }
    void forward(const void* inputs, int n, const uint8_t*, float* logits, float* win_prob,
                 EvalScratch&) const override {
        fill(logits, logits + static_cast<size_t>(n) * MASK_SIZE, 0.0f);
        if (win_prob) memcpy(win_prob, inputs, sizeof(float) * n);
    }

private:
    const PositionEvaluator& base_;
};

// A GraphNet that is not told which seat it plays (the encoder's one absolute feature).
class SeatBlind final : public PositionEvaluator {
public:
    explicit SeatBlind(const GraphEvaluator& base) : base_(base) {}
    bool has_value() const override { return true; }
    InputKind input_kind() const override { return base_.input_kind(); }
    size_t input_bytes() const override { return base_.input_bytes(); }
    const MaskLayout& mask_layout() const override { return base_.mask_layout(); }
    void encode_input(const EvalPosition& p, void* input) const override {
        base_.encode_input(p, input);
        const float zero = 0;
        memcpy(static_cast<uint8_t*>(input) + sizeof(float) * (GRAPH_GLOBAL_AT + GG_FIRST), &zero,
               sizeof zero);
    }
    void forward(const void* inputs, int n, const uint8_t* masks, float* logits, float* win_prob,
                 EvalScratch& scratch) const override {
        base_.forward(inputs, n, masks, logits, win_prob, scratch);
    }

private:
    const GraphEvaluator& base_;
};

float half_to_float(uint16_t h) {
    const int e = h >> 10 & 31, m = h & 1023;  // no infinities or NaNs here
    const float a = e ? ldexp(1024.0f + m, e - 25) : ldexp(static_cast<float>(m), -24);
    return h & 0x8000 ? -a : a;
}

// A GraphNet that reads its inputs as half floats, as a served forward pass does.
class HalfInputs final : public PositionEvaluator {
public:
    explicit HalfInputs(const GraphEvaluator& base) : base_(base) {}
    bool has_value() const override { return true; }
    InputKind input_kind() const override { return base_.input_kind(); }
    size_t input_bytes() const override { return base_.input_bytes(); }
    const MaskLayout& mask_layout() const override { return base_.mask_layout(); }
    void encode_input(const EvalPosition& p, void* input) const override {
        base_.encode_input(p, input);
        auto* bytes = static_cast<uint8_t*>(input);
        for (size_t i = 0; i < input_bytes(); i += sizeof(float)) {
            float x;
            memcpy(&x, bytes + i, sizeof x);
            x = half_to_float(float_to_half(x));
            memcpy(bytes + i, &x, sizeof x);
        }
    }
    void forward(const void* inputs, int n, const uint8_t* masks, float* logits, float* win_prob,
                 EvalScratch& scratch) const override {
        base_.forward(inputs, n, masks, logits, win_prob, scratch);
    }

private:
    const GraphEvaluator& base_;
};

// The same position with seats 0 and 1 exchanged.
Point swap_seats(const Point& p) {
    Point q = p;
    const auto other = [](uint8_t s) { return s < 2 ? static_cast<uint8_t>(1 - s) : s; };
    PublicState& u = q.state.pub;
    swap(u.roads[0], u.roads[1]);
    for (uint8_t& v : u.vertex) {
        if (vertex_occupied(v)) v ^= 1 << 2;
    }
    for (auto* a : {&u.hand_size, &u.dev_count, &u.knights_played, &u.public_vp, &u.road_len,
                    &u.pending_discard, &u.balanced.sevens}) {
        swap((*a)[0], (*a)[1]);
    }
    swap(u.pieces_left[0], u.pieces_left[1]);
    u.current_player = other(u.current_player);
    u.longest_road_holder = other(u.longest_road_holder);
    u.largest_army_holder = other(u.largest_army_holder);
    u.steal_victim = other(u.steal_victim);
    if (u.balanced.streak) u.balanced.streak_seat = other(u.balanced.streak_seat);
    u.balanced.rolled = static_cast<uint8_t>((u.balanced.rolled & 1) << 1 |
                                             (u.balanced.rolled >> 1 & 1));
    swap(q.state.hid.hands[0], q.state.hid.hands[1]);
    swap(q.state.hid.dev_held[0], q.state.hid.dev_held[1]);
    swap(q.belief.hand[0], q.belief.hand[1]);
    for (auto& row : q.belief.hand) swap(row[0], row[1]);
    swap(q.belief.vp_at_turn_end[0], q.belief.vp_at_turn_end[1]);
    swap(q.belief.dev_played_by[0], q.belief.dev_played_by[1]);
    q.decision = next_decision(q.board, q.state);
    return q;
}

}  // namespace

TEST_CASE("halving schedule: the whole budget, in rounds over m, m/2, ... 2 moves", "[gumbel]") {
    // 64 simulations over 16 moves: 16 x 1, 8 x 2, 4 x 4, 2 x 8.
    const vector<int> s = halving_schedule(16, 64);
    REQUIRE(s.size() == 64);
    int at = 0;
    for (const auto& [moves, from, to] :
         vector<array<int, 3>>{{16, 0, 1}, {8, 1, 3}, {4, 3, 7}, {2, 7, 15}}) {
        for (int v = from; v < to; ++v) {
            for (int i = 0; i < moves; ++i) REQUIRE(s[at++] == v);
        }
    }
    REQUIRE(at == 64);
    const vector<int> n64 = schedule_visits(16, 64);
    REQUIRE(vector<int>(n64.begin(), n64.begin() + 5) == vector<int>{15, 15, 7, 7, 3});
    REQUIRE(n64.back() == 1);
    REQUIRE(halving_schedule(1, 4) == vector<int>{0, 1, 2, 3});
    REQUIRE(halving_schedule(16, 3) == vector<int>{0, 0, 0});  // a budget below one round
    REQUIRE(halving_schedule(5, 0).empty());
    for (const int m : {2, 3, 5, 7, 13, 16, 40}) {
        for (const int sims : {2, 9, 32, 100, 256, 1000}) {
            const vector<int> n = schedule_visits(m, sims);
            int total = 0;
            for (const int v : n) total += v;
            REQUIRE(total == sims);
            REQUIRE(static_cast<int>(halving_schedule(m, sims).size()) == sims);
            if (sims >= m) REQUIRE(n.back() >= 1);
        }
    }
}

TEST_CASE("completed Q and sigma on fixed numbers", "[gumbel]") {
    const vector<double> prior = {0.5, 0.3, 0.2}, q = {0.6, 0.4, 0.0};
    const vector<uint32_t> visits = {3, 1, 0};
    double out[3], sigma[3];
    complete_q(prior.data(), visits.data(), q.data(), 3, 0.5, out);
    // v_mix = (0.5 + 4 (0.5 0.6 + 0.3 0.4) / 0.8) / 5 = (0.5 + 2.1) / 5 = 0.52
    REQUIRE(out[0] == 0.6);
    REQUIRE(out[1] == 0.4);
    REQUIRE(fabs(out[2] - 0.52) < 1e-12);
    gumbel_sigma(out, visits.data(), 3, 50, 0.1, sigma);  // scale (50 + 3) 0.1
    REQUIRE(fabs(sigma[0] - 5.3) < 1e-12);
    REQUIRE(fabs(sigma[1]) < 1e-12);
    REQUIRE(fabs(sigma[2] - 5.3 * 0.6) < 1e-9);
    // The same on the reference's [-1, 1] scale: q completes to 2 q - 1, sigma is unchanged.
    vector<double> wide(3);
    for (int i = 0; i < 3; ++i) wide[i] = 2 * q[i] - 1;
    double out2[3], sigma2[3];
    complete_q(prior.data(), visits.data(), wide.data(), 3, 0.0, out2);
    gumbel_sigma(out2, visits.data(), 3, 50, 0.1, sigma2);
    for (int i = 0; i < 3; ++i) {
        REQUIRE(fabs(out2[i] - (2 * out[i] - 1)) < 1e-12);
        REQUIRE(fabs(sigma2[i] - sigma[i]) < 1e-9);
    }
    const vector<uint32_t> none = {0, 0, 0};
    complete_q(prior.data(), none.data(), q.data(), 3, 0.7, out);
    for (const double v : out) REQUIRE(v == 0.7);
}

TEST_CASE("Gumbel root: budget, visits, the choice and the improved policy", "[gumbel][search]") {
    const GraphNet net = graph_net(31);
    const GraphEvaluator ev(net);
    const vector<Point> pts = dcog_points(31, 6);
    REQUIRE(pts.size() >= 12);
    int several = 0;
    for (const double scale : {0.0, 1.0}) {
        for (const int sims : {5, 33, 64}) {
            for (size_t i = 0; i < 12; ++i) {
                const Point& p = pts[i];
                Search s(ev, gumbel_config(sims, scale));
                const SearchResult r = s.run(p.board, p.state, p.belief, p.decision, i);
                REQUIRE(r.simulations == sims);
                REQUIRE(r.evaluations <= sims + 1);
                REQUIRE(static_cast<int>(r.root.size()) == p.decision.n_legal);
                vector<int> visits;
                double prior = 0, policy = 0;
                uint32_t most = 0;
                for (const RootMove& m : r.root) {
                    visits.push_back(static_cast<int>(m.visits));
                    most = max(most, m.visits);
                    prior += exp(m.log_prior);
                    policy += m.policy;
                    REQUIRE(fabs(exp(m.log_prior) - m.prior) < 1e-6);
                    REQUIRE((m.q >= 0 && m.q <= 1));
                    if (m.visits) REQUIRE(m.q == m.value[p.decision.player]);
                }
                REQUIRE(fabs(prior - 1) < 1e-6);
                REQUIRE(fabs(policy - 1) < 1e-9);
                sort(visits.rbegin(), visits.rend());
                vector<int> want = schedule_visits(min(16, int{p.decision.n_legal}), sims);
                want.resize(visits.size());
                REQUIRE(visits == want);
                several += p.decision.n_legal > 16;
                // sigma and the policy recomputed from the reported moves; with no noise the
                // choice is the most probable move of the improved policy among the most visited.
                const int n = static_cast<int>(r.root.size());
                vector<double> pr(n), q(n), done(n), sigma(n);
                vector<uint32_t> v(n);
                for (int k = 0; k < n; ++k) {
                    pr[k] = exp(r.root[k].log_prior);
                    v[k] = r.root[k].visits;
                    q[k] = v[k] ? r.root[k].value[p.decision.player] : 0;
                }
                complete_q(pr.data(), v.data(), q.data(), n, r.root_value, done.data());
                gumbel_sigma(done.data(), v.data(), n, 50, 0.1, sigma.data());
                double z = 0;
                for (int k = 0; k < n; ++k) z += pr[k] * exp(sigma[k]);
                int best = -1;
                for (int k = 0; k < n; ++k) {
                    REQUIRE(fabs(done[k] - r.root[k].q) < 1e-9);
                    REQUIRE(fabs(pr[k] * exp(sigma[k]) / z - r.root[k].policy) < 1e-7);
                    if (v[k] == most && (best < 0 || r.root[k].policy > r.root[best].policy)) best = k;
                    if (same_action(r.root[k].action, r.action)) REQUIRE(v[k] == most);
                }
                if (scale == 0) REQUIRE(same_action(r.root[best].action, r.action));
            }
        }
    }
    REQUIRE(several > 0);  // some roots had more moves than gumbel_m
}

TEST_CASE("Gumbel root: batched searches equal run(); noise by seed", "[gumbel][search]") {
    const GraphNet net = graph_net(32);
    const GraphEvaluator ev(net);
    vector<Point> pts = dcog_points(32);
    pts.resize(min<size_t>(pts.size(), 10));
    for (const OpponentModel opp : {OpponentModel::NETWORK, OpponentModel::POLICY}) {
        for (const double scale : {0.0, 1.0}) {
            SearchConfig c = gumbel_config(40, scale);
            c.opponents = opp;
            const vector<SearchResult> batched = run_batched(ev, c, pts, 60);
            for (size_t i = 0; i < pts.size(); ++i) {
                const Point& p = pts[i];
                Search s(ev, c);
                const SearchResult r = s.run(p.board, p.state, p.belief, p.decision, 60 + i);
                require_same(r, batched[i]);
                for (size_t k = 0; k < r.root.size(); ++k) {
                    REQUIRE(r.root[k].q == batched[i].root[k].q);
                    REQUIRE(r.root[k].policy == batched[i].root[k].policy);
                }
            }
        }
    }
    // Other seeds draw other noise: with scale 1 the considered moves change.
    int changed = 0;
    for (const Point& p : pts) {
        if (p.decision.n_legal <= 16) continue;
        Search s(ev, gumbel_config(16, 1.0));
        const SearchResult a = s.run(p.board, p.state, p.belief, p.decision, 1);
        const SearchResult b = s.run(p.board, p.state, p.belief, p.decision, 2);
        for (size_t k = 0; k < a.root.size(); ++k) changed += a.root[k].visits != b.root[k].visits;
    }
    REQUIRE(changed > 0);
}

TEST_CASE("Gumbel root: values are the searcher's from either seat", "[gumbel][search]") {
    const GraphNet net = graph_net(33);
    const GraphEvaluator base(net);
    const SeatValue ev(base);
    int seats[2] = {0, 0};
    for (const RootMode root : {RootMode::PUCT, RootMode::GUMBEL}) {
        for (const Point& p : dcog_points(33, 7)) {
            if (p.state.pub.public_vp[0] > 10 || p.state.pub.public_vp[1] > 10) continue;
            SearchConfig c = gumbel_config(32);
            c.root = root;
            Search s(ev, c);
            const SearchResult r = s.run(p.board, p.state, p.belief, p.decision, 5);
            const double want = p.decision.player == 0 ? 0.8 : 0.2;
            REQUIRE(fabs(r.root_value - want) < 1e-6);
            for (const RootMove& m : r.root) REQUIRE(fabs(m.q - want) < 1e-6);
            ++seats[p.decision.player];
        }
    }
    REQUIRE(seats[0] > 5);
    REQUIRE(seats[1] > 5);
}

TEST_CASE("Gumbel root: exchanging the seats exchanges nothing else", "[gumbel][search]") {
    const GraphNet net = graph_net(34);
    const GraphEvaluator base(net);
    const SeatBlind ev(base);
    int checked = 0;
    for (const Point& p : dcog_points(34, 7)) {
        if (p.state.pub.phase == Phase::SETUP) continue;  // the snake order is not symmetric
        const Point q = swap_seats(p);
        REQUIRE(q.decision.player == 1 - p.decision.player);
        REQUIRE(q.decision.n_legal == p.decision.n_legal);
        for (const double scale : {0.0, 1.0}) {
            Search s(ev, gumbel_config(48, scale));
            const SearchResult a = s.run(p.board, p.state, p.belief, p.decision, 5);
            const SearchResult b = s.run(q.board, q.state, q.belief, q.decision, 5);
            REQUIRE(same_action(a.action, b.action));
            REQUIRE(a.root.size() == b.root.size());
            for (size_t k = 0; k < a.root.size(); ++k) {
                REQUIRE(a.root[k].visits == b.root[k].visits);
                REQUIRE(a.root[k].q == b.root[k].q);
                REQUIRE(a.root[k].policy == b.root[k].policy);
                REQUIRE(a.root[k].value[0] == b.root[k].value[1]);
            }
        }
        ++checked;
    }
    REQUIRE(checked > 10);
}

TEST_CASE("Gumbel root: refused settings", "[gumbel][search]") {
    const GraphNet net = graph_net(35);
    const GraphEvaluator ev(net);
    const SearchConfig ok = gumbel_config(8);
    const auto refuse = [&](auto change) {
        SearchConfig c = ok;
        change(c);
        REQUIRE_THROWS_AS(Search(ev, c), invalid_argument);
    };
    refuse([](SearchConfig& c) { c.gumbel_m = 0; });
    refuse([](SearchConfig& c) { c.gumbel_scale = -1; });
    refuse([](SearchConfig& c) { c.c_visit = NAN; });
    refuse([](SearchConfig& c) { c.temperature = 1; });
    refuse([](SearchConfig& c) { c.root_noise = 0.25; });
    REQUIRE(SearchConfig{}.root == RootMode::PUCT);
    REQUIRE(root_mode_from("gumbel") == RootMode::GUMBEL);
    REQUIRE_THROWS_AS(root_mode_from("ucb"), invalid_argument);
}

TEST_CASE("az self-play with a Gumbel root: what is recorded", "[gumbel][az]") {
    GraphNet net = graph_net(36);
    const GraphEvaluator ev(net);
    const MaskLayout& layout = ev.mask_layout();
    const size_t m = static_cast<size_t>(layout.size());
    AzOptions o;
    o.first_seed = 900;
    o.seed = 3;
    o.search = gumbel_config(6, 1.0);
    o.fast_simulations = 3;
    o.full_fraction = 0.3;
    o.setup_multiplier = 4;
    o.batch = 2;
    const vector<AzGame> out = run_az_selfplay(ev, 3, o);
    EvalScratch scratch;
    for (const AzGame& g : out) {
        const size_t rows = g.type.size();
        REQUIRE(rows > 0);
        for (const auto* v : {&g.logits, &g.q, &g.improved, &g.target}) REQUIRE(v->size() == rows * m);
        REQUIRE(g.played_q.size() == rows);
        int64_t sims = 0;
        for (size_t r = 0; r < rows; ++r) {
            const bool setup = g.phase[r] == static_cast<uint8_t>(Phase::SETUP);
            if (setup) REQUIRE(g.full[r]);
            sims += setup ? 24 : g.full[r] ? 6 : 3;
            const uint8_t* mask = g.mask.data() + r * m;
            const float *l = g.logits.data() + r * m, *q = g.q.data() + r * m,
                        *im = g.improved.data() + r * m;
            // The net's own forward pass: its masked log-softmax over types, and per section.
            vector<float> raw(MASK_SIZE);
            float w = 0;
            ev.forward(g.input.data() + r * ev.input_bytes(), 1, nullptr, raw.data(), &w, scratch);
            REQUIRE(w == g.net_value[r]);
            double z = 0, types = 0;
            for (int t = 0; t < NUM_ACTION_TYPES; ++t) {
                if (mask[t]) z += exp(static_cast<double>(raw[layout.engine_index(t)]));
            }
            for (int t = 0; t < NUM_ACTION_TYPES; ++t) {
                types += im[t];
                if (!mask[t]) {
                    REQUIRE((l[t] == 0 && q[t] == 0 && im[t] == 0));
                    continue;
                }
                REQUIRE(fabs(l[t] - (raw[layout.engine_index(t)] - log(z))) < 1e-4);
                const ArgSection s = arg_section(static_cast<Phase>(g.phase[r]), t);
                double zs = 0, share = 0;
                for (int a = 0; a < s.size; ++a) {
                    const int k = layout.index_of(s.offset + a);
                    if (k >= 0 && mask[k]) zs += exp(static_cast<double>(raw[s.offset + a]));
                }
                for (int a = 0; a < s.size; ++a) {
                    const int k = layout.index_of(s.offset + a);
                    if (k < 0 || !mask[k]) continue;
                    REQUIRE(fabs(l[k] - (raw[s.offset + a] - log(zs))) < 1e-4);
                    REQUIRE((q[k] > 0 && q[k] <= 1));
                    share += im[k];
                }
                if (s.size && im[t] > 0) REQUIRE(fabs(share - 1) < 1e-5);
                if (t == g.type[r]) {
                    const float want = s.size ? q[layout.index_of(s.offset + g.arg[r])] : q[t];
                    REQUIRE(want == g.played_q[r]);
                }
            }
            REQUIRE(fabs(types - 1) < 1e-5);
        }
        REQUIRE(sims == g.simulations);
    }
    // Independent of threads and batch.
    AzOptions b = o;
    b.threads = 3;
    b.batch = 5;
    const vector<AzGame> again = run_az_selfplay(ev, 3, b);
    for (int g = 0; g < 3; ++g) {
        REQUIRE(again[g].type == out[g].type);
        REQUIRE(again[g].arg == out[g].arg);
        REQUIRE(again[g].q == out[g].q);
        REQUIRE(again[g].logits == out[g].logits);
        REQUIRE(again[g].winner == out[g].winner);
    }
    AzOptions bad = o;
    bad.temperature_turns = 2;
    REQUIRE_THROWS_AS(run_az_selfplay(ev, 1, bad), invalid_argument);
    bad = o;
    bad.setup_multiplier = 0;
    REQUIRE_THROWS_AS(run_az_selfplay(ev, 1, bad), invalid_argument);
}

TEST_CASE("az self-play with a served forward pass", "[gumbel][az]") {
    GraphNet net = graph_net(37);
    const GraphEvaluator ev(net);
    const size_t width = ev.input_bytes() / sizeof(float), m = ev.mask_layout().size();
    AzOptions o;
    o.first_seed = 40;
    o.search = gumbel_config(5, 1.0);
    o.half_inputs = true;
    o.served_min = 0;
    // A forward pass that depends on each row alone: the games cannot depend on the batching.
    int largest = 0;
    int64_t rows = 0;
    o.forward = [&](const uint16_t* in, int n, float* logits, float* win) {
        largest = max(largest, n);
        rows += n;
        for (int i = 0; i < n; ++i) {
            uint64_t h = 1;
            for (size_t f = 0; f < width; ++f) h = h * 31 + in[i * width + f];
            for (size_t k = 0; k < m; ++k) {
                logits[i * m + k] = static_cast<float>(unit_interval(random_u64(h, 0, k)));
            }
            win[i] = static_cast<float>(unit_interval(random_u64(h, 1, 0)));
        }
    };
    o.threads = 1;
    o.batch = 1;
    const vector<AzGame> one = run_az_selfplay(ev, 5, o);
    REQUIRE(largest == 1);
    o.threads = 3;
    o.batch = 2;
    o.max_batch = 4;
    rows = 0;
    AzStats st;
    const vector<AzGame> many = run_az_selfplay(ev, 5, o, &st);
    REQUIRE(largest > 1);
    REQUIRE(largest <= 4);
    REQUIRE(st.positions == rows);
    for (int g = 0; g < 5; ++g) {
        REQUIRE(one[g].type == many[g].type);
        REQUIRE(one[g].input == many[g].input);
        REQUIRE(one[g].q == many[g].q);
        REQUIRE(one[g].winner == many[g].winner);
    }
    REQUIRE(st.served_positions == rows);
    REQUIRE(st.served_forwards > 0);
    // Hybrid: local threads run the net themselves beside the served ones.
    AzOptions h = o;
    h.half_inputs = false;
    h.forward = nullptr;
    h.local_threads = 2;
    h.local_batch = 2;
    h.threads = 1;
    h.batch = 1;
    h.forward = o.forward;
    AzStats hs;
    const vector<AzGame> hybrid = run_az_selfplay(ev, 5, h, &hs);
    REQUIRE(hs.positions > hs.served_positions);  // both kinds of worker took games
    REQUIRE(hs.served_positions > 0);
    for (const AzGame& g : hybrid) REQUIRE(g.turns > 0);
    // With a served pass that is the net's own (portable: the same bits in any batch), the games
    // do not depend on which thread runs them or on their moves between threads.
    const HalfInputs half(ev);
    AzOptions same = h;
    same.search.simulations = 12;
    same.forward = nullptr;
    same.max_batch = 64;
    const vector<AzGame> plain = run_az_selfplay(half, 12, same);
    EvalScratch scratch;
    vector<float> wide, engine;
    same.forward = [&](const uint16_t* x, int n, float* logits, float* win) {
        wide.resize(static_cast<size_t>(n) * width);
        for (size_t i = 0; i < wide.size(); ++i) wide[i] = half_to_float(x[i]);
        engine.resize(static_cast<size_t>(n) * MASK_SIZE);
        half.forward(wide.data(), n, nullptr, engine.data(), win, scratch);
        const MaskLayout& l = ev.mask_layout();
        for (int r = 0; r < n; ++r) {
            for (int k = 0; k < l.size(); ++k) {
                logits[r * l.size() + k] = engine[static_cast<size_t>(r) * MASK_SIZE + l.engine_index(k)];
            }
        }
    };
    for (const int served_min : {0, 3, 100}) {
        for (const int local : {0, 1, 3}) {
            same.served_min = served_min;
            same.threads = 2;
            same.batch = 5;
            same.local_threads = local;
            const vector<AzGame> moved = run_az_selfplay(half, 12, same);
            for (size_t i = 0; i < plain.size(); ++i) {
                REQUIRE(moved[i].winner == plain[i].winner);
                REQUIRE(moved[i].evaluations == plain[i].evaluations);
            }
        }
    }
    // stop_after: returns soon, with unfinished games.
    AzOptions brief = o;
    brief.search.simulations = 400;
    brief.stop_after = 0.05;
    int finished = 0;
    for (const AzGame& g : run_az_selfplay(ev, 200, brief)) finished += g.turns > 0;
    REQUIRE(finished < 200);
    // A failing forward pass ends the run with its own error.
    int calls = 0;
    o.forward = [&](const uint16_t*, int, float*, float*) {
        if (++calls > 3) throw domain_error("gpu lost");
    };
    REQUIRE_THROWS_AS(run_az_selfplay(ev, 5, o), domain_error);
}

TEST_CASE("az self-play throughput", "[.bench]") {
    GraphNet net = graph_net(25);
    vector<char> bytes;
    if (const char* path = getenv("CATAN_AZ_BENCH_NET")) {
        ifstream f(path, ios::binary);
        bytes.assign(istreambuf_iterator<char>(f), {});
        net = GraphNet::parse(bytes.data(), bytes.size());
    }
    if (GraphNet::blas_available()) net.set_backend(GraphNet::Backend::blas);
    const GraphEvaluator ev(net);
    const char* g = getenv("CATAN_AZ_BENCH_GAMES");
    const int games = g ? atoi(g) : 24;
    for (const int sims : {64, 200}) {
        AzOptions o;
        o.search.simulations = sims;
        o.threads = static_cast<int>(thread::hardware_concurrency());
        o.batch = 8;
        const auto t0 = chrono::steady_clock::now();
        AzStats st;
        const vector<AzGame> out = run_az_selfplay(ev, games, o, &st);
        const double s = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        int64_t rows = 0;
        for (const AzGame& x : out) rows += static_cast<int64_t>(x.type.size());
        printf("sims %d: %lld searched decisions in %.1fs = %.1f/s, %.0f evals/s, %.1f per pass\n",
               sims, static_cast<long long>(rows), s, rows / s, st.positions / s,
               static_cast<double>(st.positions) / st.forwards);
    }
}
