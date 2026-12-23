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
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "catan/az.h"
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
