// Tests for evaluator.h (PositionEvaluator over the GraphNet and the MLP), batch_rollout.h (the
// lockstep self-play of the 1v1 GraphNet) and search with a GraphEvaluator in dcog1v1 games.
//
//   CATAN_BATCH_BENCH_GAMES=n   games for the "[.bench]" throughput case (default 96)
//   CATAN_BATCH_BENCH_GROUP=k   its BatchOptions::group (default 0)

#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "catan/batch_rollout.h"
#include "catan/belief.h"
#include "catan/board.h"
#include "catan/chance.h"
#include "catan/encode.h"
#include "catan/evaluator.h"
#include "catan/graph_encode.h"
#include "catan/graphnet.h"
#include "catan/mask_layout.h"
#include "catan/players.h"
#include "catan/policy.h"
#include "catan/rng.h"
#include "catan/rollout.h"
#include "catan/rules.h"
#include "catan/sample.h"
#include "catan/search.h"
#include "graph_testing.h"
#include "mlp_testing.h"

using namespace std;
using namespace catan;

namespace {

namespace gt = catan::graph_testing;

// A random GraphNet of the encoder's sizes, with the 1v1 mask layout (or encode.h's).
gt::Spec graph_spec(bool two_player_mask = true, bool small = true) {
    gt::Spec s = small ? gt::Spec{} : gt::Spec::proposed();
    s.fc = GRAPH_CORNER_FEATURES;
    s.fe = GRAPH_EDGE_FEATURES;
    s.ft = GRAPH_TILE_FEATURES;
    s.fg = GRAPH_GLOBAL_FEATURES;
    s.feature_version = GRAPH_FEATURE_VERSION;
    if (two_player_mask) {
        s.sections.clear();
        for (const MaskSection& m : GRAPH_MASK_SECTIONS) s.sections.emplace_back(string(m.name), m.size);
    }
    return s;
}

GraphNet graph_net(uint64_t seed, bool two_player_mask = true, bool small = true) {
    const gt::File f = gt::random_file(graph_spec(two_player_mask, small), seed);
    return GraphNet::parse(f.bytes.data(), f.bytes.size());
}

// A mid-game dcog position (greedy play), with its belief and decision.
struct Point {
    Board board;
    GameState state;
    BeliefState belief;
    Decision decision;
};

vector<Point> dcog_points(uint64_t seed, int every = 7) {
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

vector<int8_t> lineup_of(int games, const vector<array<int8_t, 2>>& kinds) {
    vector<int8_t> out;
    for (int g = 0; g < games; ++g) {
        const auto& k = kinds[g % kinds.size()];
        out.push_back(k[0]);
        out.push_back(k[1]);
    }
    return out;
}

}  // namespace

TEST_CASE("evaluator: GraphEvaluator is encode_graph + GraphNet in encode.h's layout", "[evaluator]") {
    const GraphNet net = graph_net(1);
    const GraphEvaluator ev(net);
    REQUIRE(ev.input_bytes() == sizeof(float) * GRAPH_INPUT_SIZE);
    REQUIRE(ev.mask_layout().size() == GRAPH_MASK_SIZE);
    const vector<Point> pts = dcog_points(3);
    REQUIRE(pts.size() > 20);
    const int n = 9;
    vector<EvalPosition> pos;
    vector<uint8_t> masks(static_cast<size_t>(n) * MASK_SIZE);
    for (int i = 0; i < n; ++i) {
        const Point& p = pts[i * 2];
        pos.push_back({&p.board, &p.state, &p.belief, p.decision.player});
        MaskBuffer m;
        encode_mask(p.decision, m);
        memcpy(masks.data() + i * MASK_SIZE, m.data(), MASK_SIZE);
    }
    EvalScratch scratch;
    vector<float> logits(static_cast<size_t>(n) * MASK_SIZE), win(n);
    ev.evaluate(pos.data(), n, nullptr, logits.data(), win.data(), scratch);
    vector<float> masked(static_cast<size_t>(n) * MASK_SIZE), win2(n);
    ev.evaluate(pos.data(), n, masks.data(), masked.data(), win2.data(), scratch);

    Network::Scratch ns;
    for (int i = 0; i < n; ++i) {
        vector<float> x(GRAPH_INPUT_SIZE);
        encode_graph(*pos[i].board, *pos[i].state, *pos[i].belief, pos[i].seat, x.data());
        vector<float> l(GRAPH_MASK_SIZE);
        float v = 0;
        net.forward(x.data(), 1, l.data(), &v, ns);
        CHECK(fabs(win[i] - GraphNet::win_probability(v)) < 1e-6);
        CHECK(fabs(win2[i] - win[i]) < 1e-6);
        for (int k = 0; k < MASK_SIZE; ++k) {
            const int j = ev.mask_layout().index_of(k);
            const float got = logits[i * MASK_SIZE + k];
            if (j < 0) {
                CHECK(isinf(got));
                continue;
            }
            CHECK(fabs(got - l[j]) <= 1e-5f * (1 + fabs(l[j])));
            if (masks[i * MASK_SIZE + k]) CHECK(fabs(masked[i * MASK_SIZE + k] - got) <= 1e-5f * (1 + fabs(got)));
        }
    }
    // The networks' sizes and version are checked.
    gt::Spec bad = graph_spec();
    bad.fg = GRAPH_GLOBAL_FEATURES + 1;
    const gt::File fb = gt::random_file(bad, 2);
    const GraphNet wrong = GraphNet::parse(fb.bytes.data(), fb.bytes.size());
    CHECK_THROWS_AS(GraphEvaluator(wrong), invalid_argument);
    gt::Spec old = graph_spec();
    old.feature_version = GRAPH_FEATURE_VERSION + 1;
    const gt::File fo = gt::random_file(old, 2);
    const GraphNet stale = GraphNet::parse(fo.bytes.data(), fo.bytes.size());
    CHECK_THROWS_AS(GraphEvaluator(stale), invalid_argument);
    // A version 1 net is refused by name of its version, or on request fed version 1 features.
    gt::Spec v1 = graph_spec();
    v1.feature_version = 1;
    v1.fg = GRAPH_V1_GLOBAL_FEATURES;
    const gt::File f1 = gt::random_file(v1, 2);
    const GraphNet first = GraphNet::parse(f1.bytes.data(), f1.bytes.size());
    try {
        const GraphEvaluator refused(first);
        FAIL("a version 1 net was accepted");
    } catch (const invalid_argument& e) {
        CHECK(string(e.what()).find("features version 1") != string::npos);
    }
    const GraphEvaluator legacy(first, true);
    REQUIRE(legacy.input_bytes() == sizeof(float) * GRAPH_V1_INPUT_SIZE);
    for (int i = 0; i < n; ++i) {
        vector<float> x2(GRAPH_INPUT_SIZE), want(GRAPH_V1_INPUT_SIZE), got(GRAPH_V1_INPUT_SIZE);
        ev.encode_input(pos[i], x2.data());
        graph_features_v1(x2.data(), want.data());
        legacy.encode_input(pos[i], got.data());
        REQUIRE(got == want);
    }
    CHECK_THROWS_AS(GraphEvaluator(stale, true), invalid_argument);
    CHECK(GraphEvaluator(net, true).input_bytes() == ev.input_bytes());
    // A net with encode.h's 225-entry layout works too.
    const GraphNet wide = graph_net(4, false);
    CHECK(GraphEvaluator(wide).mask_layout().identity());
}

TEST_CASE("evaluator: ObsEvaluator is encode + Network, value clamped", "[evaluator]") {
    const catan::test::MlpTensors t = catan::test::random_tensors(5, 32, 2, true);
    const Mlp net = catan::test::parse_tensors(t);
    const ObsEvaluator ev(net);
    const vector<Point> pts = dcog_points(4, 11);
    EvalScratch scratch;
    Network::Scratch ns;
    for (size_t i = 0; i < pts.size() && i < 10; ++i) {
        const Point& p = pts[i];
        const EvalPosition pos{&p.board, &p.state, &p.belief, p.decision.player};
        float logits[MASK_SIZE], win = 0;
        ev.evaluate(&pos, 1, nullptr, logits, &win, scratch);
        Observation obs;
        encode(p.board, p.state, p.belief, p.decision.player, obs);
        float want[MASK_SIZE], v = 0;
        net.forward(obs.data(), want, &v, ns);
        CHECK(memcmp(logits, want, sizeof want) == 0);
        CHECK(win == std::clamp(v, 0.0f, 1.0f));
    }
}

TEST_CASE("batch rollout: dcog1v1 GraphNet self-play records what PPO needs", "[batch]") {
    const GraphNet learner = graph_net(7);
    const GraphNet snapshot = graph_net(8);
    const GraphEvaluator e0(learner), e1(snapshot);
    const vector<const PositionEvaluator*> evals = {&e0, &e1};
    // Mirror, learner vs snapshot both ways, vs greedy and random.
    const vector<int8_t> lineup =
        lineup_of(12, {{0, 0}, {0, 1}, {1, 0}, {0, GREEDY_CONTROLLER}, {RANDOM_CONTROLLER, 0}});
    BatchOptions o;
    o.seed = 99;
    o.first_seed = 500;
    o.threads = 3;
    o.batch = 4;
    BatchStats stats;
    const vector<BatchGame> games = run_batch_rollout(evals, lineup, o, &stats);
    REQUIRE(games.size() == 12);
    CHECK(stats.positions > 0);
    CHECK(stats.forward_seconds > 0);

    EvalScratch scratch;
    int64_t rows = 0;
    for (size_t g = 0; g < games.size(); ++g) {
        const BatchGame& r = games[g];
        INFO("game " << g);
        const size_t n = r.type.size();
        rows += static_cast<int64_t>(n);
        CHECK(static_cast<int64_t>(n) == r.decisions);
        REQUIRE(r.input.size() == n * e0.input_bytes());
        REQUIRE(r.mask.size() == n * GRAPH_MASK_SIZE);
        CHECK(r.forced > 0);
        if (r.winner >= 0) {
            CHECK(!r.capped);
            CHECK(r.vp[r.winner] >= 15);
        } else {
            CHECK(r.capped);
        }
        array<int, 2> steps{};
        for (size_t k = 0; k < n; ++k) {
            const uint8_t seat = r.seat[k];
            REQUIRE(seat < 2);
            CHECK(lineup[2 * g + seat] == 0);  // only the learner's seats
            CHECK(r.step[k] == steps[seat]++);
            CHECK(r.value[k] >= 0);
            CHECK(r.value[k] <= 1);
            // Re-evaluating the recorded input gives the recorded log-probability and value.
            const uint8_t* m = r.mask.data() + k * GRAPH_MASK_SIZE;
            int legal = 0;
            for (int j = 0; j < GRAPH_MASK_SIZE; ++j) legal += m[j];
            CHECK(legal >= 2);
            MaskBuffer engine{};
            for (int j = 0; j < GRAPH_MASK_SIZE; ++j) engine[e0.mask_layout().engine_index(j)] = m[j];
            float logits[MASK_SIZE], win = 0;
            e0.forward(r.input.data() + k * e0.input_bytes(), 1, engine.data(), logits, &win, scratch);
            const double lp = move_log_prob(logits, engine.data(), static_cast<Phase>(r.phase[k]),
                                            r.type[k], r.arg[k]);
            CHECK(fabs(lp - r.log_prob[k]) < 1e-4);
            CHECK(fabs(win - r.value[k]) < 1e-5);
        }
        // Final board: corners and edges agree with the VP (buildings) of each seat.
        int buildings[2] = {0, 0};
        for (uint8_t c : r.final_corner) {
            if (c) buildings[(c - 1) / 2] += 1 + (c - 1) % 2;
        }
        CHECK(buildings[0] <= r.vp[0]);
        CHECK(buildings[1] <= r.vp[1]);
    }
    CHECK(rows > 500);
}

TEST_CASE("batch rollout: the same games for any thread count and batch size", "[batch]") {
    const GraphNet learner = graph_net(9);
    const GraphEvaluator e0(learner);  // portable backend: bit-exact in any batch
    const vector<const PositionEvaluator*> evals = {&e0};
    const vector<int8_t> lineup = lineup_of(10, {{0, 0}, {0, GREEDY_CONTROLLER}});
    BatchOptions a;
    a.seed = 5;
    a.threads = 1;
    a.batch = 1;
    BatchOptions b = a;
    b.threads = 4;
    b.batch = 3;
    const auto ra = run_batch_rollout(evals, lineup, a);
    const auto rb = run_batch_rollout(evals, lineup, b);
    for (size_t g = 0; g < ra.size(); ++g) {
        INFO("game " << g);
        CHECK(ra[g].type == rb[g].type);
        CHECK(ra[g].arg == rb[g].arg);
        CHECK(ra[g].input == rb[g].input);
        CHECK(ra[g].log_prob == rb[g].log_prob);
        CHECK(ra[g].winner == rb[g].winner);
        CHECK(ra[g].turns == rb[g].turns);
    }
    BatchOptions c = a;
    c.seed = 6;
    CHECK(run_batch_rollout(evals, lineup, c)[0].type != ra[0].type);
}

TEST_CASE("batch rollout: argument checks and the MLP through ObsEvaluator", "[batch]") {
    const Mlp mlp = catan::test::parse_tensors(catan::test::random_tensors(3, 16, 1, true));
    const ObsEvaluator ev(mlp);
    BatchOptions o;
    CHECK_THROWS_AS(run_batch_rollout({}, {0, 0}, o), invalid_argument);
    CHECK_THROWS_AS(run_batch_rollout({&ev}, {0, 0, 0}, o), invalid_argument);
    CHECK_THROWS_AS(run_batch_rollout({&ev}, {0, 1}, o), invalid_argument);
    o.batch = 0;
    CHECK_THROWS_AS(run_batch_rollout({&ev}, {0, 0}, o), invalid_argument);
    o.batch = 2;
    const auto r = run_batch_rollout({&ev}, {0, GREEDY_CONTROLLER, GREEDY_CONTROLLER, 0}, o);
    REQUIRE(r.size() == 2);
    CHECK(r[0].input.size() == r[0].type.size() * OBS_SIZE);
    CHECK(r[0].mask.size() == r[0].type.size() * MASK_SIZE);
    // The standard 4-player game runs too.
    o.variant = Variant::STANDARD;
    const auto s = run_batch_rollout({&ev}, {0, GREEDY_CONTROLLER, GREEDY_CONTROLLER, GREEDY_CONTROLLER}, o);
    CHECK(s[0].decisions > 0);
}

TEST_CASE("search: a GraphEvaluator searches dcog1v1 positions", "[search][graph]") {
    const GraphNet net = graph_net(11);
    const GraphEvaluator ev(net);
    SearchConfig cfg;
    cfg.simulations = 48;
    cfg.determinizations = 4;
    for (const OpponentModel model : {OpponentModel::NETWORK, OpponentModel::POLICY}) {
        cfg.opponents = model;
        Search search(ev, cfg);
        const vector<Point> pts = dcog_points(13, 11);
        REQUIRE(pts.size() > 5);
        for (size_t i = 0; i < pts.size(); i += 4) {
            const Point& p = pts[i];
            const SearchResult r = search.run(p.board, p.state, p.belief, p.decision, 77 + i);
            CHECK(is_legal(p.decision.mask, p.decision.phase, r.action));
            CHECK(r.simulations == 48);
            for (const RootMove& m : r.root) {
                CHECK(m.value[2] == 0);  // empty seats stay 0
                CHECK(m.value[3] == 0);
            }
            // The same search on a resampled deal of what the searcher cannot see.
            const GameState other = resample_hidden(p.board, p.state, p.belief, p.decision.player, 5 + i);
            const SearchResult again = search.run(p.board, other, p.belief, p.decision, 77 + i);
            CHECK(idx(again.action.type) == idx(r.action.type));
            CHECK(again.action.arg == r.action.arg);
            CHECK(again.evaluations == r.evaluations);
        }
    }
    // A player for eval's matches.
    SearchPlayer player(ev, cfg);
    NetworkPlayer plain(ev, false);
    const vector<Point> pts = dcog_points(14, 31);
    for (const Point& p : pts) {
        CHECK(is_legal(p.decision.mask, p.decision.phase,
                       player.choose_with_belief(p.board, p.state, p.belief, p.decision, 1)));
        CHECK(is_legal(p.decision.mask, p.decision.phase,
                       plain.choose_with_belief(p.board, p.state, p.belief, p.decision, 1)));
    }
}

// Throughput of dcog1v1 self-play with a random GraphNet of the default architecture
// (graphnet.PROPOSED_SIZES widths with this encoder's features), BLAS if built, all cores.
// Run by hand: test_batch_rollout "[.bench]" -s
TEST_CASE("batch rollout: dcog1v1 self-play throughput", "[.bench]") {
    const char* env = getenv("CATAN_BATCH_BENCH_GAMES");
    const int games = env ? atoi(env) : 96;
    GraphNet net = graph_net(21, true, false);
    if (GraphNet::blas_available()) {
        net.set_backend(GraphNet::Backend::blas);
        GraphNet::blas_single_threaded();
    }
    const GraphEvaluator ev(net);
    const int threads = static_cast<int>(thread::hardware_concurrency());
    const char* genv = getenv("CATAN_BATCH_BENCH_GROUP");
    for (const int batch : {1, 8}) {
        BatchOptions o;
        o.threads = threads;
        o.batch = batch;
        o.group = genv ? atoi(genv) : 0;
        o.seed = 1;
        BatchStats st;
        const auto t0 = chrono::steady_clock::now();
        const auto r = run_batch_rollout({&ev}, lineup_of(games, {{0, 0}}), o, &st);
        const double wall = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        int64_t rows = 0, forced = 0, plies = 0;
        for (const BatchGame& g : r) {
            rows += g.decisions;
            forced += g.forced;
            plies += g.actions;
        }
        printf("%s, %d threads, batch %d, group %d: %d games in %.2f s = %.2f games/s, %.0f decisions/s "
               "(%.0f recorded/game, %.0f forced/game, %.0f actions/game); thread time: encode "
               "%.1f%% (%.1f us/pos), forward %.1f%% (%.1f us/pos), rest %.1f%%; %.1f pos/forward\n",
               net.backend() == GraphNet::Backend::blas ? "blas" : "portable", threads, batch,
               o.group, games, wall, games / wall, rows / wall, double(rows) / games, double(forced) / games,
               double(plies) / games, 100 * st.encode_seconds / st.total_seconds,
               1e6 * st.encode_seconds / st.positions, 100 * st.forward_seconds / st.total_seconds,
               1e6 * st.forward_seconds / st.positions,
               100 * (st.total_seconds - st.encode_seconds - st.forward_seconds) / st.total_seconds,
               double(st.positions) / st.forwards);
    }
}

TEST_CASE("batch rollout: half_inputs records the float32 rows as binary16", "[batch]") {
    CHECK(float_to_half(0.0f) == 0x0000);
    CHECK(float_to_half(-0.0f) == 0x8000);
    CHECK(float_to_half(1.0f) == 0x3c00);
    CHECK(float_to_half(-2.0f) == 0xc000);
    CHECK(float_to_half(65504.0f) == 0x7bff);
    CHECK(float_to_half(65520.0f) == 0x7c00);
    CHECK(float_to_half(1e-7f) == 0x0002);           // subnormal: 1e-7 / 2^-24 = 1.68 -> 2
    CHECK(float_to_half(1.0f + 1.0f / 2048) == 0x3c00);  // tie -> even
    CHECK(float_to_half(1.0f + 3.0f / 2048) == 0x3c02);  // tie -> even (up)
    CHECK(float_to_half(0.1f) == 0x2e66);

    const GraphNet learner = graph_net(31);
    const GraphEvaluator e0(learner);
    const vector<int8_t> lineup = lineup_of(3, {{0, 0}});
    BatchOptions a;
    a.seed = 3;
    BatchOptions h = a;
    h.half_inputs = true;
    const auto ra = run_batch_rollout({&e0}, lineup, a);
    const auto rh = run_batch_rollout({&e0}, lineup, h);
    for (size_t g = 0; g < ra.size(); ++g) {
        CHECK(ra[g].type == rh[g].type);
        REQUIRE(rh[g].input.size() * 2 == ra[g].input.size());
        bool same = true;
        for (size_t f = 0; f < rh[g].input.size() / 2; ++f) {
            float x;
            uint16_t want, got;
            memcpy(&x, ra[g].input.data() + 4 * f, 4);
            memcpy(&got, rh[g].input.data() + 2 * f, 2);
            want = float_to_half(x);
            same = same && want == got;
        }
        CHECK(same);
    }
    const Mlp mlp = catan::test::parse_tensors(catan::test::random_tensors(3, 16, 1, true));
    const ObsEvaluator obs(mlp);
    CHECK_THROWS_AS(run_batch_rollout({&obs}, {0, 0}, h), invalid_argument);
}

TEST_CASE("batch rollout: with BLAS, the same games for any thread count", "[batch]") {
    GraphNet learner = graph_net(41);
    if (!GraphNet::blas_available()) SKIP("no BLAS backend in this build");
    learner.set_backend(GraphNet::Backend::blas);
    const GraphEvaluator e0(learner);
    const vector<int8_t> lineup = lineup_of(20, {{0, 0}, {0, GREEDY_CONTROLLER}});
    BatchOptions a;
    a.seed = 8;
    a.batch = 4;
    a.group = 6;
    BatchOptions b = a;
    b.threads = 5;
    const auto ra = run_batch_rollout({&e0}, lineup, a);
    const auto rb = run_batch_rollout({&e0}, lineup, b);
    for (size_t g = 0; g < ra.size(); ++g) {
        INFO("game " << g);
        CHECK(ra[g].type == rb[g].type);
        CHECK(ra[g].arg == rb[g].arg);
        CHECK(ra[g].log_prob == rb[g].log_prob);
        CHECK(ra[g].value == rb[g].value);
    }
}
