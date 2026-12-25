// Tests for playout.h, with small random 1v1 GraphNets on the portable backend (bit-exact in any
// batch): against a playout written out by hand from the header, and its stated properties.

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "catan/belief.h"
#include "catan/board.h"
#include "catan/chance.h"
#include "catan/encode.h"
#include "catan/evaluator.h"
#include "catan/graph_encode.h"
#include "catan/graphnet.h"
#include "catan/mask.h"
#include "catan/playout.h"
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

struct Fixture {
    Board board = random_board(11, Variant::DCOG_1V1);
    vector<PlayoutJob> jobs;  // two moves of one decision each (one stream), from a greedy game

    explicit Fixture(int every = 40) {
        GameState s = initial_state(board);
        BeliefState b = initial_belief();
        const auto greedy = make_greedy_policy();
        for (Decision d = next_decision(board, s); d.kind != DecisionKind::TERMINAL;
             d = next_decision(board, s)) {
            if (d.kind == DecisionKind::CHANCE) {
                observe(b, s.pub, apply_chance(board, s, sample_chance(d.chance, s, 5)));
                continue;
            }
            if (d.n_legal > 1 && s.pub.ply % every == 0) {
                for (int m : {0, d.n_legal - 1}) {
                    jobs.push_back({&board, s, b, d.player, {nth_legal(d.mask, d.phase, m)},
                                    s.pub.ply});
                }
            }
            observe(b, s.pub,
                    apply(board, s, greedy->choose(board, s, d, random_u64(5, 1, s.pub.ply))));
        }
    }
};

float half_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;  // finite values only
    const float v = e ? ldexp(1024.0f + static_cast<float>(m), e - 25) : ldexp(static_cast<float>(m), -24);
    return h & 0x8000 ? -v : v;
}

// Playout i of a job from the header's description, one decision at a time.
void by_hand(const PositionEvaluator& net, const PlayoutJob& job, const PlayoutOptions& o, int i,
             float& result, vector<float>& value, int& evaluations) {
    const Board& board = *job.board;
    const uint64_t key = random_u64(random_u64(o.seed, PLAYOUT_STREAM, job.stream), 0, i);
    GameState s = resample_hidden(board, job.state, job.belief, job.seat, key);
    BeliefState b = resampled_belief(job.belief, s, job.seat);
    size_t moves = 0;
    uint64_t searches = 0;
    EvalScratch scratch;
    evaluations = 0;
    value.clear();
    for (;;) {
        const Decision d = next_decision(board, s);
        if (d.kind == DecisionKind::TERMINAL) {
            const uint8_t w = winner(board, s.pub);
            result = w == NONE ? 0.5f : w == job.seat ? 1.0f : 0.0f;
            value.resize(o.horizons.size(), result);
            return;
        }
        if (d.kind == DecisionKind::CHANCE) {
            observe(b, s.pub, apply_chance(board, s, sample_chance(d.chance, s, key)));
            continue;
        }
        Action a;
        if (moves < job.first.size()) {
            a = job.first[moves++];
        } else if (d.n_legal == 1) {
            a = nth_legal(d.mask, d.phase, 0);
        } else {
            MaskBuffer mask;
            float logits[MASK_SIZE], win;
            encode_mask(d, mask);
            const EvalPosition p{&board, &s, &b, d.player};
            net.evaluate(&p, 1, nullptr, logits, &win, scratch);
            a = top_move(logits, mask.data(), d.phase);
            if (o.search.simulations >= 2) {
                Search search(net, o.search);
                const SearchResult r = search.run(board, s, b, d, random_u64(key, 1, searches++));
                a = r.action;
                evaluations += r.evaluations;
            } else {
                ++evaluations;
            }
            const double v = d.player == job.seat ? double{win} : 1 - double{win};
            while (value.size() < o.horizons.size() &&
                   s.pub.turn >= job.state.pub.turn + o.horizons[value.size()]) {
                value.push_back(static_cast<float>(v));
            }
            if (!o.to_end && value.size() == o.horizons.size()) {
                result = value.back();
                return;
            }
        }
        observe(b, s.pub, apply(board, s, a));
    }
}

void require_by_hand(const PositionEvaluator& net, const Fixture& f, const PlayoutOptions& o) {
    const PlayoutResults r = run_playouts(net, f.jobs, o);
    const size_t h = o.horizons.size();
    for (size_t j = 0; j < f.jobs.size(); ++j) {
        for (int i = 0; i < o.samples; ++i) {
            const size_t at = j * static_cast<size_t>(o.samples) + static_cast<size_t>(i);
            float result = 0;
            vector<float> value;
            int evaluations = 0;
            by_hand(net, f.jobs[j], o, o.first_sample + i, result, value, evaluations);
            CAPTURE(j, i);
            REQUIRE(r.result[at] == result);
            REQUIRE(r.evaluations[at] == evaluations);
            for (size_t k = 0; k < h; ++k) REQUIRE(r.value[at * h + k] == value[k]);
        }
    }
}

}  // namespace

TEST_CASE("playouts are the ones described, whatever the threads and batch", "[playout]") {
    const GraphNet net = graph_net(3);
    const GraphEvaluator ev(net);
    const Fixture f;
    REQUIRE(f.jobs.size() >= 4);
    PlayoutOptions o;
    o.samples = 3;
    o.first_sample = 2;
    o.seed = 9;
    o.horizons = {0, 6, 15};
    o.threads = 3;
    o.batch = 4;
    require_by_hand(ev, f, o);
    o.to_end = false;
    o.threads = 1;
    o.batch = 7;
    require_by_hand(ev, f, o);
}

TEST_CASE("recorded inputs are what the first horizon's value was read from", "[playout]") {
    const GraphNet net = graph_net(8);
    const GraphEvaluator ev(net);
    const Fixture f;
    PlayoutOptions o;
    o.samples = 3;
    o.record = 2;
    o.horizons = {2, 9};
    o.threads = 2;
    o.batch = 5;
    const PlayoutResults r = run_playouts(ev, f.jobs, o);
    const size_t width = ev.input_bytes() / sizeof(float);
    REQUIRE(r.input.size() == f.jobs.size() * 2 * width);
    REQUIRE(r.input_mine.size() == f.jobs.size() * 2);
    EvalScratch scratch;
    int ended = 0, opponents = 0;
    for (size_t j = 0; j < f.jobs.size(); ++j) {
        for (size_t i = 0; i < 2; ++i) {
            const size_t row = j * 2 + i;
            const float value = r.value[(j * 3 + i) * 2];
            if (r.input_mine[row] == NONE) {
                ++ended;
                REQUIRE(value == r.result[j * 3 + i]);
                continue;
            }
            vector<float> x(width);
            for (size_t k = 0; k < width; ++k) x[k] = half_to_float(r.input[row * width + k]);
            float logits[MASK_SIZE], win;
            ev.forward(x.data(), 1, nullptr, logits, &win, scratch);
            opponents += r.input_mine[row] == 0;
            REQUIRE(abs((r.input_mine[row] ? win : 1 - win) - value) < 2e-3f);  // half precision
        }
    }
    REQUIRE(opponents > 0);
    REQUIRE(ended < static_cast<int>(r.input_mine.size()));
}

TEST_CASE("playouts by search are the ones described", "[playout]") {
    const GraphNet net = graph_net(4);
    const GraphEvaluator ev(net);
    const Fixture f(90);
    PlayoutOptions o;
    o.samples = 2;
    o.horizons = {4};
    o.to_end = false;
    o.search.simulations = 6;
    o.threads = 2;
    o.batch = 3;
    require_by_hand(ev, f, o);
}

// `net` in single precision behind the BatchForward of served_evaluator.h.
BatchForward forward_of(const GraphNet& net, const GraphEvaluator& ev, atomic<int64_t>& rows) {
    return [&](const uint16_t* in, int n, float* logits, float* win) {
        rows += n;
        const size_t width = ev.input_bytes() / sizeof(float);
        vector<float> x(width * static_cast<size_t>(n));
        for (size_t i = 0; i < x.size(); ++i) x[i] = half_to_float(in[i]);
        GraphNet::Scratch scratch;
        net.forward(x.data(), n, logits, win, scratch);
        for (int i = 0; i < n; ++i) win[i] = 1 / (1 + exp(-win[i]));
    };
}

TEST_CASE("equal positions share a row, and the split between CPU and forward is by sample",
          "[playout]") {
    const GraphNet net = graph_net(9);
    const GraphEvaluator ev(net);
    const Fixture f;
    PlayoutOptions o;
    o.samples = 40;
    o.horizons = {2};
    o.to_end = false;
    o.batch = 80;
    const PlayoutResults cpu = run_playouts(ev, f.jobs, o);
    int64_t asked = 0;
    for (const int32_t e : cpu.evaluations) asked += e;
    CHECK(cpu.rows < asked * 9 / 10);
    o.batch = 1;  // nothing to share a row with
    const PlayoutResults alone = run_playouts(ev, f.jobs, o);
    CHECK(alone.rows == asked);
    REQUIRE(alone.result == cpu.result);
    REQUIRE(alone.evaluations == cpu.evaluations);

    o.batch = 30;
    atomic<int64_t> none{0}, some{0};
    o.forward = forward_of(net, ev, none);
    const PlayoutResults served = run_playouts(ev, f.jobs, o);
    CHECK(none == served.rows);
    for (const int first : {0, 7}) {
        o.first_sample = first;
        some = 0;
        o.forward = forward_of(net, ev, some);
        o.local_sixteenths = 5;
        o.local_threads = 2;
        const PlayoutResults split = run_playouts(ev, f.jobs, o);
        CHECK(some > 0);
        CHECK(some < split.rows);
        o.local_sixteenths = 0;
        const PlayoutResults all = run_playouts(ev, f.jobs, o);
        o.forward = nullptr;
        const PlayoutResults here = run_playouts(ev, f.jobs, o);
        for (size_t i = 0; i < split.result.size(); ++i) {
            const bool local = (static_cast<size_t>(first) + i % 40) % 16 < 5;
            REQUIRE(split.result[i] == (local ? here : all).result[i]);
        }
    }
}

TEST_CASE("a served forward gives the same playouts, and its failure is reported", "[playout]") {
    const GraphNet net = graph_net(5);
    const GraphEvaluator ev(net);
    const Fixture f(80);
    PlayoutOptions o;
    o.samples = 2;
    o.horizons = {3};
    o.threads = 3;
    o.batch = 5;
    const PlayoutResults cpu = run_playouts(ev, f.jobs, o);
    int calls = 0;
    // Constant answers: legal play whatever they are, and as many playouts.
    o.forward = [&](const uint16_t*, int n, float* logits, float* win) {
        ++calls;
        fill(logits, logits + n * ev.mask_layout().size(), 0.0f);
        fill(win, win + n, 0.25f);
    };
    const PlayoutResults served = run_playouts(ev, f.jobs, o);
    REQUIRE(calls > 0);
    REQUIRE(served.result.size() == cpu.result.size());
    for (float v : served.value) REQUIRE((v == 0.25f || v == 0.75f || v == 0 || v == 1 || v == 0.5f));
    o.forward = [](const uint16_t*, int, float*, float*) { throw runtime_error("gpu"); };
    REQUIRE_THROWS_AS(run_playouts(ev, f.jobs, o), runtime_error);
}

TEST_CASE("playouts do not use what the seat cannot know", "[playout]") {
    const GraphNet net = graph_net(6);
    const GraphEvaluator ev(net);
    const Fixture f(30);
    vector<PlayoutJob> dealt = f.jobs;
    bool differs = false;
    for (PlayoutJob& j : dealt) {
        const GameState other = resample_hidden(*j.board, j.state, j.belief, j.seat, 77);
        differs |= memcmp(&other, &j.state, sizeof other) != 0;
        j.state = other;
    }
    REQUIRE(differs);
    PlayoutOptions o;
    o.samples = 2;
    o.horizons = {0, 8};
    const PlayoutResults a = run_playouts(ev, f.jobs, o), b = run_playouts(ev, dealt, o);
    REQUIRE(a.result == b.result);
    REQUIRE(a.value == b.value);
}

TEST_CASE("bad playout options are refused", "[playout]") {
    const GraphNet net = graph_net(7);
    const GraphEvaluator ev(net);
    const Fixture f(90);
    const auto refused = [&](auto change) {
        PlayoutOptions o;
        vector<PlayoutJob> jobs = f.jobs;
        change(o, jobs);
        REQUIRE_THROWS_AS(run_playouts(ev, jobs, o), invalid_argument);
    };
    refused([](auto& o, auto&) { o.samples = 0; });
    refused([](auto& o, auto&) { o.first_sample = -1; });
    refused([](auto& o, auto&) { o.batch = 0; });
    refused([](auto& o, auto&) { o.local_sixteenths = 16; });
    refused([](auto& o, auto&) { o.local_threads = 0; });
    refused([](auto& o, auto&) { o.horizons = {3, 1}; });
    refused([](auto& o, auto&) { o.to_end = false; });
    refused([](auto& o, auto&) { o.search.simulations = -1; });
    refused([](auto& o, auto&) { o.record = 1; });
    refused([](auto& o, auto&) { o.record = 2, o.horizons = {0}; });
    refused([](auto& o, auto&) { o.record = 1, o.horizons = {0}, o.search.simulations = 4; });
    refused([](auto&, auto& jobs) { jobs[0].first = {{ActionType::DISCARD, 0}}; });
    refused([](auto&, auto& jobs) { jobs[0].seat ^= 1; });
    refused([](auto&, auto& jobs) { jobs[0].board = nullptr; });
    REQUIRE(run_playouts(ev, {}, {}).result.empty());
}
