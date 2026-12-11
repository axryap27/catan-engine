// Tests for mlp.h (the network's forward pass and weights file) and sample.h (the move
// distribution), written from the headers.
//
// The forward pass is checked against reference_forward (mlp_testing.h), a plain double
// transcription of the definition, on observations from real games, and against outputs worked
// out by hand for a two-unit net. The Python suite (train/tests/test_cpp_rollout.py) checks the
// same nets against torch itself, through the exporter.
//
// The sampler is checked for legality on real positions, for its log-probabilities against
// move_log_prob, and for its distribution with chi-square tests on fixed seeds.

#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "catan/belief.h"
#include "catan/board.h"
#include "catan/chance.h"
#include "catan/encode.h"
#include "catan/mask.h"
#include "catan/mlp.h"
#include "catan/rng.h"
#include "catan/rules.h"
#include "catan/sample.h"
#include "mlp_testing.h"

using namespace std;
using namespace catan;
using namespace catan::test;

namespace {

// ---- positions from real games ----------------------------------------------------------------

struct Position {
    Observation obs;
    MaskBuffer mask;
    Phase phase;
    Decision decision;
};

// Every `every`-th player decision of `games` games of uniform random play (nth_legal), with
// the decider's observation (beliefs tracked from the events, as the Python module does).
vector<Position> positions(int games, int every) {
    vector<Position> out;
    int counter = 0;
    for (int seed = 1; seed <= games; ++seed) {
        const Board board = random_board(seed);
        GameState s = initial_state(board);
        BeliefState belief = initial_belief();
        for (Decision d = next_decision(board, s); d.kind != DecisionKind::TERMINAL;
             d = next_decision(board, s)) {
            EventList events;
            if (d.kind == DecisionKind::CHANCE) {
                events = apply_chance(board, s, sample_chance(d.chance, s, seed));
            } else {
                if (counter++ % every == 0) {
                    Position p;
                    encode(board, s, belief, d.player, p.obs);
                    encode_mask(d, p.mask);
                    p.phase = s.pub.phase;
                    p.decision = d;
                    out.push_back(p);
                }
                const uint64_t r = random_u64(seed, 77, s.pub.ply);
                events =
                    apply(board, s, nth_legal(d.mask, d.phase, static_cast<int>(r % d.n_legal)));
            }
            observe(belief, s.pub, events);
        }
    }
    return out;
}

const vector<Position>& some_positions() {
    static const vector<Position> p = positions(6, 7);
    return p;
}

bool contains(const string& text, const string& part) {
    return text.find(part) != string::npos;
}

// The message of the std::invalid_argument that parsing `file` throws ("" if none).
string parse_error(const vector<uint8_t>& file) {
    try {
        Mlp::parse(file.data(), file.size());
    } catch (const invalid_argument& e) {
        return e.what();
    }
    return "";
}

void put_u32(vector<uint8_t>& file, size_t offset, uint32_t v) {
    for (int i = 0; i < 4; ++i) file[offset + i] = static_cast<uint8_t>(v >> (8 * i));
}

// Header field offsets (mlp.h): magic, then version, encode_version, obs_size, mask_size,
// hidden, layers, has_value.
constexpr size_t VERSION_AT = 8, ENCODE_AT = 12, OBS_AT = 16, MASK_AT = 20, HIDDEN_AT = 24,
                 LAYERS_AT = 28, VALUE_AT = 32;

}  // namespace

// ---- the weights file ---------------------------------------------------------------------------

TEST_CASE("parse reads the file's shape") {
    const MlpTensors t = random_tensors(1, 24, 3, true);
    const Mlp net = parse_tensors(t);
    CHECK(net.hidden() == 24);
    CHECK(net.layers() == 3);
    CHECK(net.has_value());
    const Mlp plain = parse_tensors(random_tensors(2, 8, 1, false));
    CHECK(plain.hidden() == 8);
    CHECK(plain.layers() == 1);
    CHECK_FALSE(plain.has_value());
}

TEST_CASE("parse rejects files that do not fit, saying why") {
    const vector<uint8_t> good = weights_file(random_tensors(1, 8, 2, true));
    REQUIRE(parse_error(good).empty());

    const auto with = [&](size_t at, uint32_t v) {
        vector<uint8_t> f = good;
        put_u32(f, at, v);
        return parse_error(f);
    };
    CHECK(contains(parse_error({}), "too short"));
    CHECK(contains(parse_error(vector<uint8_t>(good.begin(), good.begin() + 20)), "too short"));
    vector<uint8_t> magic = good;
    magic[0] = 'X';
    CHECK(contains(parse_error(magic), "CATANMLP"));
    CHECK(contains(with(VERSION_AT, 2), "format version 2"));
    CHECK(contains(with(VERSION_AT, 0), "format version 0"));
    CHECK(contains(with(ENCODE_AT, ENCODE_VERSION + 1), "encode version"));
    CHECK(contains(with(OBS_AT, OBS_SIZE + 1), "OBS_SIZE"));
    CHECK(contains(with(MASK_AT, MASK_SIZE - 1), "MASK_SIZE"));
    CHECK(contains(with(HIDDEN_AT, 0), "hidden must be"));
    CHECK(contains(with(HIDDEN_AT, MLP_MAX_HIDDEN + 1), "hidden must be"));
    CHECK(contains(with(LAYERS_AT, 0), "layers must be"));
    CHECK(contains(with(LAYERS_AT, MLP_MAX_LAYERS + 1), "layers must be"));
    CHECK(contains(with(VALUE_AT, 2), "has_value"));
    // A header that does not match the tensors that follow: the length is wrong.
    CHECK(contains(with(HIDDEN_AT, 9), "bytes"));
    CHECK(contains(with(LAYERS_AT, 3), "bytes"));
    CHECK(contains(with(VALUE_AT, 0), "bytes"));
    vector<uint8_t> shorter(good.begin(), good.end() - 4);
    CHECK(contains(parse_error(shorter), "bytes"));
    vector<uint8_t> longer = good;
    longer.push_back(0);
    CHECK(contains(parse_error(longer), "bytes"));

    for (const float bad : {NAN, INFINITY, -INFINITY}) {
        MlpTensors t = random_tensors(1, 8, 2, true);
        t.gain[1][3] = bad;
        CHECK(contains(parse_error(weights_file(t)), "not finite"));
        t = random_tensors(1, 8, 2, true);
        t.value_b = bad;
        CHECK(contains(parse_error(weights_file(t)), "not finite"));
    }
}

// ---- the forward pass ---------------------------------------------------------------------------

TEST_CASE("forward matches outputs worked out by hand") {
    // hidden 2, one layer: unit 0 reads input 100 alone, unit 1 reads nothing. With obs[100] = 3
    // the layer's output is (log1p(3), 0); LayerNorm over two values gives (d, -d) / sqrt(d^2 +
    // eps) with d = log1p(3) / 2; ReLU keeps the first, x0. Head row j: weights (j / 100, 7),
    // bias 1, so logit j = 1 + x0 j / 100. Value: 2 x0 - 1.
    MlpTensors t;
    t.hidden = 2;
    t.layers = 1;
    t.has_value = true;
    t.weight = {vector<float>(2 * OBS_SIZE, 0.0f)};
    t.weight[0][100] = 1.0f;
    t.bias = {{0.0f, 0.0f}};
    t.gain = {{1.0f, 1.0f}};
    t.shift = {{0.0f, 0.0f}};
    t.head_w.assign(MASK_SIZE * 2, 7.0f);
    t.head_b.assign(MASK_SIZE, 1.0f);
    for (int j = 0; j < MASK_SIZE; ++j) t.head_w[2 * j] = static_cast<float>(j) / 100;
    t.value_w = {2.0f, 5.0f};
    t.value_b = -1.0f;
    const Mlp net = parse_tensors(t);

    Observation obs{};
    obs[100] = 3;
    const double d = log1p(3.0) / 2;
    const double x0 = d / sqrt(d * d + 1e-5);
    float logits[MASK_SIZE];
    float value = 0;
    Mlp::Scratch scratch;
    net.forward(obs.data(), logits, &value, scratch);
    for (int j = 0; j < MASK_SIZE; ++j) {
        CHECK(fabs(logits[j] - (1 + x0 * j / 100)) < 1e-6);
    }
    CHECK(fabs(value - (2 * x0 - 1)) < 1e-6);

    // All-zero input: both units are 0, LayerNorm gives 0 (not NaN, thanks to eps), so the
    // logits are the head's biases and the value its bias.
    obs.fill(0);
    net.forward(obs.data(), logits, &value, scratch);
    for (int j = 0; j < MASK_SIZE; ++j) CHECK(logits[j] == 1.0f);
    CHECK(value == -1.0f);
}

TEST_CASE("forward matches the double-precision reference on real observations") {
    // Widths that are and are not multiples of the kernel's block, one and several layers.
    struct Shape {
        int hidden, layers;
        bool value;
    };
    for (const Shape shape : {Shape{24, 3, true}, Shape{32, 1, false}, Shape{70, 2, true}}) {
        const MlpTensors t = random_tensors(7, shape.hidden, shape.layers, shape.value, 2.0f);
        const Mlp net = parse_tensors(t);
        Mlp::Scratch scratch;
        float logits[MASK_SIZE];
        float value = 0;
        vector<Observation> inputs;
        for (const Position& p : some_positions()) inputs.push_back(p.obs);
        Observation zeros{}, full{};
        full.fill(255);
        inputs.push_back(zeros);
        inputs.push_back(full);
        double worst = 0;
        double worst_real = 0;  // on the game observations alone
        for (const Observation& obs : inputs) {
            if (&obs == &inputs[inputs.size() - 2]) worst_real = worst;
            net.forward(obs.data(), logits, shape.value ? &value : nullptr, scratch);
            const vector<double> want = reference_forward(t, obs.data());
            for (int j = 0; j < MASK_SIZE; ++j) {
                worst = max(worst, fabs(logits[j] - want[j]) / (1 + fabs(want[j])));
            }
            if (shape.value)
                worst = max(worst, fabs(value - want[MASK_SIZE]) / (1 + fabs(want[MASK_SIZE])));
        }
        INFO("hidden " << shape.hidden << ", layers " << shape.layers);
        // float32 sums of a few hundred terms: a few 1e-6 off the exact value (as torch is).
        CHECK(worst_real < 2e-5);
        // All 255s: 2355 large terms per sum, float rounding adds up further.
        CHECK(worst < 1e-4);
    }
}

TEST_CASE("the sparse first layer gives exactly the dense one's numbers") {
    const MlpTensors t = random_tensors(3, 40, 2, true, 3.0f);
    const Mlp net = parse_tensors(t);
    Mlp::Scratch a, b;
    for (const Position& p : some_positions()) {
        float sparse[MASK_SIZE], dense[MASK_SIZE];
        float sparse_v = 0, dense_v = 0;
        net.forward(p.obs.data(), sparse, &sparse_v, a);
        net.forward_dense(p.obs.data(), dense, &dense_v, b);
        for (int j = 0; j < MASK_SIZE; ++j) REQUIRE(sparse[j] == dense[j]);
        REQUIRE(sparse_v == dense_v);
    }
}

TEST_CASE("forward is a pure function of the weights and the observation") {
    const MlpTensors t = random_tensors(4, 33, 2, false);
    const Mlp net = parse_tensors(t);
    const Mlp again = parse_tensors(t);
    Mlp::Scratch shared, fresh;
    // Warm the shared scratch with a bigger net first: leftovers must not leak into results.
    const Mlp big = parse_tensors(random_tensors(5, 100, 2, false));
    float tmp[MASK_SIZE];
    big.forward(some_positions()[0].obs.data(), tmp, nullptr, shared);
    for (const Position& p : some_positions()) {
        float x[MASK_SIZE], y[MASK_SIZE];
        net.forward(p.obs.data(), x, nullptr, shared);
        again.forward(p.obs.data(), y, nullptr, fresh);
        REQUIRE(memcmp(x, y, sizeof x) == 0);
    }
    float value = 0;
    CHECK_THROWS_AS(net.forward(some_positions()[0].obs.data(), tmp, &value, shared), logic_error);
}

// ---- the move distribution ----------------------------------------------------------------------

TEST_CASE("arg_section follows actions.py's table") {
    using A = ActionType;
    const map<A, pair<int, int>> table = {
        {A::BUILD_SETTLEMENT, {MASK_SETTLEMENT, NUM_VERTICES}},
        {A::BUILD_CITY, {MASK_CITY, NUM_VERTICES}},
        {A::BUILD_ROAD, {MASK_EDGE, NUM_EDGES}},
        {A::MOVE_ROBBER, {MASK_TILE, NUM_HEXES}},
        {A::PLAY_DEV, {MASK_DEVCARD, NUM_DEV}},
        {A::STEAL, {MASK_PLAYER, 3}},
        {A::BANK_EXCHANGE, {MASK_RESOURCE, NUM_RES}},
        {A::DISCARD, {MASK_RESOURCE, NUM_RES}},
    };
    for (int p = 0; p <= static_cast<int>(Phase::TERMINAL); ++p) {
        const auto phase = static_cast<Phase>(p);
        for (int type = 0; type < NUM_ACTION_TYPES; ++type) {
            const ArgSection s = arg_section(phase, type);
            pair<int, int> want{0, 0};
            if (const auto it = table.find(static_cast<A>(type)); it != table.end())
                want = it->second;
            if (type == idx(A::PLAY_DEV) &&
                (phase == Phase::YOP_PICK || phase == Phase::MONOPOLY_PICK)) {
                want = {MASK_RESOURCE, NUM_RES};
            }
            INFO("phase " << p << " type " << type);
            CHECK(s.size == want.second);
            if (want.second) CHECK(s.offset == want.first);
        }
    }
}

TEST_CASE("unit_interval maps 64 bits into the interval from 0 (excluded) to 1") {
    CHECK(unit_interval(0) == 0x1.0p-53);
    CHECK(unit_interval(~uint64_t{0}) == 1.0);
    for (uint64_t i = 0; i < 1000; ++i) {
        const double u = unit_interval(random_u64(9, 9, i));
        REQUIRE(u > 0);
        REQUIRE(u <= 1);
    }
}

TEST_CASE("sample_move picks legal moves, with move_log_prob's log-probability") {
    const MlpTensors t = random_tensors(11, 32, 2, false, 4.0f);
    const Mlp net = parse_tensors(t);
    Mlp::Scratch scratch;
    uint64_t n = 0;
    for (const Position& p : some_positions()) {
        float logits[MASK_SIZE];
        net.forward(p.obs.data(), logits, nullptr, scratch);
        for (int k = 0; k < 4; ++k, ++n) {
            const double u_type = unit_interval(random_u64(1, n, 0));
            const double u_arg = unit_interval(random_u64(1, n, 1));
            const SampledMove m = sample_move(logits, p.mask.data(), p.phase, u_type, u_arg);
            const Action a{static_cast<ActionType>(m.type), m.arg};
            REQUIRE(is_legal(p.decision.mask, p.decision.phase, a));
            const ArgSection s = arg_section(p.phase, m.type);
            if (s.size == 0) REQUIRE(m.arg == 0);
            const double lp = move_log_prob(logits, p.mask.data(), p.phase, m.type, m.arg);
            REQUIRE(lp <= 0);
            REQUIRE(m.log_prob == static_cast<float>(lp));
        }
    }
}

TEST_CASE("move_log_prob sums to 1 over the legal moves") {
    const Mlp net = parse_tensors(random_tensors(12, 16, 1, false, 3.0f));
    Mlp::Scratch scratch;
    for (const Position& p : some_positions()) {
        float logits[MASK_SIZE];
        net.forward(p.obs.data(), logits, nullptr, scratch);
        double total = 0;
        for (int i = 0; i < count_legal(p.decision.mask, p.decision.phase); ++i) {
            const Action a = nth_legal(p.decision.mask, p.decision.phase, i);
            total += exp(move_log_prob(logits, p.mask.data(), p.phase, idx(a.type), a.arg));
        }
        REQUIRE(fabs(total - 1) < 1e-9);
    }
    const Position& p = some_positions()[0];
    float logits[MASK_SIZE] = {};
    for (int type = 0; type < NUM_ACTION_TYPES; ++type) {
        if (!p.mask[MASK_TYPE + type]) {
            CHECK_THROWS_AS(move_log_prob(logits, p.mask.data(), p.phase, type, 0),
                            invalid_argument);
        }
    }
}

namespace {

// A MAIN-phase-like mask: legal types BUILD_ROAD (edges 3, 10, 40), BUILD_CITY (vertices 5, 6),
// BUY_DEV and END_TURN; everything else illegal, with large logits on the illegal entries to
// show they never get any probability.
struct Fixed {
    MaskBuffer mask{};
    float logits[MASK_SIZE] = {};
    Fixed() {
        for (float& l : logits) l = 50.0f;  // illegal entries: huge, and must never be drawn
        const auto legal = [&](int at, float logit) {
            mask[at] = 1;
            logits[at] = logit;
        };
        legal(MASK_TYPE + idx(ActionType::BUILD_ROAD), 0.5f);
        legal(MASK_TYPE + idx(ActionType::BUILD_CITY), -0.25f);
        legal(MASK_TYPE + idx(ActionType::BUY_DEV), 1.0f);
        legal(MASK_TYPE + idx(ActionType::END_TURN), 0.0f);
        legal(MASK_EDGE + 3, 0.0f);
        legal(MASK_EDGE + 10, 1.5f);
        legal(MASK_EDGE + 40, -1.0f);
        legal(MASK_CITY + 5, 2.0f);
        legal(MASK_CITY + 6, 0.0f);
        // The settlement section is all illegal, so whatever its logits say never matters.
    }
};

// Chi-square statistic of counts against probabilities over the same keys.
double chi_square(const map<pair<int, int>, int>& counts, const map<pair<int, int>, double>& p,
                  int n) {
    double chi2 = 0;
    for (const auto& [key, prob] : p) {
        const auto it = counts.find(key);
        const double observed = it == counts.end() ? 0 : it->second;
        const double expected = prob * n;
        chi2 += (observed - expected) * (observed - expected) / expected;
    }
    return chi2;
}

}  // namespace

TEST_CASE("sample_move draws from the two-part softmax (chi-square)") {
    const Fixed f;
    const Phase phase = Phase::MAIN;
    map<pair<int, int>, double> p;
    const vector<pair<int, int>> moves = {{1, 3}, {1, 10}, {1, 40}, {3, 5},
                                          {3, 6}, {4, 0},  {10, 0}};
    double total = 0;
    for (const auto& [type, arg] : moves) {
        p[{type, arg}] = exp(move_log_prob(f.logits, f.mask.data(), phase, type, arg));
        total += p[{type, arg}];
    }
    REQUIRE(fabs(total - 1) < 1e-12);

    constexpr int N = 200000;
    map<pair<int, int>, int> counts;
    for (int i = 0; i < N; ++i) {
        const SampledMove m =
            sample_move(f.logits, f.mask.data(), phase, unit_interval(random_u64(42, i, 0)),
                        unit_interval(random_u64(42, i, 1)));
        REQUIRE(p.count({m.type, m.arg}) == 1);  // never an illegal entry
        ++counts[{m.type, m.arg}];
    }
    // 6 degrees of freedom: P(chi2 > 30) is about 4e-5. The seed is fixed, so this either always
    // passes or always fails; a broken sampler is off by thousands.
    CHECK(chi_square(counts, p, N) < 30);
}

TEST_CASE("sample_move's inverse CDF at the smallest u and at u = 1") {
    const Fixed f;
    // The smallest u takes the first legal type and argument, u = 1 the last.
    SampledMove m = sample_move(f.logits, f.mask.data(), Phase::MAIN, 0x1.0p-53, 0x1.0p-53);
    CHECK(m.type == idx(ActionType::BUILD_ROAD));
    CHECK(m.arg == 3);
    m = sample_move(f.logits, f.mask.data(), Phase::MAIN, 1.0, 1.0);
    CHECK(m.type == idx(ActionType::END_TURN));
    CHECK(m.arg == 0);
    // A near-certain move: log-probability about 0, and drawn for any u.
    Fixed sharp;
    sharp.logits[MASK_TYPE + idx(ActionType::BUY_DEV)] = 80.0f;
    for (const double u : {0x1.0p-53, 0.5, 1.0}) {
        m = sample_move(sharp.logits, sharp.mask.data(), Phase::MAIN, u, u);
        CHECK(m.type == idx(ActionType::BUY_DEV));
        CHECK(m.log_prob > -1e-6f);
    }
}

TEST_CASE("PLAY_DEV's argument is a resource in YOP_PICK and MONOPOLY_PICK") {
    for (const Phase phase : {Phase::YOP_PICK, Phase::MONOPOLY_PICK}) {
        MaskBuffer mask{};
        float logits[MASK_SIZE] = {};
        mask[MASK_TYPE + idx(ActionType::PLAY_DEV)] = 1;
        mask[MASK_RESOURCE + 2] = 1;
        mask[MASK_RESOURCE + 4] = 1;
        logits[MASK_RESOURCE + 4] = 1.0f;
        map<int, int> counts;
        for (int i = 0; i < 2000; ++i) {
            const SampledMove m =
                sample_move(logits, mask.data(), phase, unit_interval(random_u64(5, i, 0)),
                            unit_interval(random_u64(5, i, 1)));
            REQUIRE(m.type == idx(ActionType::PLAY_DEV));
            ++counts[m.arg];
        }
        CHECK(counts.size() == 2);
        CHECK(counts[4] > counts[2]);  // e / (1 + e) = 73% of the draws
        CHECK(fabs(move_log_prob(logits, mask.data(), phase, idx(ActionType::PLAY_DEV), 4) -
                   log(exp(1.0) / (1 + exp(1.0)))) < 1e-12);
    }
}

TEST_CASE("uniform_legal_move: a uniform legal type, then a uniform legal argument") {
    const Fixed f;
    map<pair<int, int>, int> counts;
    constexpr int N = 120000;
    for (int i = 0; i < N; ++i) {
        const Action a = uniform_legal_move(f.mask.data(), Phase::MAIN, random_u64(8, i, 0),
                                            random_u64(8, i, 1));
        ++counts[{idx(a.type), a.arg}];
    }
    // Each of the 4 types a quarter; BUILD_ROAD's 3 edges and BUILD_CITY's 2 vertices split it.
    const map<pair<int, int>, double> p = {
        {{1, 3}, 1.0 / 12}, {{1, 10}, 1.0 / 12}, {{1, 40}, 1.0 / 12}, {{3, 5}, 1.0 / 8},
        {{3, 6}, 1.0 / 8},  {{4, 0}, 0.25},      {{10, 0}, 0.25}};
    CHECK(counts.size() == p.size());
    CHECK(chi_square(counts, p, N) < 30);

    for (const Position& pos : some_positions()) {
        for (uint64_t k = 0; k < 3; ++k) {
            const Action a = uniform_legal_move(pos.mask.data(), pos.phase, random_u64(3, k, 0),
                                                random_u64(3, k, 1));
            REQUIRE(is_legal(pos.decision.mask, pos.decision.phase, a));
        }
    }
}

TEST_CASE("legal_move_probs lists nth_legal's moves with move_log_prob's probabilities") {
    const Mlp net = parse_tensors(random_tensors(13, 16, 1, false, 3.0f));
    Mlp::Scratch scratch;
    Action moves[MAX_LEGAL_MOVES];
    double probs[MAX_LEGAL_MOVES];
    for (const Position& p : some_positions()) {
        float logits[MASK_SIZE];
        net.forward(p.obs.data(), logits, nullptr, scratch);
        const int n = legal_move_probs(logits, p.mask.data(), p.phase, moves, probs);
        REQUIRE(n == count_legal(p.decision.mask, p.decision.phase));
        double total = 0;
        for (int i = 0; i < n; ++i) {
            const Action a = nth_legal(p.decision.mask, p.decision.phase, i);
            REQUIRE(moves[i].type == a.type);
            REQUIRE(moves[i].arg == a.arg);
            const double lp = move_log_prob(logits, p.mask.data(), p.phase, idx(a.type), a.arg);
            REQUIRE(fabs(probs[i] - exp(lp)) < 1e-12);
            total += probs[i];
        }
        REQUIRE(fabs(total - 1) < 1e-9);
    }
}

TEST_CASE("top_move takes the largest legal type logit, then its largest legal argument") {
    // Fixed: types ROAD 0.5, CITY -0.25, BUY_DEV 1.0, END_TURN 0 (illegal entries 50).
    Fixed f;
    Action a = top_move(f.logits, f.mask.data(), Phase::MAIN);
    CHECK((a.type == ActionType::BUY_DEV && a.arg == 0));
    f.logits[MASK_TYPE + idx(ActionType::BUY_DEV)] = -1.0f;
    a = top_move(f.logits, f.mask.data(), Phase::MAIN);
    CHECK((a.type == ActionType::BUILD_ROAD && a.arg == 10));  // edges 3: 0, 10: 1.5, 40: -1
    // A tie between ROAD and CITY goes to the lower type, although CITY's best move is now the
    // single most likely one (0.35 * 0.88 against 0.35 * 0.77): the type is chosen first.
    f.logits[MASK_TYPE + idx(ActionType::BUILD_CITY)] = 0.5f;
    a = top_move(f.logits, f.mask.data(), Phase::MAIN);
    CHECK((a.type == ActionType::BUILD_ROAD && a.arg == 10));

    const Mlp net = parse_tensors(random_tensors(14, 16, 1, false, 3.0f));
    Mlp::Scratch scratch;
    for (const Position& p : some_positions()) {
        float logits[MASK_SIZE];
        net.forward(p.obs.data(), logits, nullptr, scratch);
        const Action m = top_move(logits, p.mask.data(), p.phase);
        REQUIRE(is_legal(p.decision.mask, p.decision.phase, m));
        // No legal type has a larger logit, nor any legal argument of the type's section.
        for (int t = 0; t < NUM_ACTION_TYPES; ++t) {
            if (p.mask[MASK_TYPE + t]) {
                REQUIRE(logits[MASK_TYPE + t] <= logits[MASK_TYPE + idx(m.type)]);
            }
        }
        const ArgSection s = arg_section(p.phase, idx(m.type));
        for (int i = 0; i < s.size; ++i) {
            if (p.mask[s.offset + i]) REQUIRE(logits[s.offset + i] <= logits[s.offset + m.arg]);
        }
    }
}
