// Tests for tilenet.h (the tiles network's forward pass and weights file), written from the
// header.
//
// The forward pass is checked against reference_tiles_forward (tiles_testing.h), a plain double
// transcription of the definition with its own board map, on observations from real games and
// for shapes that do and do not fit the kernels' blocks; the board logits' wiring by hand; the
// results for purity and for thread independence; the sampler on its logits for legality. The
// Python suite (train/tests/test_cpp_tiles.py) checks the same against torch itself, through
// the exporter.

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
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
#include "catan/tilenet.h"
#include "catan/topology.h"
#include "mlp_testing.h"
#include "tiles_testing.h"

using namespace std;
using namespace catan;
using namespace catan::test;

namespace {

struct Position {
    Observation obs;
    MaskBuffer mask;
    Phase phase;
    Decision decision;
};

// Every `every`-th player decision of `games` games of uniform random play, with the decider's
// observation (beliefs tracked from the events, as the Python module does).
vector<Position> positions(int games, int every) {
    vector<Position> out;
    int counter = 0;
    for (int seed = 11; seed < 11 + games; ++seed) {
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
                const uint64_t r = random_u64(seed, 78, s.pub.ply);
                events =
                    apply(board, s, nth_legal(d.mask, d.phase, static_cast<int>(r % d.n_legal)));
            }
            observe(belief, s.pub, events);
        }
    }
    return out;
}

const vector<Position>& some_positions() {
    static const vector<Position> p = positions(4, 23);
    return p;
}

bool contains(const string& text, const string& part) {
    return text.find(part) != string::npos;
}

string parse_error(const vector<uint8_t>& file) {
    try {
        TileNet::parse(file.data(), file.size());
    } catch (const invalid_argument& e) {
        return e.what();
    }
    return "";
}

void put_u32(vector<uint8_t>& file, size_t offset, uint32_t v) {
    for (int i = 0; i < 4; ++i) file[offset + i] = static_cast<uint8_t>(v >> (8 * i));
}

// Header field offsets (tilenet.h): magic, then version, encode_version, obs_size, mask_size,
// hidden, layers, has_value, dim, heads, blocks, ff.
constexpr size_t VERSION_AT = 8, ENCODE_AT = 12, OBS_AT = 16, MASK_AT = 20, HIDDEN_AT = 24,
                 LAYERS_AT = 28, VALUE_AT = 32, DIM_AT = 36, HEADS_AT = 40, BLOCKS_AT = 44,
                 FF_AT = 48;

TileSizes sizes(int hidden, int layers, int dim, int heads, int blocks, int ff, bool value) {
    TileSizes s;
    s.hidden = hidden;
    s.layers = layers;
    s.dim = dim;
    s.heads = heads;
    s.blocks = blocks;
    s.ff = ff;
    s.has_value = value;
    return s;
}

// The default sizes of tiles.py (hidden 256, layers 2, dim 32, heads 2, blocks 2, ff 64).
TileSizes default_sizes(bool value) {
    return sizes(256, 2, 32, 2, 2, 64, value);
}

}  // namespace

// ---- the weights file ---------------------------------------------------------------------------

TEST_CASE("TileNet::parse reads the file's shape") {
    const TileNet net = parse_tiles(random_tiles(1, sizes(24, 3, 12, 3, 2, 20, true)));
    CHECK(net.hidden() == 24);
    CHECK(net.layers() == 3);
    CHECK(net.dim() == 12);
    CHECK(net.heads() == 3);
    CHECK(net.blocks() == 2);
    CHECK(net.ff() == 20);
    CHECK(net.has_value());
    const TileNet plain = parse_tiles(random_tiles(2, sizes(8, 1, 4, 1, 0, 4, false)));
    CHECK(plain.blocks() == 0);
    CHECK_FALSE(plain.has_value());
}

TEST_CASE("TileNet::parse rejects files that do not fit, saying why") {
    const TileTensors t = random_tiles(1, sizes(8, 2, 8, 2, 1, 16, true));
    const vector<uint8_t> good = tiles_file(t);
    REQUIRE(parse_error(good).empty());

    const auto with = [&](size_t at, uint32_t v) {
        vector<uint8_t> f = good;
        put_u32(f, at, v);
        return parse_error(f);
    };
    CHECK(contains(parse_error({}), "too short"));
    CHECK(contains(parse_error(vector<uint8_t>(good.begin(), good.begin() + 40)), "too short"));
    vector<uint8_t> magic = good;
    magic[5] = 'M';
    CHECK(contains(parse_error(magic), "CATANTIL"));
    CHECK(contains(with(VERSION_AT, 2), "format version 2"));
    CHECK(contains(with(VERSION_AT, 0), "format version 0"));
    CHECK(contains(with(ENCODE_AT, ENCODE_VERSION + 1), "encode version"));
    CHECK(contains(with(OBS_AT, OBS_SIZE + 1), "OBS_SIZE"));
    CHECK(contains(with(MASK_AT, MASK_SIZE - 1), "MASK_SIZE"));
    CHECK(contains(with(HIDDEN_AT, 0), "hidden must be"));
    CHECK(contains(with(HIDDEN_AT, MLP_MAX_HIDDEN + 1), "hidden must be"));
    CHECK(contains(with(LAYERS_AT, 0), "layers must be"));
    CHECK(contains(with(VALUE_AT, 2), "has_value"));
    CHECK(contains(with(DIM_AT, 0), "dim must be"));
    CHECK(contains(with(DIM_AT, TILES_MAX_DIM + 1), "dim must be"));
    CHECK(contains(with(HEADS_AT, 0), "heads must divide"));
    CHECK(contains(with(HEADS_AT, 3), "heads must divide"));
    CHECK(contains(with(HEADS_AT, 16), "heads must divide"));
    CHECK(contains(with(BLOCKS_AT, TILES_MAX_BLOCKS + 1), "blocks must be"));
    CHECK(contains(with(FF_AT, 0), "ff must be"));
    // A header that does not match the tensors that follow: the length is wrong.
    CHECK(contains(with(HIDDEN_AT, 9), "bytes"));
    CHECK(contains(with(LAYERS_AT, 1), "bytes"));
    CHECK(contains(with(VALUE_AT, 0), "bytes"));
    CHECK(contains(with(DIM_AT, 4), "bytes"));
    // Another head split of the same weights is a file of the same length, and a valid one.
    CHECK(with(HEADS_AT, 4).empty());
    CHECK(contains(with(BLOCKS_AT, 2), "bytes"));
    CHECK(contains(with(FF_AT, 15), "bytes"));
    vector<uint8_t> shorter(good.begin(), good.end() - 4);
    CHECK(contains(parse_error(shorter), "bytes"));
    vector<uint8_t> longer = good;
    longer.push_back(0);
    CHECK(contains(parse_error(longer), "bytes"));

    for (const float bad : {NAN, INFINITY, -INFINITY}) {
        TileTensors u = t;
        u.block[0].qkv_w[5] = bad;
        CHECK(contains(parse_error(tiles_file(u)), "not finite"));
        u = t;
        u.position[100] = bad;
        CHECK(contains(parse_error(tiles_file(u)), "not finite"));
        u = t;
        u.value_b = bad;
        CHECK(contains(parse_error(tiles_file(u)), "not finite"));
    }
}

TEST_CASE("an MLP file is not a tiles file, and the other way round") {
    const vector<uint8_t> mlp = weights_file(random_tensors(1, 8, 1, false));
    CHECK(contains(parse_error(mlp), "CATANTIL"));
    const vector<uint8_t> tiles = tiles_file(random_tiles(1, TileSizes{}));
    try {
        Mlp::parse(tiles.data(), tiles.size());
        FAIL("an MLP parsed a tiles file");
    } catch (const invalid_argument& e) {
        CHECK(contains(e.what(), "CATANMLP"));
    }
}

// ---- the board map ------------------------------------------------------------------------------

TEST_CASE("the board map is the mean of each entry's tiles, from the topology") {
    const vector<float> map = TileNet::board_map();
    const vector<vector<double>> want = reference_board_map();
    REQUIRE(map.size() == static_cast<size_t>(TILE_TOKENS) * BOARD_SCORES * MASK_SIZE);
    for (int k = 0; k < TILE_TOKENS * BOARD_SCORES; ++k) {
        for (int j = 0; j < MASK_SIZE; ++j) {
            REQUIRE(map[static_cast<size_t>(k) * MASK_SIZE + j] == static_cast<float>(want[k][j]));
        }
    }
    // Every board entry's column sums to 1 (a mean); the other entries get nothing.
    for (int j = 0; j < MASK_SIZE; ++j) {
        double sum = 0;
        int nonzero = 0;
        for (int k = 0; k < TILE_TOKENS * BOARD_SCORES; ++k) {
            sum += map[static_cast<size_t>(k) * MASK_SIZE + j];
            nonzero += map[static_cast<size_t>(k) * MASK_SIZE + j] != 0;
        }
        INFO("entry " << j);
        if (j >= MASK_SETTLEMENT && j < MASK_TILE + NUM_HEXES) {
            CHECK(fabs(sum - 1) < 1e-6);
            CHECK(nonzero >= 1);
            CHECK(nonzero <= (j >= MASK_EDGE ? 2 : 3));
            if (j >= MASK_TILE) CHECK(nonzero == 1);
        } else {
            CHECK(nonzero == 0);
        }
    }
}

TEST_CASE("board logits worked out by hand: each tile's scores averaged onto its corners") {
    // Every weight of the board head 0 and its bias score k = k: every tile gives corner c the
    // settlement score c, the city score 6 + c, side s the road score 12 + s, itself 18. The
    // head is all 0, so the logits are the board logits alone: a vertex's settlement logit is
    // the mean of its corner numbers in the 1 to 3 tiles around it.
    TileTensors t = random_tiles(3, sizes(8, 1, 8, 2, 1, 8, false));
    fill(t.board_w.begin(), t.board_w.end(), 0.0f);
    for (int k = 0; k < BOARD_SCORES; ++k) t.board_b[k] = static_cast<float>(k);
    fill(t.head_w.begin(), t.head_w.end(), 0.0f);
    fill(t.head_b.begin(), t.head_b.end(), 0.0f);
    const TileNet net = parse_tiles(t);
    const Topology& topo = topology();
    vector<double> settle(NUM_VERTICES), city(NUM_VERTICES), road(NUM_EDGES);
    vector<int> at_vertex(NUM_VERTICES), at_edge(NUM_EDGES);
    for (int h = 0; h < NUM_HEXES; ++h) {
        for (int c = 0; c < 6; ++c) {
            settle[topo.hex_vertices[h][c]] += c;
            city[topo.hex_vertices[h][c]] += 6 + c;
            ++at_vertex[topo.hex_vertices[h][c]];
            road[topo.hex_edges[h][c]] += 12 + c;
            ++at_edge[topo.hex_edges[h][c]];
        }
    }
    Network::Scratch scratch;
    float logits[MASK_SIZE];
    net.forward(some_positions()[3].obs.data(), logits, nullptr, scratch);
    for (int v = 0; v < NUM_VERTICES; ++v) {
        CHECK(fabs(logits[MASK_SETTLEMENT + v] - settle[v] / at_vertex[v]) < 1e-6);
        CHECK(fabs(logits[MASK_CITY + v] - city[v] / at_vertex[v]) < 1e-6);
    }
    for (int e = 0; e < NUM_EDGES; ++e)
        CHECK(fabs(logits[MASK_EDGE + e] - road[e] / at_edge[e]) < 1e-6);
    for (int h = 0; h < NUM_HEXES; ++h) CHECK(logits[MASK_TILE + h] == 18.0f);
    for (int j = 0; j < MASK_SETTLEMENT; ++j) CHECK(logits[j] == 0.0f);
    for (int j = MASK_DEVCARD; j < MASK_SIZE; ++j) CHECK(logits[j] == 0.0f);
}

// ---- the forward pass ---------------------------------------------------------------------------

TEST_CASE("TileNet::forward matches the double-precision reference on real observations") {
    // The default sizes; small ones; head widths of 4 and 5 and widths that are no multiple of
    // the kernels' 16-wide blocks; no blocks at all; several trunk layers.
    struct Case {
        const char* name;
        TileSizes s;
    };
    const Case cases[] = {
        {"default", default_sizes(true)},
        {"small", sizes(32, 1, 8, 2, 1, 16, false)},
        {"odd", sizes(70, 3, 20, 4, 2, 24, true)},
        {"wide heads", sizes(40, 2, 48, 3, 1, 96, true)},
        {"no blocks", sizes(16, 1, 6, 1, 0, 4, false)},
    };
    for (const Case& c : cases) {
        INFO(c.name);
        const TileTensors t = random_tiles(7, c.s, 1.5f);
        const TileNet net = parse_tiles(t);
        Network::Scratch scratch;
        float logits[MASK_SIZE];
        float value = 0;
        vector<Observation> inputs;
        for (const Position& p : some_positions()) inputs.push_back(p.obs);
        Observation zeros{};
        inputs.push_back(zeros);
        double worst = 0;
        for (const Observation& obs : inputs) {
            net.forward(obs.data(), logits, c.s.has_value ? &value : nullptr, scratch);
            const vector<double> want = reference_tiles_forward(t, obs.data());
            for (int j = 0; j < MASK_SIZE; ++j) {
                REQUIRE(std::isfinite(logits[j]));
                worst = max(worst, fabs(logits[j] - want[j]) / (1 + fabs(want[j])));
            }
            if (c.s.has_value) {
                worst = max(worst, fabs(value - want[MASK_SIZE]) / (1 + fabs(want[MASK_SIZE])));
            }
        }
        // float32 sums through LayerNorms, attention and the trunk: a few 1e-6 off the exact
        // value (as torch is).
        CHECK(worst < 2e-5);
    }
}

TEST_CASE("TileNet::forward is a pure function of the weights and the observation") {
    const TileTensors t = random_tiles(4, sizes(33, 2, 16, 4, 2, 40, true));
    const TileNet net = parse_tiles(t);
    const TileNet again = parse_tiles(t);
    Network::Scratch shared, fresh;
    // Warm the shared scratch with bigger nets of both kinds first: leftovers must not leak.
    const TileNet big = parse_tiles(random_tiles(5, default_sizes(true)));
    const Mlp mlp = parse_tensors(random_tensors(5, 100, 2, false));
    float tmp[MASK_SIZE];
    float v = 0;
    big.forward(some_positions()[0].obs.data(), tmp, &v, shared);
    mlp.forward(some_positions()[1].obs.data(), tmp, nullptr, shared);
    for (const Position& p : some_positions()) {
        float x[MASK_SIZE], y[MASK_SIZE];
        float vx = 0, vy = 0;
        net.forward(p.obs.data(), x, &vx, shared);
        again.forward(p.obs.data(), y, &vy, fresh);
        REQUIRE(memcmp(x, y, sizeof x) == 0);
        REQUIRE(memcmp(&vx, &vy, sizeof vx) == 0);
        // Through the interface, the same numbers.
        const Network& base = net;
        base.forward(p.obs.data(), y, nullptr, fresh);
        REQUIRE(memcmp(x, y, sizeof x) == 0);
    }
    const TileNet no_value = parse_tiles(random_tiles(6, sizes(8, 1, 8, 2, 1, 8, false)));
    CHECK_THROWS_AS(no_value.forward(some_positions()[0].obs.data(), tmp, &v, shared), logic_error);
}

TEST_CASE("TileNet::forward gives the same numbers on any number of threads") {
    const TileTensors t = random_tiles(8, default_sizes(true), 2.0f);
    const TileNet net = parse_tiles(t);
    const vector<Position>& ps = some_positions();
    const auto run = [&](size_t from, size_t step, vector<float>& out) {
        Network::Scratch scratch;
        for (size_t i = from; i < ps.size(); i += step) {
            net.forward(ps[i].obs.data(), out.data() + i * (MASK_SIZE + 1),
                        &out[i * (MASK_SIZE + 1) + MASK_SIZE], scratch);
        }
    };
    vector<float> one(ps.size() * (MASK_SIZE + 1));
    run(0, 1, one);
    for (const size_t threads : {2, 5}) {
        vector<float> many(one.size());
        vector<thread> pool;
        for (size_t k = 0; k < threads; ++k) pool.emplace_back(run, k, threads, ref(many));
        for (thread& th : pool) th.join();
        INFO(threads << " threads");
        REQUIRE(memcmp(one.data(), many.data(), one.size() * sizeof(float)) == 0);
    }
}

// ---- sampling from it ---------------------------------------------------------------------------

TEST_CASE("sample_move on a tiles net's logits picks legal moves, with move_log_prob's") {
    const TileNet net = parse_tiles(random_tiles(11, sizes(32, 2, 16, 2, 2, 32, false), 4.0f));
    Network::Scratch scratch;
    uint64_t n = 0;
    for (const Position& p : some_positions()) {
        float logits[MASK_SIZE];
        net.forward(p.obs.data(), logits, nullptr, scratch);
        double total = 0;
        for (int i = 0; i < count_legal(p.decision.mask, p.decision.phase); ++i) {
            const Action a = nth_legal(p.decision.mask, p.decision.phase, i);
            total += exp(move_log_prob(logits, p.mask.data(), p.phase, idx(a.type), a.arg));
        }
        REQUIRE(fabs(total - 1) < 1e-9);
        for (int k = 0; k < 4; ++k, ++n) {
            const SampledMove m =
                sample_move(logits, p.mask.data(), p.phase, unit_interval(random_u64(2, n, 0)),
                            unit_interval(random_u64(2, n, 1)));
            const Action a{static_cast<ActionType>(m.type), m.arg};
            REQUIRE(is_legal(p.decision.mask, p.decision.phase, a));
            REQUIRE(m.log_prob == static_cast<float>(move_log_prob(logits, p.mask.data(), p.phase,
                                                                   m.type, m.arg)));
        }
    }
}
