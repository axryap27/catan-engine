// Tests for graph_encode.h (the board-graph encoder) and mask_layout.h.
//
// Random dcog1v1 games (greedy and random moves mixed, so boards get developed) check, at every
// decision: the belief claim the encoder rests on (the opponent's hand is exactly known), every
// float finite and in range, one-hot groups, and the harder features against slow references
// that share no code with the encoder (the engine's own masks and moves, support/reference's
// exhaustive road length, a Bellman-Ford distance, a full multivariate-hypergeometric
// enumeration). Hidden information: resampling what the observer cannot see leaves the features
// bit for bit unchanged. Symmetry: the board's 12 rotations and reflections permute corners,
// edges and tiles and leave the global block unchanged. A golden hash pins whole games.
//
//   CATAN_GRAPH_GAMES=n            games per random-game suite (default 24)
//   CATAN_GRAPH_GOLDEN_PRINT=1     print fresh golden hashes (after a deliberate change, which
//                                  also bumps GRAPH_FEATURE_VERSION)

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "catan/belief.h"
#include "catan/board.h"
#include "catan/chance.h"
#include "catan/encode.h"
#include "catan/graph_encode.h"
#include "catan/mask_layout.h"
#include "catan/policy.h"
#include "catan/rng.h"
#include "catan/rules.h"
#include "catan/topology.h"
#include "support/fixtures.h"
#include "support/reference.h"

using namespace std;
using namespace catan;
using namespace catan::test;

namespace {

using Features = vector<float>;

int env_int(const char* name, int fallback) {
    const char* v = getenv(name);
    return v ? atoi(v) : fallback;
}

Features encode_of(const Board& board, const GameState& s, const BeliefState& b, uint8_t o) {
    Features f(GRAPH_INPUT_SIZE, numeric_limits<float>::quiet_NaN());
    encode_graph(board, s, b, o, f.data());
    return f;
}

float corner(const Features& f, int v, int k) {
    return f[GRAPH_CORNERS_AT + v * GRAPH_CORNER_FEATURES + k];
}
float edge(const Features& f, int e, int k) { return f[GRAPH_EDGES_AT + e * GRAPH_EDGE_FEATURES + k]; }
float tile(const Features& f, int h, int k) { return f[GRAPH_TILES_AT + h * GRAPH_TILE_FEATURES + k]; }
float glob(const Features& f, int k) { return f[GRAPH_GLOBAL_AT + k]; }

// Plays a dcog1v1 game, calling at(state, belief, decision) before every decision. Moves: the
// greedy bot most of the time, a uniformly random legal move otherwise.
template <class F>
void play_dcog(const Board& board, uint64_t seed, F&& at, double random_share = 0.2) {
    static thread_local unique_ptr<Policy> greedy = make_greedy_policy();
    GameState s = initial_state(board);
    BeliefState b = initial_belief();
    for (;;) {
        const Decision d = next_decision(board, s);
        at(static_cast<const GameState&>(s), static_cast<const BeliefState&>(b), d);
        if (d.kind == DecisionKind::TERMINAL) return;
        EventList ev;
        if (d.kind == DecisionKind::CHANCE) {
            ev = apply_chance(board, s, sample_chance(d.chance, s, seed));
        } else {
            const uint64_t r = random_u64(seed, 1000, s.pub.ply);
            if (static_cast<double>(r % 1000) < 1000 * random_share) {
                ev = apply(board, s, nth_legal(d.mask, d.phase, static_cast<int>((r >> 20) % d.n_legal)));
            } else {
                ev = apply(board, s, greedy->choose(board, s, d, random_u64(seed, 1001, s.pub.ply)));
            }
        }
        observe(b, s.pub, ev);
    }
}

Board dcog_board(uint64_t seed) {
    return seed % 5 == 0 ? standard_board(Variant::DCOG_1V1) : random_board(seed, Variant::DCOG_1V1);
}

// Failure collector: Catch2 per-element checks over millions of floats are too slow and noisy.
struct Failures {
    string msg;
    int count = 0;
    void fail(const string& m) {
        if (count++ < 8) msg += m + "\n";
    }
    bool ok() const { return count == 0; }
};

string where(uint64_t seed, int ply, int o) {
    return "seed " + to_string(seed) + " ply " + to_string(ply) + " observer " + to_string(o);
}

// ---- references -------------------------------------------------------------------------------

// Roads to reach every vertex for player p (seats 0/1), by Bellman-Ford relaxation straight from
// the header's definition.
array<int, NUM_VERTICES> reference_dist(const PublicState& pub, uint8_t p) {
    const Topology& topo = topology();
    const uint8_t q = static_cast<uint8_t>(1 - p);
    array<int, NUM_VERTICES> d;
    d.fill(99);
    for (int v = 0; v < NUM_VERTICES; ++v) {
        const uint8_t own = vertex_owner(pub.vertex[v]);
        bool touches = false;
        for (uint8_t e : topo.vertex_edges[v]) {
            if (e != NONE && edge_set_has(pub.roads[p], e)) touches = true;
        }
        if (own == p || (own == NONE && touches)) d[v] = 0;
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (int e = 0; e < NUM_EDGES; ++e) {
            if (edge_set_has(pub.roads[0], e) || edge_set_has(pub.roads[1], e)) continue;
            for (int k = 0; k < 2; ++k) {
                const int a = topo.edge_vertices[e][k], b = topo.edge_vertices[e][1 - k];
                if (vertex_owner(pub.vertex[b]) == q) continue;
                if (d[a] + 1 < d[b]) {
                    d[b] = d[a] + 1;
                    changed = true;
                }
            }
        }
    }
    return d;
}

bool distance_open(const PublicState& pub, int v) {
    if (vertex_occupied(pub.vertex[v])) return false;
    for (uint8_t w : topology().vertex_vertices[v]) {
        if (w != NONE && vertex_occupied(pub.vertex[w])) return false;
    }
    return true;
}

// The engine's legal roads and settlements for p in MAIN with the cards and pieces to build.
pair<EdgeSet, VertexSet> engine_buildable(const Board& board, GameState s, uint8_t p) {
    set_main(s, p);
    s.hid.hands[p] = {1, 1, 1, 1, 0};
    s.pub.hand_size[p] = 4;
    s.pub.pieces_left[p][PIECE_ROAD] = 1;
    s.pub.pieces_left[p][PIECE_SETTLEMENT] = 1;
    const Decision d = next_decision(board, s);
    return {d.mask.edge, d.mask.settlement};
}

// E[op's dev cards per type] by full enumeration of op's possible holdings c (sum c = h, c[d] <=
// pool[d]) weighted by prod C(pool[d], c[d]), with c[VP] <= cap.
array<double, NUM_DEV> reference_dev_expectation(const array<int, NUM_DEV>& pool, int h, int cap,
                                                 double* p_vp_card) {
    const auto binom = [](int n, int k) {
        if (k < 0 || k > n) return 0.0;
        double r = 1;
        for (int i = 1; i <= k; ++i) r = r * (n - k + i) / i;
        return r;
    };
    array<double, NUM_DEV> e{};
    double total = 0, vp_any = 0;
    array<int, NUM_DEV> c{};
    for (c[0] = 0; c[0] <= pool[0]; ++c[0])
        for (c[1] = 0; c[1] <= pool[1]; ++c[1])
            for (c[2] = 0; c[2] <= pool[2]; ++c[2])
                for (c[3] = 0; c[3] <= pool[3]; ++c[3]) {
                    c[4] = h - c[0] - c[1] - c[2] - c[3];
                    if (c[4] < 0 || c[4] > pool[4] || c[1] > cap) continue;
                    double w = 1;
                    for (int d = 0; d < NUM_DEV; ++d) w *= binom(pool[d], c[d]);
                    total += w;
                    if (c[1] > 0) vp_any += w;
                    for (int d = 0; d < NUM_DEV; ++d) e[d] += w * c[d];
                }
    for (double& x : e) x = total > 0 ? x / total : 0;
    *p_vp_card = total > 0 ? vp_any / total : 0;
    return e;
}

bool close(double a, double b, double tol = 2e-6) { return fabs(a - b) <= tol * (1 + fabs(b)); }

// ---- symmetry -------------------------------------------------------------------------------

struct Symmetry {
    array<uint8_t, NUM_HEXES> hex;
    array<uint8_t, NUM_VERTICES> vertex;
    array<uint8_t, NUM_EDGES> edge;
};

int hex_at(int q, int r) {
    const Topology& topo = topology();
    for (int h = 0; h < NUM_HEXES; ++h) {
        if (topo.hex_coord[h].q == q && topo.hex_coord[h].r == r) return h;
    }
    return -1;
}

// The symmetry with hex map `hex_map` whose corner map is one of the 12 dihedral maps of a
// hexagon's corners that makes the vertex map well defined; edges follow from vertices.
Symmetry make_symmetry(int (*hex_map)(int q, int r, int k), int k) {
    const Topology& topo = topology();
    for (int flip = 0; flip < 2; ++flip) {
        for (int shift = 0; shift < 6; ++shift) {
            Symmetry s{};
            s.vertex.fill(NONE);
            bool ok = true;
            for (int h = 0; h < NUM_HEXES && ok; ++h) {
                const int t = hex_map(topo.hex_coord[h].q, topo.hex_coord[h].r, k);
                if (t < 0) return s;
                s.hex[h] = static_cast<uint8_t>(t);
                for (int i = 0; i < 6; ++i) {
                    const int j = ((flip ? 6 - i : i) + shift) % 6;
                    const uint8_t from = topo.hex_vertices[h][i], to = topo.hex_vertices[t][j];
                    if (s.vertex[from] == NONE) {
                        s.vertex[from] = to;
                    } else if (s.vertex[from] != to) {
                        ok = false;
                    }
                }
            }
            if (!ok) continue;
            for (int e = 0; e < NUM_EDGES && ok; ++e) {
                const uint8_t a = s.vertex[topo.edge_vertices[e][0]];
                const uint8_t b = s.vertex[topo.edge_vertices[e][1]];
                s.edge[e] = edge_between(a, b);
                ok = s.edge[e] != NONE;
            }
            if (ok) return s;
        }
    }
    FAIL("no consistent corner map");
    return {};
}

// k rotations by 60 degrees (cube (q, r, s) -> (-r, -s, -q)), then a mirror if k >= 6.
int dihedral(int q, int r, int k) {
    if (k >= 6) {
        q = -q - r;  // mirror about the vertical axis: x = 2q + r -> -x, y = 3r kept
        k -= 6;
    }
    for (int i = 0; i < k; ++i) {
        const int s = -q - r;
        const int nq = -r, nr = -s;
        q = nq;
        r = nr;
    }
    return hex_at(q, r);
}

const vector<Symmetry>& symmetries() {
    static const vector<Symmetry> all = [] {
        vector<Symmetry> out;
        for (int k = 0; k < 12; ++k) out.push_back(make_symmetry(dihedral, k));
        return out;
    }();
    return all;
}

Board apply_symmetry(const Board& b, const Symmetry& sym) {
    Board out = b;
    for (int h = 0; h < NUM_HEXES; ++h) {
        out.hex_type[sym.hex[h]] = b.hex_type[h];
        out.token[sym.hex[h]] = b.token[h];
    }
    out.desert_hex = sym.hex[b.desert_hex];
    for (int i = 0; i < NUM_PORTS; ++i) {
        const PortSlot& p = b.ports[i];
        const uint8_t a = sym.vertex[p.v0], c = sym.vertex[p.v1];
        out.ports[i] = {sym.edge[p.edge], min(a, c), max(a, c), sym.hex[p.hex]};
    }
    for (int v = 0; v < NUM_VERTICES; ++v) out.vertex_port[sym.vertex[v]] = b.vertex_port[v];
    for (auto& hexes : out.hexes_for_roll) hexes.fill(NONE);
    for (int h = 0; h < NUM_HEXES; ++h) {
        if (out.token[h] == 0) continue;
        auto& hexes = out.hexes_for_roll[out.token[h]];
        hexes[hexes[0] == NONE ? 0 : 1] = static_cast<uint8_t>(h);
    }
    return out;
}

GameState apply_symmetry(const GameState& s, const Symmetry& sym) {
    GameState out = s;
    for (int v = 0; v < NUM_VERTICES; ++v) out.pub.vertex[sym.vertex[v]] = s.pub.vertex[v];
    for (int p = 0; p < NUM_PLAYERS; ++p) {
        out.pub.roads[p] = {};
        for (int e = 0; e < NUM_EDGES; ++e) {
            if (edge_set_has(s.pub.roads[p], e)) edge_set_add(out.pub.roads[p], sym.edge[e]);
        }
    }
    out.pub.robber_hex = sym.hex[s.pub.robber_hex];
    return out;
}

}  // namespace

// ---- layout ---------------------------------------------------------------------------------

TEST_CASE("graph layout: groups tile each row exactly once", "[graph][layout]") {
    const auto check = [](const GraphFeatureGroup* groups, size_t n, int width) {
        vector<int> hits(width, 0);
        for (size_t i = 0; i < n; ++i) {
            for (int k = 0; k < groups[i].width; ++k) ++hits.at(groups[i].offset + k);
        }
        for (int k = 0; k < width; ++k) {
            INFO("entry " << k);
            CHECK(hits[k] == 1);
        }
    };
    check(GRAPH_CORNER_GROUPS, size(GRAPH_CORNER_GROUPS), GRAPH_CORNER_FEATURES);
    check(GRAPH_EDGE_GROUPS, size(GRAPH_EDGE_GROUPS), GRAPH_EDGE_FEATURES);
    check(GRAPH_TILE_GROUPS, size(GRAPH_TILE_GROUPS), GRAPH_TILE_FEATURES);
    check(GRAPH_GLOBAL_GROUPS, size(GRAPH_GLOBAL_GROUPS), GRAPH_GLOBAL_FEATURES);
    STATIC_CHECK(GRAPH_INPUT_SIZE == 54 * GRAPH_CORNER_FEATURES + 72 * GRAPH_EDGE_FEATURES +
                                         19 * GRAPH_TILE_FEATURES + GRAPH_GLOBAL_FEATURES);
}

TEST_CASE("graph encoder: 2-player games only", "[graph]") {
    const Board standard = standard_board();
    const GameState s = initial_state(standard);
    float out[GRAPH_INPUT_SIZE];
    CHECK_THROWS_AS(encode_graph(standard, s, initial_belief(), 0, out), invalid_argument);
    const Board dcog = standard_board(Variant::DCOG_1V1);
    CHECK_THROWS_AS(encode_graph(dcog, initial_state(dcog), initial_belief(), 2, out),
                    invalid_argument);
    CHECK_NOTHROW(encode_graph(dcog, initial_state(dcog), initial_belief(), 1, out));
}

// ---- hand-built position --------------------------------------------------------------------

TEST_CASE("graph encoder: a hand-built position", "[graph]") {
    const Board board = standard_board(Variant::DCOG_1V1);
    GameState s = initial_state(board);
    // Finish setup by hand: seat 0 (me) settles 0 with road 0-3, seat 1 at 40.
    s.pub.phase = Phase::MAIN;
    s.pub.setup_step = static_cast<uint8_t>(setup_steps(2));
    place_settlement(s, 0, 0);
    place_road(s, 0, edge_between(0, 3));
    place_road(s, 0, edge_between(3, 7));
    place_settlement(s, 1, 40);
    place_city(s, 1, 40);
    refresh_awards(s);
    set_main(s, 0);
    give(s, 0, Resource::BRICK, 2);
    give(s, 1, Resource::ORE, 3);
    BeliefState b = initial_belief();
    for (int o = 0; o < 2; ++o) {
        for (int t = 0; t < 2; ++t) b.hand[o][t] = {s.hid.hands[t], 0};
    }
    const Features me = encode_of(board, s, b, 0);
    const Features op = encode_of(board, s, b, 1);

    CHECK(corner(me, 0, GC_BUILDING + 0) == 1);   // my settlement
    CHECK(corner(op, 0, GC_BUILDING + 2) == 1);   // op's settlement, from seat 1
    CHECK(corner(me, 40, GC_BUILDING + 3) == 1);  // op's city
    CHECK(corner(op, 40, GC_BUILDING + 1) == 1);
    REQUIRE(edge_between(0, 3) != NONE);
    REQUIRE(edge_between(3, 7) != NONE);
    CHECK(corner(me, 7, GC_ROAD) == 1);
    CHECK(corner(me, 7, GC_DIST_ME + 0) == 1);
    CHECK(corner(me, 7, GC_SETTLE_OK) == 1);      // open, at my road's end
    CHECK(corner(me, 3, GC_SETTLE_OK) == 0);      // next to my settlement
    CHECK(edge(me, edge_between(0, 3), GE_ROAD) == 1);
    CHECK(edge(op, edge_between(0, 3), GE_ROAD + 1) == 1);
    CHECK(glob(me, GG_HAND_ME + idx(Resource::BRICK)) == 0.2f);
    CHECK(glob(me, GG_HAND_OP + idx(Resource::ORE)) == 0.3f);
    CHECK(glob(op, GG_HAND_ME + idx(Resource::ORE)) == 0.3f);
    CHECK(glob(me, GG_MY_TURN) == 1);
    CHECK(glob(op, GG_MY_TURN) == 0);
    CHECK(glob(me, GG_FIRST) == 1);
    CHECK(glob(me, GG_PHASE + static_cast<int>(Phase::MAIN)) == 1);
    CHECK(glob(me, GG_ROAD_LEN) == 2 / 15.0f);
    CHECK(glob(me, GG_VP + 1) == 1 / 15.0f);
    CHECK(glob(me, GG_VP + 2) == 2 / 15.0f);
    // A road on from 7 lengthens my road by one.
    const Topology& topo = topology();
    int gains = 0, free_edges = 0;
    for (uint8_t e : topo.vertex_edges[7]) {
        if (e == NONE || edge_set_has(s.pub.roads[0], e)) continue;
        CHECK(edge(me, e, GE_BUILDABLE) == 1);
        CHECK(edge(me, e, GE_GAIN) == 0.2f);
        ++gains;
    }
    for (uint8_t e : topo.vertex_edges[7]) free_edges += e != NONE && !edge_set_has(s.pub.roads[0], e);
    CHECK(gains == free_edges);
    CHECK(gains > 0);
    // Every tile around op's city: level 2 for op.
    for (uint8_t h : topo.vertex_hexes[40]) {
        if (h != NONE) CHECK(tile(me, h, GT_LEVEL + 1) == 0.5f);
    }
}

TEST_CASE("graph encoder: vp_gain", "[graph]") {
    const Board board = standard_board(Variant::DCOG_1V1);
    GameState s = initial_state(board);
    s.pub.phase = Phase::MAIN;
    s.pub.setup_step = static_cast<uint8_t>(setup_steps(2));
    place_settlement(s, 0, 0);
    place_road(s, 0, edge_between(0, 3));
    place_settlement(s, 1, 40);
    refresh_awards(s);
    set_main(s, 0);
    const auto gain = [&](const GameState& at, BeliefState b, uint8_t o, int k) {
        for (int i = 0; i < 2; ++i) {
            for (int t = 0; t < 2; ++t) b.hand[i][t] = {at.hid.hands[t], 0};
        }
        return glob(encode_of(board, at, b, o), k) * 5;
    };
    const BeliefState none = initial_belief();
    const auto hand = [&](GameState at, uint8_t p, array<uint8_t, NUM_RES> cards) {
        for (int r = 0; r < NUM_RES; ++r) {
            at.pub.bank[r] = static_cast<uint8_t>(at.pub.bank[r] - cards[r]);
            at.pub.hand_size[p] = static_cast<uint8_t>(at.pub.hand_size[p] + cards[r]);
        }
        at.hid.hands[p] = cards;
        return at;
    };
    const auto sum = [](const array<uint8_t, NUM_RES>& a, const array<uint8_t, NUM_RES>& b) {
        array<uint8_t, NUM_RES> out = a;
        for (int r = 0; r < NUM_RES; ++r) out[r] = static_cast<uint8_t>(out[r] + b[r]);
        return out;
    };
    CHECK(gain(s, none, 0, GG_VP_GAIN_ME) == 0);
    // A city; the same hand seen as the opponent's (hands are common knowledge here).
    const GameState city = hand(s, 0, CITY_COST);
    CHECK(close(gain(city, none, 0, GG_VP_GAIN_ME), 1));
    CHECK(close(gain(city, none, 1, GG_VP_GAIN_OP), 1));
    CHECK(gain(city, none, 1, GG_VP_GAIN_ME) == 0);
    // Vertex 3 is next to my settlement: a new one needs a road first, so the cards of a
    // settlement alone gain nothing.
    CHECK(gain(hand(s, 0, SETTLEMENT_COST), none, 0, GG_VP_GAIN_ME) == 0);
    const array<uint8_t, NUM_RES> spot = sum(SETTLEMENT_COST, ROAD_COST);
    CHECK(close(gain(hand(s, 0, spot), none, 0, GG_VP_GAIN_ME), 1));
    // Together with a city.
    CHECK(close(gain(hand(s, 0, sum(spot, CITY_COST)), none, 0, GG_VP_GAIN_ME), 2));
    // One city only: one settlement on the board.
    CHECK(close(gain(hand(s, 0, sum(CITY_COST, CITY_COST)), none, 0, GG_VP_GAIN_ME), 1));
    // Bank trades at 4:1, but not of a resource received from the bank this turn.
    array<uint8_t, NUM_RES> trade{};
    trade[idx(Resource::ORE)] = 3;
    trade[idx(Resource::GRAIN)] = 1;
    trade[idx(Resource::LUMBER)] = 4;
    GameState t = hand(s, 0, trade);
    CHECK(close(gain(t, none, 0, GG_VP_GAIN_ME), 1));
    t.pub.traded_for = 1u << idx(Resource::LUMBER);
    CHECK(gain(t, none, 0, GG_VP_GAIN_ME) == 0);
    CHECK(gain(t, none, 1, GG_VP_GAIN_OP) == 0);

    // Largest army: two knights played, a third in hand.
    constexpr int K = idx(DevCard::KNIGHT);
    GameState a = s;
    BeliefState b = none;
    a.pub.knights_played[0] = 2;
    b.dev_played[K] = b.dev_played_by[0][K] = 2;
    a.hid.dev_held[0][K] = 1;
    a.pub.dev_count[0] = 1;
    a.hid.dev_deck[K] = static_cast<uint8_t>(a.hid.dev_deck[K] - 3);
    a.pub.dev_deck_remaining = static_cast<uint8_t>(a.pub.dev_deck_remaining - 3);
    CHECK(close(gain(a, b, 0, GG_VP_GAIN_ME), 2));
    // The opponent only knows the odds: one card out of 12 knights and 11 others.
    CHECK(close(gain(a, b, 1, GG_VP_GAIN_OP), 2 * 12 / 23.0));
    GameState used = a;
    used.pub.played_dev_this_turn = 1;
    CHECK(gain(used, b, 0, GG_VP_GAIN_ME) == 0);
    CHECK(gain(used, b, 1, GG_VP_GAIN_OP) == 0);
    GameState fresh = a;  // bought this turn: not playable yet
    fresh.hid.dev_bought_this_turn[K] = 1;
    CHECK(gain(fresh, b, 0, GG_VP_GAIN_ME) == 0);

    // Longest road: a fifth road in a row takes it.
    GameState r = s;
    clear_board(r);
    const Topology& topo = topology();
    // Four roads along the first coastline path found from vertex 0.
    vector<int> path = {0};
    for (int n = 0; n < 4; ++n) {
        for (uint8_t w : topo.vertex_vertices[path.back()]) {
            if (w == NONE || ranges::find(path, w) != path.end()) continue;
            place_road(r, 0, edge_between(static_cast<uint8_t>(path.back()), w));
            path.push_back(w);
            break;
        }
    }
    refresh_awards(r);
    REQUIRE(r.pub.road_len[0] == 4);
    CHECK(close(gain(hand(r, 0, ROAD_COST), none, 0, GG_VP_GAIN_ME), 2));
    r.pub.road_len[1] = 0;
    CHECK(gain(r, none, 0, GG_VP_GAIN_ME) == 0);  // no cards for the road
}

// ---- random games: contract, references, leaks ----------------------------------------------

TEST_CASE("graph encoder: random dcog games against the references", "[graph][random]") {
    const int games = env_int("CATAN_GRAPH_GAMES", 24);
    Failures f;
    int64_t points = 0, gains_checked = 0, cuts = 0, plays = 0, gains_seen = 0;
    for (int gi = 0; gi < games && f.ok(); ++gi) {
        const uint64_t seed = 5000 + static_cast<uint64_t>(gi);
        const Board board = dcog_board(seed);
        // Dev cards played, from the cards that leave each hand.
        array<array<int, NUM_DEV>, 2> played{};
        array<array<uint8_t, NUM_DEV>, 2> held{};
        play_dcog(board, seed, [&](const GameState& s, const BeliefState& b, const Decision& d) {
            if (!f.ok()) return;
            for (int p = 0; p < 2; ++p) {
                for (int c = 0; c < NUM_DEV; ++c) {
                    played[p][c] += max(0, held[p][c] - s.hid.dev_held[p][c]);
                }
                held[p] = s.hid.dev_held[p];
            }
            // The claim the opponent-hand feature rests on.
            for (int o = 0; o < 2; ++o) {
                for (int t = 0; t < 2; ++t) {
                    const HandBelief& hb = b.hand[o][t];
                    bool exact = hb.unknown == 0;
                    for (int r = 0; r < NUM_RES; ++r) exact = exact && hb.known[r] == s.hid.hands[t][r];
                    if (!exact) f.fail("belief not exact " + where(seed, s.pub.ply, o));
                }
            }
            if (d.kind != DecisionKind::PLAYER) return;
            ++points;
            const PublicState& pub = s.pub;
            for (uint8_t o = 0; o < 2; ++o) {
                const string at = where(seed, pub.ply, o);
                const Features x = encode_of(board, s, b, o);
                const uint8_t me = o, op = static_cast<uint8_t>(1 - o);
                for (int i = 0; i < GRAPH_INPUT_SIZE; ++i) {
                    if (!isfinite(x[i]) || x[i] < 0 || x[i] > 4) {
                        f.fail("value " + to_string(x[i]) + " at " + to_string(i) + " " + at);
                    }
                }
                const auto one_hot = [&](float total, const char* what) {
                    if (total != 1) f.fail(string(what) + " not one-hot " + at);
                };
                // The setup's features are confined to it, and exchange_give to its phase.
                {
                    const bool in_setup = pub.phase == Phase::SETUP;
                    for (int k = 0; k < setup_steps(2); ++k) {
                        if (glob(x, GG_SETUP_STEP + k) != (in_setup && pub.setup_step == k)) {
                            f.fail("setup_step " + at);
                        }
                    }
                    for (int r = 0; r < NUM_RES; ++r) {
                        const bool given = pub.phase == Phase::EXCHANGE_RECV && pub.exchange_give == r;
                        if (glob(x, GG_EXCHANGE_GIVE + r) != given) f.fail("exchange_give " + at);
                    }
                    const uint8_t roller = in_setup ? 0 : next_roller(board, pub);
                    if (glob(x, GG_I_ROLL_NEXT) != (roller == me)) f.fail("i_roll_next " + at);
                    if (in_setup && (glob(x, GG_VP_GAIN_ME) != 0 || glob(x, GG_VP_GAIN_OP) != 0)) {
                        f.fail("vp_gain in setup " + at);
                    }
                }
                for (int k = 0; k < 3; ++k) {
                    const int c = array{idx(DevCard::ROAD_BUILDING), idx(DevCard::YEAR_OF_PLENTY),
                                        idx(DevCard::MONOPOLY)}[k];
                    plays += played[me][c];
                    if (glob(x, GG_PLAYED_ME + k) != played[me][c] / 5.0f ||
                        glob(x, GG_PLAYED_OP + k) != played[op][c] / 5.0f) {
                        f.fail("played " + at);
                    }
                }
                gains_seen += glob(x, GG_VP_GAIN_ME) > 0;
                // Distances, settle_ok and buildable roads against the references and the engine.
                const array<int, NUM_VERTICES> dist[2] = {reference_dist(pub, me),
                                                          reference_dist(pub, op)};
                const bool setup = pub.phase == Phase::SETUP;
                for (int v = 0; v < NUM_VERTICES; ++v) {
                    for (int sd = 0; sd < 2; ++sd) {
                        const int base = sd == 0 ? GC_DIST_ME : GC_DIST_OP;
                        float total = 0;
                        for (int k = 0; k < 5; ++k) total += corner(x, v, base + k);
                        one_hot(total, "dist");
                        if (corner(x, v, base + min(dist[sd][v], 4)) != 1) {
                            f.fail("dist v" + to_string(v) + " " + at);
                        }
                        const bool ok = distance_open(pub, v) && (setup || dist[sd][v] == 0);
                        if (corner(x, v, GC_SETTLE_OK + sd) != ok) {
                            f.fail("settle_ok v" + to_string(v) + " " + at);
                        }
                    }
                    if (corner(x, v, GC_OPEN) != distance_open(pub, v)) f.fail("open " + at);
                }
                if (!setup && pub.phase != Phase::TERMINAL) {
                    for (int sd = 0; sd < 2; ++sd) {
                        const uint8_t p = sd == 0 ? me : op;
                        const auto [roads, settles] = engine_buildable(board, s, p);
                        for (int e = 0; e < NUM_EDGES; ++e) {
                            if (edge(x, e, GE_BUILDABLE + sd) != edge_set_has(roads, e)) {
                                f.fail("buildable e" + to_string(e) + " " + at);
                            }
                        }
                        for (int v = 0; v < NUM_VERTICES; ++v) {
                            if (corner(x, v, GC_SETTLE_OK + sd) != ((settles >> v) & 1)) {
                                f.fail("settle_ok vs engine v" + to_string(v) + " " + at);
                            }
                        }
                    }
                }
                // Longest-road gains and cuts, sampled (exhaustive reference is slow).
                if (random_below(seed, 77, pub.ply * 2 + o, 4) == 0) {
                    for (int sd = 0; sd < 2; ++sd) {
                        const uint8_t p = sd == 0 ? me : op;
                        const int base_len = reference_road_length(pub, p);
                        for (int e = 0; e < NUM_EDGES; ++e) {
                            if (edge(x, e, GE_BUILDABLE + sd) != 1) continue;
                            PublicState with = pub;
                            edge_set_add(with.roads[p], e);
                            const int gain = reference_road_length(with, p) - base_len;
                            ++gains_checked;
                            if (!close(edge(x, e, GE_GAIN + sd), gain / 5.0)) {
                                f.fail("gain e" + to_string(e) + " got " +
                                       to_string(edge(x, e, GE_GAIN + sd) * 5) + " want " +
                                       to_string(gain) + " " + at);
                            }
                        }
                        const uint8_t q = static_cast<uint8_t>(1 - p);
                        const int victim_len = reference_road_length(pub, q);
                        for (int v = 0; v < NUM_VERTICES; ++v) {
                            const float got = corner(x, v, sd == 0 ? GC_CUT_OP : GC_CUT_ME);
                            if (corner(x, v, GC_SETTLE_OK + sd) != 1) {
                                if (got != 0) f.fail("cut where not settle_ok " + at);
                                continue;
                            }
                            PublicState with = pub;
                            with.vertex[v] = make_settlement(p);
                            const int cut = victim_len - reference_road_length(with, q);
                            cuts += cut > 0;
                            if (!close(got, cut / 5.0)) f.fail("cut v" + to_string(v) + " " + at);
                        }
                    }
                }
                // P(next roll pays), by totals.
                const ChanceDist next = dice_distribution(board, pub, next_roller(board, pub));
                for (int v = 0; v < NUM_VERTICES; ++v) {
                    double want = 0;
                    for (int t = 2; t <= 12; ++t) {
                        bool pays = false;
                        for (uint8_t h : topology().vertex_hexes[v]) {
                            pays = pays || (h != NONE && h != pub.robber_hex && board.token[h] == t);
                        }
                        if (pays) want += static_cast<double>(next.weight[t - 2]) / next.total;
                    }
                    if (!close(corner(x, v, GC_PAY_NEXT), want, 1e-5)) f.fail("pay_next " + at);
                }
                // Opponent hand, exact; dev-card expectation by enumeration.
                for (int r = 0; r < NUM_RES; ++r) {
                    if (glob(x, GG_HAND_OP + r) != s.hid.hands[op][r] / 10.0f) f.fail("op hand " + at);
                }
                {
                    array<int, NUM_DEV> pool;
                    for (int dc = 0; dc < NUM_DEV; ++dc) {
                        pool[dc] = DEV_DECK_COUNTS[dc] - s.hid.dev_held[me][dc] - b.dev_played[dc];
                    }
                    int floor_vp = pub.public_vp[op];
                    if (pub.current_player != op) floor_vp = max<int>(floor_vp, b.vp_at_turn_end[op]);
                    const int cap = board.rules.vp_to_win - 1 - floor_vp;
                    double vp_card = 0;
                    const auto e = reference_dev_expectation(pool, pub.dev_count[op], cap, &vp_card);
                    for (int dc = 0; dc < NUM_DEV; ++dc) {
                        if (!close(glob(x, GG_OP_DEV_EXP + dc), e[dc] / 5, 1e-5)) {
                            f.fail("op dev expectation " + to_string(dc) + " " + at);
                        }
                    }
                    if (!close(glob(x, GG_OP_VP_CARD), vp_card, 1e-5)) f.fail("op vp card " + at);
                }
                // One-hot groups and simple facts.
                float phase = 0;
                for (int k = 0; k < 11; ++k) phase += glob(x, GG_PHASE + k);
                one_hot(phase, "phase");
                for (int h = 0; h < NUM_HEXES; ++h) {
                    float t = 0;
                    for (int k = 0; k < 6; ++k) t += tile(x, h, GT_TYPE + k);
                    one_hot(t, "tile type");
                }
                double sum_me = 0, sum_op = 0;
                for (int i = 0; i < 11; ++i) {
                    sum_me += glob(x, GG_ROLL_ME + i);
                    sum_op += glob(x, GG_ROLL_OP + i);
                }
                if (!close(sum_me, 1, 1e-5) || !close(sum_op, 1, 1e-5)) f.fail("roll dists " + at);
                if (glob(x, GG_ROAD_LEN) != pub.road_len[me] / 15.0f) f.fail("road len " + at);
            }
        });
    }
    INFO(f.msg);
    CHECK(f.ok());
    CHECK(points > 1000);
    CHECK(gains_checked > 1000);
    CHECK(cuts > 0);
    CHECK(plays > 0);
    CHECK(gains_seen > 0);
}

TEST_CASE("graph encoder: resampling hidden cards changes nothing", "[graph][leak]") {
    const int games = env_int("CATAN_GRAPH_GAMES", 24);
    Failures f;
    int64_t points = 0, differing = 0;
    for (int gi = 0; gi < games && f.ok(); ++gi) {
        const uint64_t seed = 7000 + static_cast<uint64_t>(gi);
        const Board board = dcog_board(seed);
        play_dcog(board, seed, [&](const GameState& s, const BeliefState& b, const Decision& d) {
            if (!f.ok() || d.kind == DecisionKind::CHANCE) return;
            if (random_below(seed, 78, s.pub.ply, 3) != 0) return;
            for (uint8_t o = 0; o < 2; ++o) {
                const Features base = encode_of(board, s, b, o);
                for (uint64_t k = 0; k < 3; ++k) {
                    const GameState r = resample_hidden(board, s, b, o, random_u64(seed, s.pub.ply, k));
                    ++points;
                    differing += memcmp(&r.hid, &s.hid, sizeof(HiddenState)) != 0;
                    if (encode_of(board, r, b, o) != base) {
                        f.fail("resampled hidden state changes the features " + where(seed, s.pub.ply, o));
                    }
                    const BeliefState rb = resampled_belief(b, r, o);
                    if (encode_of(board, r, rb, o) != base) {
                        f.fail("resampled belief changes the features " + where(seed, s.pub.ply, o));
                    }
                }
            }
        });
    }
    INFO(f.msg);
    CHECK(f.ok());
    CHECK(points > 1000);
    CHECK(differing > points / 4);  // the resampling did move hidden cards (op's devs, the deck)
}

TEST_CASE("graph encoder: board symmetries permute the features", "[graph][symmetry]") {
    // The 12 maps are distinct and preserve adjacency.
    const auto& syms = symmetries();
    REQUIRE(syms.size() == 12);
    const Topology& topo = topology();
    for (size_t i = 0; i < syms.size(); ++i) {
        for (int e = 0; e < NUM_EDGES; ++e) {
            const auto& ends = topo.edge_vertices[e];
            REQUIRE(edge_between(syms[i].vertex[ends[0]], syms[i].vertex[ends[1]]) == syms[i].edge[e]);
        }
        for (size_t j = 0; j < i; ++j) REQUIRE(syms[i].vertex != syms[j].vertex);
    }
    Failures f;
    int points = 0;
    for (uint64_t seed : {11u, 12u, 15u}) {
        const Board board = dcog_board(seed);
        vector<Board> boards;
        for (const Symmetry& sym : syms) boards.push_back(apply_symmetry(board, sym));
        play_dcog(board, seed, [&](const GameState& s, const BeliefState& b, const Decision& d) {
            if (!f.ok() || d.kind != DecisionKind::PLAYER) return;
            if (random_below(seed, 79, s.pub.ply, 8) != 0) return;
            ++points;
            for (uint8_t o = 0; o < 2; ++o) {
                const Features x = encode_of(board, s, b, o);
                for (size_t k = 0; k < syms.size(); ++k) {
                    const Symmetry& sym = syms[k];
                    const Features y = encode_of(boards[k], apply_symmetry(s, sym), b, o);
                    const string at = where(seed, s.pub.ply, o) + " symmetry " + to_string(k);
                    for (int v = 0; v < NUM_VERTICES; ++v) {
                        for (int j = 0; j < GRAPH_CORNER_FEATURES; ++j) {
                            if (!close(corner(y, sym.vertex[v], j), corner(x, v, j))) {
                                f.fail("corner " + to_string(v) + "." + to_string(j) + " " + at);
                            }
                        }
                    }
                    for (int e = 0; e < NUM_EDGES; ++e) {
                        for (int j = 0; j < GRAPH_EDGE_FEATURES; ++j) {
                            if (!close(edge(y, sym.edge[e], j), edge(x, e, j))) {
                                f.fail("edge " + to_string(e) + "." + to_string(j) + " " + at);
                            }
                        }
                    }
                    for (int h = 0; h < NUM_HEXES; ++h) {
                        for (int j = 0; j < GRAPH_TILE_FEATURES; ++j) {
                            if (!close(tile(y, sym.hex[h], j), tile(x, h, j))) {
                                f.fail("tile " + to_string(h) + "." + to_string(j) + " " + at);
                            }
                        }
                    }
                    for (int j = 0; j < GRAPH_GLOBAL_FEATURES; ++j) {
                        if (!close(glob(y, j), glob(x, j))) f.fail("global " + to_string(j) + " " + at);
                    }
                }
            }
        });
    }
    INFO(f.msg);
    CHECK(f.ok());
    CHECK(points > 30);
}

// ---- golden ---------------------------------------------------------------------------------

namespace {

uint64_t fnv(uint64_t h, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001B3ull;
    }
    return h;
}

struct Golden {
    uint64_t seed;
    uint64_t hash;
    uint64_t hash_v1;  // of graph_features_v1: the hash version 1's encoder had
    uint16_t ply;
};

constexpr array<Golden, 2> GRAPH_GOLDENS = {{
    {3, 0xa3b6b2d27ed58ebcull, 0xa65fe469ae8b4679ull, 625},
    {10, 0x7531b39bd3dffa76ull, 0x476898bb931d95e3ull, 542},
}};

}  // namespace

TEST_CASE("golden: graph features of whole dcog games are pinned", "[graph][golden]") {
    STATIC_CHECK(GRAPH_FEATURE_VERSION == 2);  // the hashes below are this version's
    const bool print = getenv("CATAN_GRAPH_GOLDEN_PRINT") != nullptr;
    for (const Golden& g : GRAPH_GOLDENS) {
        const Board board = dcog_board(g.seed);
        uint64_t h = 0xCBF29CE484222325ull, h1 = h;
        uint16_t ply = 0;
        play_dcog(board, g.seed, [&](const GameState& s, const BeliefState& b, const Decision& d) {
            ply = s.pub.ply;
            if (d.kind != DecisionKind::PLAYER) return;
            uint8_t m[GRAPH_MASK_SIZE];
            encode_graph_mask(d, m);
            h = fnv(h, m, sizeof m);
            h1 = fnv(h1, m, sizeof m);
            for (uint8_t o = 0; o < 2; ++o) {
                const Features x = encode_of(board, s, b, o);
                h = fnv(h, x.data(), x.size() * sizeof(float));
                Features v1(GRAPH_V1_INPUT_SIZE, numeric_limits<float>::quiet_NaN());
                graph_features_v1(x.data(), v1.data());
                h1 = fnv(h1, v1.data(), v1.size() * sizeof(float));
            }
        });
        if (print) {
            printf("    {%llu, 0x%016llxull, 0x%016llxull, %u},\n",
                   static_cast<unsigned long long>(g.seed), static_cast<unsigned long long>(h),
                   static_cast<unsigned long long>(h1), ply);
        }
        INFO("seed " << g.seed);
        CHECK(ply == g.ply);
        CHECK(h == g.hash);
        CHECK(h1 == g.hash_v1);
    }
}

// ---- mask layout ----------------------------------------------------------------------------

TEST_CASE("mask layout: the engine's and the 2-player layout", "[graph][mask]") {
    const MaskLayout id;
    CHECK(id.identity());
    CHECK(id.size() == MASK_SIZE);
    vector<pair<string, int>> sections;
    for (const MaskSection& s : GRAPH_MASK_SECTIONS) sections.emplace_back(string(s.name), s.size);
    const MaskLayout two = MaskLayout::from_sections(sections);
    CHECK_FALSE(two.identity());
    REQUIRE(two.size() == GRAPH_MASK_SIZE);
    int at = 0;
    for (const MaskSection& s : GRAPH_MASK_SECTIONS) {
        CHECK(s.start == at);
        at += s.size;
    }
    CHECK(two.index_of(MASK_PLAYER + 1) == -1);
    CHECK(two.index_of(MASK_PLAYER + 2) == -1);
    CHECK(two.engine_index(217) == MASK_PLAYER);
    CHECK(two.engine_index(218) == MASK_RESOURCE);

    sections.emplace_back("bogus", 1);
    CHECK_THROWS_AS(MaskLayout::from_sections(sections), invalid_argument);
    CHECK_THROWS_AS(MaskLayout::from_sections({{"type", 13}, {"type", 13}}), invalid_argument);
    CHECK_THROWS_AS(MaskLayout::from_sections({{"player", 4}}), invalid_argument);

    MaskBuffer engine{};
    engine[MASK_PLAYER + 1] = 1;
    uint8_t out[GRAPH_MASK_SIZE];
    CHECK_THROWS_AS(two.from_engine(engine.data(), out), logic_error);

    float logits[GRAPH_MASK_SIZE];
    for (int i = 0; i < GRAPH_MASK_SIZE; ++i) logits[i] = static_cast<float>(i);
    float back[MASK_SIZE];
    two.to_engine(logits, back);
    for (int k = 0; k < MASK_SIZE; ++k) {
        if (k == MASK_PLAYER + 1 || k == MASK_PLAYER + 2) {
            CHECK(isinf(back[k]));
        } else {
            CHECK(back[k] == static_cast<float>(two.index_of(k)));
        }
    }

    // Every decision of a few dcog games fits the 2-player layout.
    int decisions = 0;
    for (uint64_t seed : {21u, 22u}) {
        const Board board = dcog_board(seed);
        play_dcog(board, seed, [&](const GameState&, const BeliefState&, const Decision& d) {
            if (d.kind != DecisionKind::PLAYER) return;
            MaskBuffer m;
            encode_mask(d, m);
            uint8_t g[GRAPH_MASK_SIZE];
            encode_graph_mask(d, g);
            for (int k = 0; k < MASK_SIZE; ++k) {
                const int i = two.index_of(k);
                if (i >= 0) REQUIRE(g[i] == m[k]);
            }
            ++decisions;
        });
    }
    CHECK(decisions > 200);
}

// ---- speed (run by hand: test_graph_encode "[.bench]") ---------------------------------------

TEST_CASE("graph encoder: time per encode", "[.bench]") {
    vector<tuple<Board, GameState, BeliefState, uint8_t>> points;
    for (uint64_t seed = 1; seed <= 20; ++seed) {
        const Board board = dcog_board(seed);
        play_dcog(board, seed, [&](const GameState& s, const BeliefState& b, const Decision& d) {
            if (d.kind == DecisionKind::PLAYER) points.emplace_back(board, s, b, d.player);
        });
    }
    vector<float> out(GRAPH_INPUT_SIZE);
    double sink = 0;
    const auto t0 = chrono::steady_clock::now();
    int n = 0;
    for (int rep = 0; rep < 3; ++rep) {
        for (const auto& [board, s, b, o] : points) {
            encode_graph(board, s, b, o, out.data());
            sink += out[GRAPH_GLOBAL_AT];
            ++n;
        }
    }
    const double ns = chrono::duration<double, nano>(chrono::steady_clock::now() - t0).count() / n;
    printf("encode_graph: %.0f ns per position over %d positions (sink %g)\n", ns, n, sink);
    CHECK(n > 0);
}
