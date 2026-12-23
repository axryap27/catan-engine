// The board-graph encoder (see graph_encode.h). One pass builds the per-player road facts
// (distances, components, road lengths), then each block is written from them.

#include "catan/graph_encode.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>

#include "catan/check.h"
#include "catan/rules.h"
#include "catan/topology.h"

using namespace std;

namespace catan {
namespace {

constexpr int VP_CARD = idx(DevCard::VICTORY_POINT);
constexpr int UNREACHED = 99;
constexpr int SETUP_STEPS_2P = setup_steps(2);
constexpr std::array<const std::array<uint8_t, NUM_RES>*, 4> BUILD_COSTS = {
    &ROAD_COST, &SETTLEMENT_COST, &CITY_COST, &DEV_CARD_COST};
constexpr std::array<int, 4> BUILD_CARDS = {2, 4, 5, 3};
static_assert(static_cast<int>(Phase::TERMINAL) == 10, "GG_PHASE holds one flag per Phase");
static_assert(GG_EXCHANGE_GIVE - GG_SETUP_STEP == SETUP_STEPS_2P, "one flag per setup step");
constexpr int KNIGHT_CARD = idx(DevCard::KNIGHT);
// The dev cards of GG_PLAYED_ME/OP, in order.
constexpr std::array<int, 3> PLAYED_CARDS = {
    idx(DevCard::ROAD_BUILDING), idx(DevCard::YEAR_OF_PLENTY), idx(DevCard::MONOPOLY)};

// Position of a dice token in TOKEN_VALUES (2..6 -> 0..4, 8..12 -> 5..9), and its pips.
constexpr int token_index(int token) { return token < 7 ? token - 2 : token - 3; }
constexpr int token_pips(int token) { return token < 7 ? token - 1 : 13 - token; }

// Topology tables the encoder walks, built once: each vertex's neighbors paired with the edge
// to them (topology.h keeps the two lists sorted separately), and each vertex's land hexes.
struct Tables {
    struct Link {
        uint8_t vertex, edge;
    };
    array<array<Link, 3>, NUM_VERTICES> links{};
    array<uint8_t, NUM_VERTICES> degree{};
    array<array<uint8_t, 3>, NUM_VERTICES> hexes{};
    array<uint8_t, NUM_VERTICES> n_hexes{};
};

const Tables& tables() {
    static const Tables t = [] {
        Tables out;
        const Topology& topo = topology();
        for (int v = 0; v < NUM_VERTICES; ++v) {
            for (const uint8_t e : topo.vertex_edges[v]) {
                if (e == NONE) continue;
                const auto& ends = topo.edge_vertices[e];
                const uint8_t w = ends[0] == v ? ends[1] : ends[0];
                out.links[v][out.degree[v]++] = {w, e};
            }
            for (const uint8_t h : topo.vertex_hexes[v]) {
                if (h != NONE) out.hexes[v][out.n_hexes[v]++] = h;
            }
        }
        return out;
    }();
    return t;
}

constexpr bool has(const EdgeSet& s, int e) { return (s[e >> 6] >> (e & 63)) & 1; }
constexpr void put(EdgeSet& s, int e) { s[e >> 6] |= uint64_t{1} << (e & 63); }
constexpr void drop(EdgeSet& s, int e) { s[e >> 6] &= ~(uint64_t{1} << (e & 63)); }
constexpr bool has(VertexSet s, int v) { return (s >> v) & 1; }

// Longest trail extending from v over `roads` not in `used`; a vertex in `blocked` (another
// player's building) may end a trail but not be passed through.
int extend(const EdgeSet& roads, VertexSet blocked, int v, EdgeSet& used, bool at_start) {
    if (!at_start && has(blocked, v)) return 0;
    const Tables& t = tables();
    int best = 0;
    for (int i = 0; i < t.degree[v]; ++i) {
        const int e = t.links[v][i].edge;
        if (!has(roads, e) || has(used, e)) continue;
        put(used, e);
        best = max(best, 1 + extend(roads, blocked, t.links[v][i].vertex, used, false));
        drop(used, e);
    }
    return best;
}

// Vertices touched by a road of `roads`.
VertexSet road_vertices(const EdgeSet& roads) {
    const Topology& topo = topology();
    VertexSet out = 0;
    for (int w = 0; w < 2; ++w) {
        uint64_t bits = roads[w];
        while (bits) {
            const int e = 64 * w + countr_zero(bits);
            bits &= bits - 1;
            out |= vertex_bit(topo.edge_vertices[e][0]) | vertex_bit(topo.edge_vertices[e][1]);
        }
    }
    return out;
}

// The rules' road length of `roads` with `blocked` vertices impassable.
int longest(const EdgeSet& roads, VertexSet blocked) {
    VertexSet starts = road_vertices(roads);
    int best = 0;
    while (starts) {
        const int v = countr_zero(starts);
        starts &= starts - 1;
        EdgeSet used{};
        best = max(best, extend(roads, blocked, v, used, true));
    }
    return best;
}

// What the encoder needs to know about one player's roads.
struct RoadFacts {
    EdgeSet roads{};
    VertexSet own = 0;       // the player's buildings
    VertexSet blocked = 0;   // the other player's buildings
    VertexSet touched = 0;   // vertices touching the player's roads
    array<int8_t, NUM_VERTICES> dist{};
    array<int8_t, NUM_VERTICES> comp{};  // road component of a passable touched vertex, else -1
    EdgeSet buildable{};
    int length = 0;
};

void road_facts(const EdgeSet& roads, const EdgeSet& all_roads, VertexSet own, VertexSet blocked,
                RoadFacts& f) {
    const Tables& t = tables();
    f.roads = roads;
    f.own = own;
    f.blocked = blocked;
    f.touched = road_vertices(roads);
    f.length = longest(roads, blocked);

    // Roads to reach each vertex: breadth-first over empty edges, never into `blocked`.
    f.dist.fill(UNREACHED);
    array<uint8_t, NUM_VERTICES> queue;
    int head = 0, tail = 0;
    const VertexSet sources = own | (f.touched & ~blocked);
    for (VertexSet s = sources; s; s &= s - 1) {
        const int v = countr_zero(s);
        f.dist[v] = 0;
        queue[tail++] = static_cast<uint8_t>(v);
    }
    while (head < tail) {
        const int u = queue[head++];
        for (int i = 0; i < t.degree[u]; ++i) {
            const auto [w, e] = t.links[u][i];
            if (has(all_roads, e) || has(blocked, w) || f.dist[w] <= f.dist[u] + 1) continue;
            f.dist[w] = static_cast<int8_t>(f.dist[u] + 1);
            queue[tail++] = w;
        }
    }

    // Buildable roads: empty edges at one of the player's buildings or at an unoccupied vertex
    // touching their roads (core's buildable_roads; the other's building cuts the network).
    const VertexSet reach = own | (f.touched & ~blocked);
    for (VertexSet s = reach; s; s &= s - 1) {
        const int v = countr_zero(s);
        for (int i = 0; i < t.degree[v]; ++i) {
            const int e = t.links[v][i].edge;
            if (!has(all_roads, e)) put(f.buildable, e);
        }
    }

    // Components of the road network, split at the other player's buildings.
    f.comp.fill(-1);
    int8_t n = 0;
    for (VertexSet s = f.touched & ~blocked; s; s &= s - 1) {
        const int start = countr_zero(s);
        if (f.comp[start] >= 0) continue;
        array<uint8_t, NUM_VERTICES> stack;
        int top = 0;
        stack[top++] = static_cast<uint8_t>(start);
        f.comp[start] = n;
        while (top) {
            const int u = stack[--top];
            for (int i = 0; i < t.degree[u]; ++i) {
                const auto [w, e] = t.links[u][i];
                if (!has(roads, e) || has(blocked, w) || f.comp[w] >= 0) continue;
                f.comp[w] = n;
                stack[top++] = w;
            }
        }
        ++n;
    }
}

// Road length after the player builds edge e (buildable): a trail through e joins the longest
// trails from its two ends; when both ends are in one component those can share edges, so the
// length is recomputed.
int length_with(const RoadFacts& f, int e) {
    const auto& ends = topology().edge_vertices[e];
    const int a = ends[0], b = ends[1];
    if (f.comp[a] >= 0 && f.comp[a] == f.comp[b]) {
        EdgeSet roads = f.roads;
        put(roads, e);
        return longest(roads, f.blocked);
    }
    const auto half = [&](int x) {
        if (has(f.blocked, x) || !has(f.touched, x)) return 0;
        EdgeSet used{};
        return extend(f.roads, f.blocked, x, used, true);
    };
    return max(f.length, 1 + half(a) + half(b));
}

// The road length `victim` loses if another player builds on v (only a vertex its roads pass
// through can cut anything).
int cut_at(const RoadFacts& victim, int v) {
    const Tables& t = tables();
    int through = 0;
    for (int i = 0; i < t.degree[v]; ++i) through += has(victim.roads, t.links[v][i].edge);
    if (through < 2) return 0;
    return victim.length - longest(victim.roads, victim.blocked | vertex_bit(v));
}

// Binomial coefficients up to 25 (the dev deck), in double.
double choose(int n, int k) {
    static const auto table = [] {
        array<array<double, 26>, 26> c{};
        for (int i = 0; i < 26; ++i) {
            c[i][0] = 1;
            for (int j = 1; j <= i; ++j) c[i][j] = c[i - 1][j - 1] + (j < i ? c[i - 1][j] : 0.0);
        }
        return c;
    }();
    if (n < 0 || k < 0 || k > n || n > 25) return 0;
    return table[n][k];
}

int short_cards(const array<int, NUM_RES>& hand, const array<uint8_t, NUM_RES>& cost) {
    int miss = 0;
    for (int r = 0; r < NUM_RES; ++r) miss += max(0, cost[r] - hand[r]);
    return miss;
}

// Cards still missing after trading the surplus to the bank at `rate`; `banned` resources
// (received from the bank this turn) cannot be given.
int short_after_trades(const array<int, NUM_RES>& hand, const array<uint8_t, NUM_RES>& cost,
                       const array<int, NUM_RES>& rate, unsigned banned) {
    int miss = 0, trades = 0;
    for (int r = 0; r < NUM_RES; ++r) {
        if (hand[r] < cost[r]) {
            miss += cost[r] - hand[r];
        } else if (!((banned >> r) & 1)) {
            trades += (hand[r] - cost[r]) / rate[r];
        }
    }
    return max(0, miss - trades);
}

// Rolls until the cost is affordable (trades allowed) at `per_roll` expected cards per resource,
// at most 20.
int rolls_until(const array<int, NUM_RES>& hand, const array<uint8_t, NUM_RES>& cost,
                const array<int, NUM_RES>& rate, unsigned banned, const array<double, NUM_RES>& per_roll) {
    if (short_after_trades(hand, cost, rate, banned) == 0) return 0;
    for (int t = 1; t < 20; ++t) {
        double miss = 0, trades = 0;
        for (int r = 0; r < NUM_RES; ++r) {
            const double h = hand[r] + t * per_roll[r];
            if (h < cost[r]) {
                miss += cost[r] - h;
            } else {
                trades += (h - cost[r]) / rate[r];
            }
        }
        if (miss <= trades + 1e-9) return t;
    }
    return 20;
}

array<int, NUM_RES> bank_rates(const Board& board, VertexSet buildings) {
    array<int, NUM_RES> rate;
    rate.fill(4);
    bool generic = false;
    for (VertexSet s = buildings; s; s &= s - 1) {
        const uint8_t port = board.vertex_port[countr_zero(s)];
        if (port == NONE) continue;
        if (port == static_cast<uint8_t>(PortType::GENERIC)) {
            generic = true;
        } else {
            rate[port] = 2;
        }
    }
    if (generic) {
        for (int& r : rate) r = min(r, 3);
    }
    return rate;
}

// One player's side of vp_gain.
struct GainInput {
    array<int, NUM_RES> hand, rate;
    unsigned banned;            // resources that cannot be traded away this turn
    array<uint8_t, 3> pieces;   // left, PIECE_* order
    int settlements;            // on the board
    VertexSet spots, near;      // open vertices at 0 and at 1 road from their network
    bool takes_road;            // one more road would take longest road
    double army;                // P(they can play a knight now and it takes largest army)
};

// The most VP the player can gain now (see GG_VP_GAIN_ME). Adapted from vp_gain in
// jvstokes/catan's engine/catan.cpp (MIT, THIRD_PARTY_NOTICES.md).
double vp_gain(const GainInput& in) {
    // Settlements on spots: two only if some pair of them is not adjacent.
    int max_spots = in.spots != 0;
    for (VertexSet s = in.spots; s && max_spots < 2; s &= s - 1) {
        const int v = countr_zero(s);
        if ((s & (s - 1)) & ~topology().vertex_neighbor_mask[v]) max_spots = 2;
    }
    int best = 0;
    for (int lr = 0; lr <= in.takes_road; ++lr) {
        for (int far = 0; far <= (in.near != 0); ++far) {
            for (int spot = 0; spot <= max_spots; ++spot) {
                const int settle = spot + far, roads = far + lr;
                if (settle > in.pieces[PIECE_SETTLEMENT] || roads > in.pieces[PIECE_ROAD]) continue;
                const int cities = min<int>(in.pieces[PIECE_CITY], in.settlements + settle);
                for (int c = 0; c <= cities; ++c) {
                    const int gain = c + settle + 2 * lr;
                    if (gain <= best) continue;
                    array<uint8_t, NUM_RES> cost;
                    for (int r = 0; r < NUM_RES; ++r) {
                        cost[r] = static_cast<uint8_t>(c * CITY_COST[r] + settle * SETTLEMENT_COST[r] +
                                                       roads * ROAD_COST[r]);
                    }
                    if (short_after_trades(in.hand, cost, in.rate, in.banned) == 0) best = gain;
                }
            }
        }
    }
    return best + 2.0 * in.army;
}

array<double, 11> roll_probabilities(const Board& board, const PublicState& pub, uint8_t roller) {
    const ChanceDist d = dice_distribution(board, pub, roller);
    array<double, 11> p{};
    for (int i = 0; i < 11; ++i) p[i] = static_cast<double>(d.weight[i]) / d.total;
    return p;
}

}  // namespace

void encode_graph(const Board& board, const PublicState& pub, const BeliefState& belief,
                  const PrivateView& own, uint8_t observer, float* out) {
    if (board.rules.num_players != 2) {
        throw invalid_argument("encode_graph: 2-player games only (dcog1v1)");
    }
    if (observer > 1) throw invalid_argument("encode_graph: observer must be seat 0 or 1");
    memset(out, 0, sizeof(float) * GRAPH_INPUT_SIZE);
    const Tables& tab = tables();
    const Topology& topo = topology();
    const Rules& rules = board.rules;
    const uint8_t me = observer;
    const uint8_t op = static_cast<uint8_t>(1 - me);
    const uint8_t seat[2] = {me, op};  // index s: 0 me, 1 op
    const bool setup = pub.phase == Phase::SETUP;

    // Buildings: owner index (0 me, 1 op) and level, as bitsets and per vertex.
    VertexSet buildings[2] = {0, 0};
    VertexSet occupied = 0, crowded = 0;
    array<int8_t, NUM_VERTICES> owner;
    owner.fill(-1);
    for (int v = 0; v < NUM_VERTICES; ++v) {
        const uint8_t x = pub.vertex[v];
        if (!vertex_occupied(x)) continue;
        const int s = vertex_owner(x) == me ? 0 : 1;
        owner[v] = static_cast<int8_t>(s);
        buildings[s] |= vertex_bit(v);
        occupied |= vertex_bit(v);
        crowded |= topo.vertex_neighbor_mask[v];
    }
    const VertexSet open = ((uint64_t{1} << NUM_VERTICES) - 1) & ~occupied & ~crowded;
    const auto level = [&](int v) { return vertex_is_city(pub.vertex[v]) ? 2 : 1; };

    const EdgeSet all_roads = {pub.roads[me][0] | pub.roads[op][0],
                               pub.roads[me][1] | pub.roads[op][1]};
    RoadFacts road[2];
    road_facts(pub.roads[me], all_roads, buildings[0], buildings[1], road[0]);
    road_facts(pub.roads[op], all_roads, buildings[1], buildings[0], road[1]);
    CATAN_CHECK(road[0].length == pub.road_len[me] && road[1].length == pub.road_len[op]);

    const bool done = pub.phase == Phase::TERMINAL;
    // The setup ends with seat 0 to roll (next_roller names the player placing).
    const uint8_t roller = setup ? 0 : next_roller(board, pub);
    const array<double, 11> roll[2] = {roll_probabilities(board, pub, me),
                                       roll_probabilities(board, pub, op)};
    const array<double, 11>& roll_next = roll[roller == me ? 0 : 1];
    const bool prot[2] = {robber_protected(board, pub, me), robber_protected(board, pub, op)};

    // ---- tiles --------------------------------------------------------------------------------
    float* const tiles = out + GRAPH_TILES_AT;
    uint32_t protected_hexes = 0;
    array<double, NUM_RES> prod_live[2] = {}, prod_raw[2] = {};
    array<int, NUM_HEXES> pips_of{};
    for (int h = 0; h < NUM_HEXES; ++h) {
        float* f = tiles + h * GRAPH_TILE_FEATURES;
        const int type = static_cast<int>(board.hex_type[h]);
        const int token = board.token[h];
        const bool land = token != 0;
        const int pips = land ? token_pips(token) : 0;
        pips_of[h] = pips;
        int lv[2] = {0, 0};
        int open_corners = 0;
        for (const uint8_t v : topo.hex_vertices[h]) {
            if (owner[v] >= 0) {
                lv[owner[v]] += level(v);
                if (prot[owner[v]]) protected_hexes |= uint32_t{1} << h;
            }
            open_corners += has(open, v);
        }
        f[GT_TYPE + type] = 1;
        if (land) {
            f[GT_PIPS] = pips / 5.0f;
            f[GT_TOKEN + token_index(token)] = 1;
            f[GT_P_ME] = static_cast<float>(roll[0][token - 2]);
            f[GT_P_OP] = static_cast<float>(roll[1][token - 2]);
        }
        f[GT_ROBBER] = pub.robber_hex == h;
        for (int s = 0; s < 2; ++s) {
            f[GT_LEVEL + s] = lv[s] / 4.0f;
            f[GT_PROD + s] = pips * lv[s] / 10.0f;
            if (land) {
                prod_raw[s][type] += pips * lv[s];
                if (h != pub.robber_hex) prod_live[s][type] += pips * lv[s];
            }
        }
        f[GT_STEAL_OP] = lv[1] > 0 && !prot[1] && pub.hand_size[op] > 0;
        f[GT_STEAL_ME] = lv[0] > 0 && !prot[0] && pub.hand_size[me] > 0;
        f[GT_OPEN] = open_corners / 3.0f;
    }
    {
        // The friendly robber's rule (robber.cpp): not its own hex, not next to a protected
        // player's building, unless that leaves nowhere.
        const uint32_t movable = ((uint32_t{1} << NUM_HEXES) - 1) & ~(uint32_t{1} << pub.robber_hex);
        const uint32_t friendly = rules.friendly_robber_vp ? movable & ~protected_hexes : movable;
        const uint32_t ok = friendly ? friendly : movable;
        for (int h = 0; h < NUM_HEXES; ++h) {
            tiles[h * GRAPH_TILE_FEATURES + GT_ROBBER_OK] = (ok >> h) & 1;
        }
    }

    // ---- corners ------------------------------------------------------------------------------
    float* const corners = out + GRAPH_CORNERS_AT;
    array<int, NUM_VERTICES> pips_total{};
    for (int v = 0; v < NUM_VERTICES; ++v) {
        float* f = corners + v * GRAPH_CORNER_FEATURES;
        if (owner[v] >= 0) f[GC_BUILDING + 2 * owner[v] + (level(v) - 1)] = 1;
        const bool is_open = has(open, v);
        f[GC_OPEN] = is_open;
        f[GC_ROAD] = has(road[0].touched, v);
        f[GC_ROAD + 1] = has(road[1].touched, v);
        if (board.vertex_port[v] != NONE) f[GC_PORT + board.vertex_port[v]] = 1;
        int pips = 0, live = 0;
        unsigned kinds = 0, tokens = 0;
        double pay = 0;
        for (int i = 0; i < tab.n_hexes[v]; ++i) {
            const int h = tab.hexes[v][i];
            if (h == pub.robber_hex) f[GC_ROBBER] = 1;
            const int token = board.token[h];
            if (token == 0) continue;
            const int type = static_cast<int>(board.hex_type[h]);
            f[GC_PIPS + type] += pips_of[h] / 10.0f;
            pips += pips_of[h];
            kinds |= 1u << type;
            if (h != pub.robber_hex) {
                live += pips_of[h];
                if (!((tokens >> token) & 1)) {
                    tokens |= 1u << token;
                    pay += roll_next[token - 2];
                }
            }
        }
        pips_total[v] = pips;
        f[GC_PIPS_TOTAL] = pips / 15.0f;
        f[GC_PIPS_LIVE] = live / 15.0f;
        f[GC_LAND] = tab.n_hexes[v] / 3.0f;
        f[GC_KINDS] = popcount(kinds) / 3.0f;
        f[GC_PAY_NEXT] = static_cast<float>(pay);
        for (int s = 0; s < 2; ++s) {
            const int d = road[s].dist[v];
            f[(s == 0 ? GC_DIST_ME : GC_DIST_OP) + min(d, 4)] = 1;
            const bool ok = is_open && (setup || d == 0);
            f[GC_SETTLE_OK + s] = ok;
            // A settlement of s here cuts the other's network.
            if (ok) f[s == 0 ? GC_CUT_OP : GC_CUT_ME] = cut_at(road[1 - s], v) / 5.0f;
        }
    }

    // ---- edges --------------------------------------------------------------------------------
    float* const edges = out + GRAPH_EDGES_AT;
    int longest_next[2] = {0, 0};  // the longest road one more road can give
    for (int e = 0; e < NUM_EDGES; ++e) {
        float* f = edges + e * GRAPH_EDGE_FEATURES;
        for (int s = 0; s < 2; ++s) {
            f[GE_ROAD + s] = has(road[s].roads, e);
            if (has(road[s].buildable, e)) {
                f[GE_BUILDABLE + s] = 1;
                const int length = length_with(road[s], e);
                longest_next[s] = max(longest_next[s], length);
                f[GE_GAIN + s] = (length - road[s].length) / 5.0f;
            }
        }
        f[GE_COASTAL] = has(topo.coastal_edges, e);
    }
    for (const PortSlot& slot : board.ports) edges[slot.edge * GRAPH_EDGE_FEATURES + GE_HARBOR] = 1;

    // ---- global -------------------------------------------------------------------------------
    float* const g = out + GRAPH_GLOBAL_AT;
    g[GG_PHASE + static_cast<int>(pub.phase)] = 1;

    const HandBelief& op_hand = belief.hand[me][op];
    CATAN_CHECK(op_hand.unknown == 0);  // see graph_encode.h
    array<int, NUM_RES> hand[2];
    for (int r = 0; r < NUM_RES; ++r) {
        hand[0][r] = own.hand[r];
        hand[1][r] = op_hand.known[r];
        g[GG_HAND_ME + r] = hand[0][r] / 10.0f;
        g[GG_HAND_OP + r] = hand[1][r] / 10.0f;
    }
    g[GG_HAND_SIZE_ME] = pub.hand_size[me] / 20.0f;
    g[GG_HAND_SIZE_OP] = pub.hand_size[op] / 20.0f;
    for (int d = 0; d < NUM_DEV; ++d) {
        g[GG_DEV_ME + d] = (own.dev_held[d] - own.dev_bought_this_turn[d]) / 5.0f;
        g[GG_DEV_NEW_ME + d] = own.dev_bought_this_turn[d] / 5.0f;
        g[GG_DEV_PLAYED + d] = belief.dev_played[d] / 5.0f;
    }
    g[GG_DEV_OP] = pub.dev_count[op] / 5.0f;
    if (pub.current_player == op) g[GG_DEV_NEW_OP] = belief.bought_this_turn / 5.0f;
    for (int s = 0; s < 2; ++s) {
        g[GG_KNIGHTS + s] = pub.knights_played[seat[s]] / 5.0f;
        float* played = g + (s == 0 ? GG_PLAYED_ME : GG_PLAYED_OP);
        for (size_t i = 0; i < PLAYED_CARDS.size(); ++i) {
            played[i] = belief.dev_played_by[seat[s]][PLAYED_CARDS[i]] / 5.0f;
        }
    }
    g[GG_DECK] = pub.dev_deck_remaining / 25.0f;
    for (int r = 0; r < NUM_RES; ++r) g[GG_BANK + r] = pub.bank[r] / 19.0f;
    const int my_vp = pub.public_vp[me] + own.dev_held[VP_CARD];
    g[GG_VP + 0] = my_vp / 15.0f;
    g[GG_VP + 1] = pub.public_vp[me] / 15.0f;
    g[GG_VP + 2] = pub.public_vp[op] / 15.0f;
    g[GG_VP + 3] = max(0, rules.vp_to_win - my_vp) / 15.0f;
    for (int s = 0; s < 2; ++s) {
        const uint8_t p = seat[s];
        g[GG_AWARDS + s] = pub.longest_road_holder == p;
        g[GG_AWARDS + 2 + s] = pub.largest_army_holder == p;
        g[GG_ROAD_LEN + s] = pub.road_len[p] / 15.0f;
        float* pieces = g + (s == 0 ? GG_PIECES_ME : GG_PIECES_OP);
        pieces[0] = pub.pieces_left[p][PIECE_ROAD] / 15.0f;
        pieces[1] = pub.pieces_left[p][PIECE_SETTLEMENT] / 5.0f;
        pieces[2] = pub.pieces_left[p][PIECE_CITY] / 4.0f;
        g[GG_DISCARD + s] = pub.pending_discard[p] / 10.0f;
        g[GG_OVER_LIMIT + s] = pub.hand_size[p] > rules.discard_threshold;
        g[GG_PROTECTED + s] = prot[s];
    }
    const array<int, NUM_RES> rate[2] = {bank_rates(board, buildings[0]),
                                         bank_rates(board, buildings[1])};
    for (int r = 0; r < NUM_RES; ++r) {
        g[GG_RATIO_ME + r] = (4 - rate[0][r]) / 2.0f;
        g[GG_RATIO_OP + r] = (4 - rate[1][r]) / 2.0f;
    }
    g[GG_TURN] = pub.turn / 200.0f;
    if (rules.action_cap) g[GG_ACTIONS] = static_cast<float>(pub.actions) / rules.action_cap;
    g[GG_PLAYED_DEV] = pub.played_dev_this_turn != 0;
    g[GG_FREE_ROADS] = pub.free_roads / 2.0f;
    g[GG_YOP] = pub.yop_remaining / 2.0f;
    g[GG_MY_TURN] = pub.current_player == me;
    g[GG_FIRST] = me == 0;
    g[GG_ROLLED] = !setup && pub.dice != 0;
    g[GG_I_ROLL_NEXT] = !done && roller == me;
    CATAN_CHECK(pub.dice == 0 || (pub.dice >= 2 && pub.dice <= 12));
    if (!setup && pub.dice != 0) g[GG_LAST_ROLL + pub.dice - 2] = 1;
    for (int i = 0; i < 11; ++i) {
        g[GG_ROLL_ME + i] = static_cast<float>(roll[0][i]);
        g[GG_ROLL_OP + i] = static_cast<float>(roll[1][i]);
    }
    if (setup && pub.setup_step < SETUP_STEPS_2P) g[GG_SETUP_STEP + pub.setup_step] = 1;
    if (pub.phase == Phase::EXCHANGE_RECV && pub.exchange_give < NUM_RES) {
        g[GG_EXCHANGE_GIVE + pub.exchange_give] = 1;
    }
    if (pub.phase == Phase::DISCARD && pub.discard_floor < NUM_RES) {
        g[GG_DISCARD_FLOOR + pub.discard_floor] = 1;
    }
    for (int r = 0; r < NUM_RES; ++r) g[GG_TRADED_FOR + r] = (pub.traded_for >> r) & 1;
    for (int r = 0; r < NUM_RES; ++r) {
        g[GG_PROD_ME + r] = static_cast<float>(prod_live[0][r] / 20.0);
        g[GG_PROD_OP + r] = static_cast<float>(prod_live[1][r] / 20.0);
        g[GG_PROD_RAW_ME + r] = static_cast<float>(prod_raw[0][r] / 20.0);
        g[GG_PROD_RAW_OP + r] = static_cast<float>(prod_raw[1][r] / 20.0);
    }

    for (int s = 0; s < 2; ++s) {
        // Best open spots by roads needed.
        int best[3] = {0, 0, 0}, count[3] = {0, 0, 0};
        for (VertexSet o = open; o; o &= o - 1) {
            const int v = countr_zero(o);
            const int d = setup ? 0 : road[s].dist[v];
            for (int j = d; j < 3; ++j) {
                best[j] = max(best[j], pips_total[v]);
                ++count[j];
            }
        }
        const int spot = s == 0 ? GG_SPOT_ME : GG_SPOT_OP;
        const int spots = s == 0 ? GG_SPOTS_ME : GG_SPOTS_OP;
        for (int j = 0; j < 3; ++j) {
            g[spot + j] = best[j] / 15.0f;
            g[spots + j] = min(count[j], 10) / 10.0f;
        }

        // What each build lacks.
        const unsigned banned = pub.current_player == seat[s] ? pub.traded_for : 0u;
        array<double, NUM_RES> per_roll;
        for (int r = 0; r < NUM_RES; ++r) per_roll[r] = prod_live[s][r] / 36.0;
        const int base_short = s == 0 ? GG_SHORT_ME : GG_SHORT_OP;
        const int base_trade = s == 0 ? GG_SHORT_TRADE_ME : GG_SHORT_TRADE_OP;
        const int base_eta = s == 0 ? GG_ETA_ME : GG_ETA_OP;
        for (int b = 0; b < 4; ++b) {
            const auto& cost = *BUILD_COSTS[b];
            g[base_short + b] = short_cards(hand[s], cost) / static_cast<float>(BUILD_CARDS[b]);
            g[base_trade + b] = short_after_trades(hand[s], cost, rate[s], banned) /
                                static_cast<float>(BUILD_CARDS[b]);
            g[base_eta + b] = rolls_until(hand[s], cost, rate[s], banned, per_roll) / 20.0f;
        }

        // Awards still to win.
        const uint8_t p = seat[s], q = seat[1 - s];
        int army = 0;
        if (pub.largest_army_holder != p) {
            const int bar = pub.largest_army_holder == NONE
                                ? 3
                                : max(3, pub.knights_played[pub.largest_army_holder] + 1);
            army = bar - pub.knights_played[p];
        }
        g[GG_ARMY_NEED + s] = clamp(army, 0, 5) / 5.0f;
        int length = 0;
        if (pub.longest_road_holder != p) length = max(5, pub.road_len[q] + 1) - pub.road_len[p];
        g[GG_ROAD_NEED + s] = clamp(length, 0, 10) / 10.0f;
    }

    if (rules.balanced_dice) {
        const BalancedDice& bd = pub.balanced;
        int cards = 0;
        for (int i = 0; i < 11; ++i) {
            g[GG_DICE_LEFT + i] = bd.left[i] / 6.0f;
            cards += bd.left[i];
        }
        for (int i = 0; i < bd.n_recent; ++i) g[GG_DICE_RECENT + bd.recent[i]] += 1 / 3.0f;
        g[GG_DICE_CARDS] = cards / 36.0f;
        for (int s = 0; s < 2; ++s) {
            if (bd.streak_seat == seat[s]) g[GG_STREAK + s] = bd.streak / 3.0f;
            g[GG_SEVENS + s] = bd.sevens[seat[s]] / 10.0f;
        }
    }

    double op_knight = 0;  // P(op holds a knight)
    {
        // op's hidden dev cards: h of them, dealt from the cards I have not seen.
        array<int, NUM_DEV> pool;
        int pool_total = 0;
        for (int d = 0; d < NUM_DEV; ++d) {
            pool[d] = DEV_DECK_COUNTS[d] - own.dev_held[d] - belief.dev_played[d];
            pool_total += pool[d];
        }
        const int h = pub.dev_count[op];
        CATAN_CHECK(pool_total == h + pub.dev_deck_remaining);
        const int vp_cards = pool[VP_CARD], others = pool_total - vp_cards;
        int floor_vp = pub.public_vp[op];
        if (pub.current_player != op) floor_vp = max<int>(floor_vp, belief.vp_at_turn_end[op]);
        const int x_cap = done ? h : rules.vp_to_win - 1 - floor_vp;
        const int lo = max(0, h - others);
        int hi = min({h, vp_cards, x_cap});
        if (hi < lo) hi = min(h, vp_cards);  // not a reachable state; drop the condition
        double total = 0, ex = 0, any = 0, near1 = 0, near2 = 0, no_knight = 0;
        for (int x = lo; x <= hi; ++x) {
            const double w = choose(vp_cards, x) * choose(others, h - x);
            total += w;
            ex += x * w;
            // Of these deals, the ones whose h - x other cards hold no knight.
            no_knight += choose(vp_cards, x) * choose(others - pool[KNIGHT_CARD], h - x);
            if (x >= 1) any += w;
            if (pub.public_vp[op] + x >= rules.vp_to_win - 1) near1 += w;
            if (pub.public_vp[op] + x >= rules.vp_to_win - 2) near2 += w;
        }
        if (total > 0) {
            op_knight = 1.0 - no_knight / total;
            ex /= total;
            array<double, NUM_DEV> expect{};
            for (int d = 0; d < NUM_DEV; ++d) {
                expect[d] = d == VP_CARD ? ex : others > 0 ? (h - ex) * pool[d] / others : 0.0;
                g[GG_OP_DEV_EXP + d] = static_cast<float>(expect[d] / 5.0);
                if (pub.dev_deck_remaining > 0) {
                    g[GG_DRAW_ODDS + d] = static_cast<float>(
                        max(0.0, pool[d] - expect[d]) / pub.dev_deck_remaining);
                }
            }
            g[GG_OP_VP_EXP] = static_cast<float>((pub.public_vp[op] + ex) / 15.0);
            g[GG_OP_VP_CARD] = static_cast<float>(any / total);
            g[GG_OP_NEAR] = static_cast<float>(near1 / total);
            g[GG_OP_NEAR + 1] = static_cast<float>(near2 / total);
        }
    }

    if (setup || done) return;
    const bool my_turn = pub.current_player == me, dev_used = pub.played_dev_this_turn != 0;
    // A knight bought this turn cannot be played in it; op's new cards are not told apart.
    const int my_knights = own.dev_held[KNIGHT_CARD] -
                           (my_turn ? own.dev_bought_this_turn[KNIGHT_CARD] : 0);
    const double knight[2] = {my_knights > 0 && !(my_turn && dev_used) ? 1.0 : 0.0,
                              !my_turn && dev_used ? 0.0 : op_knight};
    for (int s = 0; s < 2; ++s) {
        const uint8_t p = seat[s], q = seat[1 - s];
        GainInput in{};
        in.hand = hand[s];
        in.rate = rate[s];
        in.banned = pub.current_player == p ? pub.traded_for : 0u;
        in.pieces = pub.pieces_left[p];
        for (VertexSet v = buildings[s]; v; v &= v - 1) in.settlements += level(countr_zero(v)) == 1;
        for (VertexSet o = open; o; o &= o - 1) {
            const int v = countr_zero(o);
            if (road[s].dist[v] == 0) in.spots |= vertex_bit(v);
            if (road[s].dist[v] == 1) in.near |= vertex_bit(v);
        }
        in.takes_road = pub.longest_road_holder != p && longest_next[s] >= 5 &&
                        longest_next[s] > pub.road_len[q];
        const int army = pub.knights_played[p] + 1;
        const uint8_t holder = pub.largest_army_holder;
        const bool takes_army =
            holder != p && army >= 3 && (holder == NONE || army > pub.knights_played[holder]);
        in.army = takes_army ? knight[s] : 0.0;
        g[s == 0 ? GG_VP_GAIN_ME : GG_VP_GAIN_OP] = static_cast<float>(vp_gain(in)) / 5.0f;
    }
}

void graph_features_v1(const float* v2, float* v1) {
    // Version 1's global row is version 2's without setup_step's last 4 columns and the added
    // tail, with those 4 setup steps written over exchange_give.
    constexpr int SETUP_V1 = 4, KEPT = GG_SETUP_STEP + SETUP_V1;
    static_assert(GG_VP_GAIN_ME - (SETUP_STEPS_2P - SETUP_V1) == GRAPH_V1_GLOBAL_FEATURES);
    copy(v2, v2 + GRAPH_GLOBAL_AT + KEPT, v1);
    const float* g2 = v2 + GRAPH_GLOBAL_AT;
    float* g1 = v1 + GRAPH_GLOBAL_AT;
    copy(g2 + GG_EXCHANGE_GIVE, g2 + GG_VP_GAIN_ME, g1 + KEPT);
    if (g2[GG_PHASE + static_cast<int>(Phase::SETUP)] == 0) return;
    for (int i = SETUP_V1; i < SETUP_STEPS_2P; ++i) {
        g1[GG_SETUP_STEP + i] = g2[GG_SETUP_STEP + i];
    }
    g1[GG_I_ROLL_NEXT] = g2[GG_MY_TURN];
}

void encode_graph(const Board& board, const GameState& state, const BeliefState& belief,
                  uint8_t observer, float* out) {
    encode_graph(board, state.pub, belief, private_view(state, observer), observer, out);
}

}  // namespace catan
