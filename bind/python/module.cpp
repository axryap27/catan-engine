// The `catan_engine` Python extension module (pybind11). The API is fixed by catan_engine.pyi.
//
// Game wraps one game: board, full state, every observer's belief and the seed that resolves
// chance. VecGames is a vector of the same struct with batched stepping and encoding. All
// rules, masks, belief tracking, encoding, text and the greedy baseline are the C++ libraries;
// this file converts types and validates arguments (ValueError for anything bad). The network
// and the C++ rollout (MlpNet, rollout) are bound in rollout.cpp.
#include <pybind11/native_enum.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "catan/belief.h"
#include "catan/board.h"
#include "catan/chance.h"
#include "catan/invariants.h"
#include "catan/encode.h"
#include "catan/evaluator.h"
#include "catan/graph_encode.h"
#include "catan/graphnet.h"
#include "catan/move_check.h"
#include "catan/players.h"
#include "catan/playout.h"
#include "catan/policy.h"
#include "catan/rng.h"
#include "catan/rules.h"
#include "catan/search.h"
#include "catan/text.h"
#include "catan/topology.h"

namespace py = pybind11;
using namespace std;
using namespace catan;

namespace catan_bind {
void bind_rollout(py::module_& m);  // rollout.cpp: MlpNet and rollout()
void bind_graph(py::module_& m);    // graph.cpp: GraphNet and graph_rollout()
// graph.cpp: a Python forward(x) as the BatchForward of served_evaluator.h, taking the GIL back
// for each call. `forward` must outlive it.
BatchForward batch_forward(const py::object& forward, int mask_size, const char* who);
}

namespace {

using Events = vector<Event>;

// ---- argument checks -------------------------------------------------------------------------

uint8_t seat_arg(int64_t p, const char* what) {
    if (p < 0 || p >= NUM_PLAYERS) {
        throw py::value_error(string(what) + " must be a seat 0.." + to_string(NUM_PLAYERS - 1) +
                              ", got " + to_string(p));
    }
    return static_cast<uint8_t>(p);
}

// An observer argument: None is NONE (the god view / the default observer), else a seat.
uint8_t observer_arg(optional<int64_t> observer) {
    return observer ? seat_arg(*observer, "observer") : NONE;
}

optional<int> seat_or_none(uint8_t p) {
    if (p == NONE) return nullopt;
    return p;
}

// A rules variant by name ("standard", "dcog1v1"); ValueError otherwise.
Variant variant_arg(const string& name) {
    Variant v = Variant::STANDARD;
    if (!parse_variant(name, v)) {
        string known;
        for (int i = 0; i < NUM_VARIANTS; ++i) {
            known += string(i ? ", " : "") + variant_name(static_cast<Variant>(i));
        }
        throw py::value_error("unknown variant '" + name + "' (known: " + known + ")");
    }
    return v;
}

py::dict rules_dict(const Rules& r) {
    py::dict d;
    d["variant"] = variant_name(r.variant);
    d["num_players"] = int{r.num_players};
    d["vp_to_win"] = int{r.vp_to_win};
    d["discard_threshold"] = int{r.discard_threshold};
    d["friendly_robber_vp"] = int{r.friendly_robber_vp};
    d["balanced_dice"] = r.balanced_dice;
    d["no_trade_back"] = r.no_trade_back;
    d["rotate_ports"] = r.rotate_ports;
    d["turn_cap"] = int{r.turn_cap};
    d["action_cap"] = int{r.action_cap};
    return d;
}

// (type, arg) as an Action if both fit the engine's types; legality is a separate question.
optional<Action> to_action(int64_t type, int64_t arg) {
    if (type < 0 || type >= NUM_ACTION_TYPES || arg < 0 || arg > 255) return nullopt;
    return Action{static_cast<ActionType>(type), static_cast<uint8_t>(arg)};
}

string action_label(int64_t type, int64_t arg) {
    string name = "?";
    if (type >= 0 && type < NUM_ACTION_TYPES) {
        name = action_type_name(static_cast<ActionType>(type));
    }
    return "(type=" + to_string(type) + " " + name + ", arg=" + to_string(arg) + ")";
}

// Number of valid args of a parameter head (NONE: just 0).
int head_size(Head h) {
    switch (h) {
        case Head::NONE: return 1;
        case Head::VERTEX: return NUM_VERTICES;
        case Head::EDGE: return NUM_EDGES;
        case Head::TILE: return NUM_HEXES;
        case Head::DEVCARD: return NUM_DEV;
        case Head::PLAYER: return 3;
        case Head::RESOURCE: return NUM_RES;
    }
    return 0;
}

int final_vp(const GameState& s, int p) {
    return s.pub.public_vp[p] + s.hid.dev_held[p][idx(DevCard::VICTORY_POINT)];
}

// The greedy baseline keeps no state between calls; one instance per thread keeps it that way
// even if its implementation ever does.
Policy& greedy_policy() {
    thread_local const unique_ptr<Policy> policy = make_greedy_policy();
    return *policy;
}

// ---- Game ------------------------------------------------------------------------------------

struct Game {
    uint64_t seed;
    bool standard;
    bool auto_chance;
    Variant variant;
    Board board;
    GameState state;
    BeliefState belief;
    Decision decision;      // next_decision(board, state), refreshed after every change
    uint8_t winner = NONE;  // from the GAME_OVER event: NONE while playing or if the cap ended it

    Game(uint64_t seed_, bool standard_, bool auto_chance_, Variant variant_ = Variant::STANDARD)
        : seed(seed_),
          standard(standard_),
          auto_chance(auto_chance_),
          variant(variant_),
          board(standard_ ? standard_board(variant_) : random_board(seed_, variant_)),
          state(initial_state(board)),
          belief(initial_belief()),
          decision(next_decision(board, state)) {
        if (auto_chance) resolve_chance(nullptr);
    }

    // A new game on `new_seed` with the same options.
    void restart(uint64_t new_seed) { *this = Game(new_seed, standard, auto_chance, variant); }

    bool player_to_act() const { return decision.kind == DecisionKind::PLAYER; }

    bool legal(int64_t type, int64_t arg) const {
        const optional<Action> a = to_action(type, arg);
        return a && player_to_act() && is_legal(decision.mask, decision.phase, *a);
    }

    // Feeds the events to every observer's belief and, if wanted, collects them.
    void absorb(const EventList& list, Events* out) {
        observe(belief, state.pub, list);
        for (const Event& e : list) {
            if (e.type == EventType::GAME_OVER) winner = e.player;
            if (out) out->push_back(e);
        }
    }

    void apply_outcome(uint8_t outcome, Events* out) {
        absorb(apply_chance(board, state, outcome), out);
        decision = next_decision(board, state);
    }

    // Resolves chance from the seed (as play_random and match.cpp do) until a player must act
    // or the game is over.
    void resolve_chance(Events* out) {
        while (decision.kind == DecisionKind::CHANCE) {
            apply_outcome(sample_chance(decision.chance, state, seed), out);
        }
    }

    // Precondition: legal(). Applies the action, then resolves chance if auto_chance.
    void act(Action a, Events* out) {
        absorb(apply(board, state, a), out);
        decision = next_decision(board, state);
        if (auto_chance) resolve_chance(out);
    }

    // The greedy baseline's choice, with the rng value match.cpp hands its policies.
    Action greedy() const {
        const uint64_t rng = random_u64(seed, 100 + decision.player, state.pub.ply);
        return greedy_policy().choose(board, state, decision, rng);
    }

    void encode_obs(uint8_t observer, uint8_t* out) const {
        Observation buf;
        encode(board, state, belief, observer, buf);
        memcpy(out, buf.data(), buf.size());
    }

    void encode_rules_obs(uint8_t observer, uint8_t* out) const {
        RulesObservation buf;
        encode_rules(board, state.pub, observer, buf);
        memcpy(out, buf.data(), buf.size());
    }

    void encode_legal_mask(uint8_t* out) const {
        MaskBuffer buf;
        encode_mask(decision, buf);
        memcpy(out, buf.data(), buf.size());
    }
};

const char* kind_text(DecisionKind k) {
    return k == DecisionKind::CHANCE ? "a chance decision is pending (use apply_chance)"
                                     : "the game is over";
}

template <class Container>
vector<int> ints(const Container& values) {
    vector<int> out;
    out.reserve(values.size());
    for (const auto x : values) out.push_back(static_cast<int>(x));
    return out;
}

// ---- Game: the Python-facing operations --------------------------------------------------------

optional<int> game_decider(const Game& g) {
    return g.player_to_act() ? seat_or_none(g.decision.player) : nullopt;
}

vector<pair<int, int>> game_legal_actions(const Game& g) {
    vector<pair<int, int>> out;
    if (!g.player_to_act()) return out;
    const int n = count_legal(g.decision.mask, g.decision.phase);
    out.reserve(n);
    for (int i = 0; i < n; ++i) {
        const Action a = nth_legal(g.decision.mask, g.decision.phase, i);
        out.emplace_back(idx(a.type), a.arg);
    }
    return out;
}

Events game_step(Game& g, int64_t type, int64_t arg) {
    if (!g.player_to_act()) {
        throw py::value_error(string("step: no player to act, ") + kind_text(g.decision.kind));
    }
    if (!g.legal(type, arg)) {
        throw py::value_error("illegal action " + action_label(type, arg) + " in phase " +
                              phase_name(g.decision.phase));
    }
    Events events;
    g.act(*to_action(type, arg), &events);
    return events;
}

vector<int64_t> game_chance_weights(const Game& g) {
    vector<int64_t> out;
    if (g.decision.kind != DecisionKind::CHANCE) return out;
    const ChanceDist& c = g.decision.chance;
    out.assign(c.weight.begin(), c.weight.begin() + c.n_outcomes);
    return out;
}

Events game_apply_chance(Game& g, int64_t outcome) {
    if (g.decision.kind != DecisionKind::CHANCE) {
        throw py::value_error("apply_chance: no chance decision is pending");
    }
    const ChanceDist& c = g.decision.chance;
    if (outcome < 0 || outcome >= c.n_outcomes || c.weight[outcome] == 0) {
        throw py::value_error("apply_chance: outcome " + to_string(outcome) +
                              " is impossible (this decision has " + to_string(c.n_outcomes) +
                              " outcomes)");
    }
    Events events;
    g.apply_outcome(static_cast<uint8_t>(outcome), &events);
    return events;
}

pair<int, int> game_greedy_action(const Game& g) {
    if (!g.player_to_act()) {
        throw py::value_error(string("greedy_action: no player to act, ") +
                              kind_text(g.decision.kind));
    }
    const Action a = g.greedy();
    return {idx(a.type), a.arg};
}

py::array_t<uint8_t> game_observation(const Game& g, optional<int64_t> observer) {
    uint8_t who = observer_arg(observer);
    if (who == NONE) {
        if (!g.player_to_act()) {
            throw py::value_error(string("observation: no player to act, ") +
                                  kind_text(g.decision.kind) + "; pass an observer");
        }
        who = g.decision.player;
    }
    py::array_t<uint8_t> out(OBS_SIZE);
    g.encode_obs(who, out.mutable_data());
    return out;
}

py::array_t<float> game_graph_observation(const Game& g, optional<int64_t> observer) {
    uint8_t who = observer_arg(observer);
    if (who == NONE) {
        if (!g.player_to_act()) {
            throw py::value_error(string("graph_observation: no player to act, ") +
                                  kind_text(g.decision.kind) + "; pass an observer");
        }
        who = g.decision.player;
    }
    if (g.board.rules.num_players != 2 || who >= 2) {
        throw py::value_error("graph_observation: the graph encoder is for 2-player games "
                              "(variant dcog1v1) and seats 0, 1");
    }
    py::array_t<float> out(GRAPH_INPUT_SIZE);
    encode_graph(g.board, g.state, g.belief, who, out.mutable_data());
    return out;
}

py::array_t<uint8_t> game_rules_observation(const Game& g, optional<int64_t> observer) {
    uint8_t who = observer_arg(observer);
    if (who == NONE) {
        if (!g.player_to_act()) {
            throw py::value_error(string("rules_observation: no player to act, ") +
                                  kind_text(g.decision.kind) + "; pass an observer");
        }
        who = g.decision.player;
    }
    py::array_t<uint8_t> out(RULES_FEATURES);
    g.encode_rules_obs(who, out.mutable_data());
    return out;
}

// Integer weights of `roller`'s next roll (totals 2..12) in the current state; the next roller
// by default.
vector<int64_t> game_next_roll_weights(const Game& g, optional<int64_t> roller) {
    const uint8_t who = roller ? seat_arg(*roller, "roller") : next_roller(g.board, g.state.pub);
    const ChanceDist c = dice_distribution(g.board, g.state.pub, who);
    return vector<int64_t>(c.weight.begin(), c.weight.begin() + c.n_outcomes);
}

py::dict game_dice_state(const Game& g) {
    const BalancedDice& bd = g.state.pub.balanced;
    py::dict d;
    d["left"] = ints(bd.left);
    d["recent"] = vector<int>(bd.recent.begin(), bd.recent.begin() + bd.n_recent);
    d["sevens"] = ints(bd.sevens);
    d["streak_seat"] = seat_or_none(bd.streak_seat);
    d["streak"] = int{bd.streak};
    vector<int> rolled;
    for (int p = 0; p < NUM_PLAYERS; ++p) {
        if ((bd.rolled >> p) & 1) rolled.push_back(p);
    }
    d["rolled"] = rolled;
    return d;
}

// The whole state as plain Python values (full truth: debugging, tests, differential checks).
py::dict game_state_dict(const Game& g) {
    const PublicState& pub = g.state.pub;
    const HiddenState& hid = g.state.hid;
    py::dict d;
    vector<optional<pair<int, bool>>> vertex;
    for (const uint8_t b : pub.vertex) {
        if (vertex_occupied(b)) {
            vertex.emplace_back(pair<int, bool>{vertex_owner(b), vertex_is_city(b)});
        } else {
            vertex.emplace_back(nullopt);
        }
    }
    d["vertex"] = vertex;
    vector<vector<int>> roads(NUM_PLAYERS);
    for (int p = 0; p < NUM_PLAYERS; ++p) {
        for (int e = 0; e < NUM_EDGES; ++e) {
            if (edge_set_has(pub.roads[p], e)) roads[p].push_back(e);
        }
    }
    d["roads"] = roads;
    d["ply"] = int{pub.ply};
    d["turn"] = int{pub.turn};
    d["bank"] = ints(pub.bank);
    d["hand_size"] = ints(pub.hand_size);
    d["dev_count"] = ints(pub.dev_count);
    d["knights_played"] = ints(pub.knights_played);
    d["public_vp"] = ints(pub.public_vp);
    d["road_len"] = ints(pub.road_len);
    d["pending_discard"] = ints(pub.pending_discard);
    vector<vector<int>> pieces;
    for (const auto& row : pub.pieces_left) pieces.push_back(ints(row));
    d["pieces_left"] = pieces;
    d["dev_deck_remaining"] = int{pub.dev_deck_remaining};
    d["robber"] = int{pub.robber_hex};
    d["current_player"] = int{pub.current_player};
    d["phase"] = pub.phase;
    d["setup_step"] = int{pub.setup_step};
    d["dice"] = int{pub.dice};
    d["longest_road_holder"] = seat_or_none(pub.longest_road_holder);
    d["largest_army_holder"] = seat_or_none(pub.largest_army_holder);
    d["played_dev_this_turn"] = int{pub.played_dev_this_turn};
    d["free_roads"] = int{pub.free_roads};
    d["yop_remaining"] = int{pub.yop_remaining};
    d["discard_floor"] = int{pub.discard_floor};
    d["traded_for"] = int{pub.traded_for};
    d["actions"] = int{pub.actions};
    d["action_capped"] = int{pub.action_capped};
    vector<vector<int>> hands, dev_held;
    for (int p = 0; p < NUM_PLAYERS; ++p) {
        hands.push_back(ints(hid.hands[p]));
        dev_held.push_back(ints(hid.dev_held[p]));
    }
    d["hands"] = hands;
    d["dev_held"] = dev_held;
    d["dev_deck"] = ints(hid.dev_deck);
    d["dev_bought_this_turn"] = ints(hid.dev_bought_this_turn);
    vector<vector<int>> played_by;
    for (int p = 0; p < NUM_PLAYERS; ++p) played_by.push_back(ints(g.belief.dev_played_by[p]));
    d["dev_played_by"] = played_by;
    d["vp_at_turn_end"] = ints(g.belief.vp_at_turn_end);
    return d;
}

// ---- Game from a position ----------------------------------------------------------------------

// d[key] as a C++ value; ValueError naming the key if it is missing or of another type.
template <class T>
T field(const py::dict& d, const char* key) {
    if (!d.contains(key)) throw py::value_error(string("from_position: missing '") + key + "'");
    try {
        return py::cast<T>(d[key]);
    } catch (const py::cast_error&) {
        throw py::value_error(string("from_position: bad value for '") + key + "'");
    }
}

// An integer in [0, 255], and exactly N of them.
uint8_t byte_of(int64_t v, const char* key) {
    if (v < 0 || v > 255) throw py::value_error(string("from_position: '") + key + "' out of range");
    return static_cast<uint8_t>(v);
}
template <size_t N>
array<uint8_t, N> bytes_of(const vector<int64_t>& v, const char* key) {
    if (v.size() != N) {
        throw py::value_error(string("from_position: '") + key + "' needs " + to_string(N) +
                              " entries");
    }
    array<uint8_t, N> out;
    for (size_t i = 0; i < N; ++i) out[i] = byte_of(v[i], key);
    return out;
}
template <size_t N>
array<uint8_t, N> byte_field(const py::dict& d, const char* key) {
    return bytes_of<N>(field<vector<int64_t>>(d, key), key);
}
uint8_t byte_field(const py::dict& d, const char* key) {
    return byte_of(field<int64_t>(d, key), key);
}
uint8_t seat_field(const py::dict& d, const char* key) {
    const auto v = field<optional<int64_t>>(d, key);
    return v ? byte_of(*v, key) : NONE;
}

// See catan_engine.pyi. Counts that follow from others (bank, hand sizes, pieces, public VP, the
// deck, ...) are computed, not read; invariant_violation and belief_violation judge the result.
Game game_from_position(const py::dict& b, const py::dict& d, const py::dict& dice, uint64_t seed,
                        const string& variant) {
    Game g(seed, false, false, variant_arg(variant));
    const int n = g.board.rules.num_players;
    if (n != 2) throw py::value_error("from_position: only for 2-player variants");

    array<HexType, NUM_HEXES> hex_type;
    array<PortType, NUM_PORTS> port_type;
    array<uint8_t, NUM_PORTS> port_edge;
    const auto hexes = byte_field<NUM_HEXES>(b, "hex_type");
    const auto kinds = byte_field<NUM_PORTS>(b, "port_type");
    const auto ports = field<vector<vector<int64_t>>>(b, "ports");
    if (ports.size() != NUM_PORTS) throw py::value_error("from_position: 'ports' needs 9 entries");
    for (int h = 0; h < NUM_HEXES; ++h) hex_type[h] = static_cast<HexType>(hexes[h]);
    for (int p = 0; p < NUM_PORTS; ++p) {
        if (ports[p].empty()) throw py::value_error("from_position: a harbor without an edge");
        port_type[p] = static_cast<PortType>(kinds[p]);
        port_edge[p] = byte_of(ports[p][0], "ports");
    }
    try {
        g.board = board_from_layout(hex_type, byte_field<NUM_HEXES>(b, "token"), port_edge,
                                    port_type, g.variant);
    } catch (const invalid_argument& e) {
        throw py::value_error(string("from_position: ") + e.what());
    }

    g.state = initial_state(g.board);
    g.belief = initial_belief();
    PublicState& pub = g.state.pub;
    HiddenState& hid = g.state.hid;

    const auto vertex = field<vector<optional<pair<int64_t, bool>>>>(d, "vertex");
    const auto roads = field<vector<vector<int64_t>>>(d, "roads");
    const auto hands = field<vector<vector<int64_t>>>(d, "hands");
    const auto held = field<vector<vector<int64_t>>>(d, "dev_held");
    const auto played = field<vector<vector<int64_t>>>(d, "dev_played_by");
    const auto vp_end = field<vector<int64_t>>(d, "vp_at_turn_end");
    const auto road_len = field<vector<int64_t>>(d, "road_len");
    const auto owed = field<vector<int64_t>>(d, "pending_discard");
    const auto seats = static_cast<size_t>(n);
    if (vertex.size() != NUM_VERTICES) {
        throw py::value_error("from_position: 'vertex' needs 54 entries");
    }
    if (min({roads.size(), hands.size(), held.size(), played.size(), vp_end.size(),
             road_len.size(), owed.size()}) < seats) {
        throw py::value_error("from_position: a per-seat entry has fewer than 2 seats");
    }

    const auto take = [](uint8_t& from, int k, const char* what) {
        if (from < k) throw py::value_error(string("from_position: too many ") + what);
        from = static_cast<uint8_t>(from - k);
    };
    pub.longest_road_holder = seat_field(d, "longest_road_holder");
    pub.largest_army_holder = seat_field(d, "largest_army_holder");
    for (int v = 0; v < NUM_VERTICES; ++v) {
        if (!vertex[v]) continue;
        const auto [owner, city] = *vertex[v];
        if (owner < 0 || owner >= n) throw py::value_error("from_position: a building of no seat");
        const auto p = static_cast<uint8_t>(owner);
        pub.vertex[v] = city ? make_city(p) : make_settlement(p);
        take(pub.pieces_left[p][city ? PIECE_CITY : PIECE_SETTLEMENT], 1, "buildings");
        pub.public_vp[p] = static_cast<uint8_t>(pub.public_vp[p] + (city ? 2 : 1));
    }
    for (int p = 0; p < n; ++p) {
        for (const int64_t e : roads[p]) {
            if (e < 0 || e >= NUM_EDGES || edge_set_has(pub.roads[p], static_cast<int>(e))) {
                throw py::value_error("from_position: a road on no edge, or twice");
            }
            edge_set_add(pub.roads[p], static_cast<int>(e));
            take(pub.pieces_left[p][PIECE_ROAD], 1, "roads");
        }
        hid.hands[p] = bytes_of<NUM_RES>(hands[p], "hands");
        hid.dev_held[p] = bytes_of<NUM_DEV>(held[p], "dev_held");
        const auto out = bytes_of<NUM_DEV>(played[p], "dev_played_by");
        int cards = 0, devs = 0;
        for (int r = 0; r < NUM_RES; ++r) {
            take(pub.bank[r], hid.hands[p][r], "cards of a resource");
            cards += hid.hands[p][r];
        }
        for (int c = 0; c < NUM_DEV; ++c) {
            take(hid.dev_deck[c], hid.dev_held[p][c] + out[c], "development cards of a type");
            take(pub.dev_deck_remaining, hid.dev_held[p][c] + out[c], "development cards");
            devs += hid.dev_held[p][c];
            g.belief.dev_played[c] = static_cast<uint8_t>(g.belief.dev_played[c] + out[c]);
        }
        g.belief.dev_played_by[p] = out;
        g.belief.vp_at_turn_end[p] = byte_of(vp_end[p], "vp_at_turn_end");
        // Every card that enters or leaves a hand is seen by both players (graph_encode.h).
        for (auto& row : g.belief.hand) row[p].known = hid.hands[p];
        pub.hand_size[p] = static_cast<uint8_t>(cards);
        pub.dev_count[p] = static_cast<uint8_t>(devs);
        pub.knights_played[p] = out[idx(DevCard::KNIGHT)];
        pub.road_len[p] = byte_of(road_len[p], "road_len");
        pub.pending_discard[p] = byte_of(owed[p], "pending_discard");
        pub.public_vp[p] = static_cast<uint8_t>(pub.public_vp[p] +
                                                (pub.longest_road_holder == p ? 2 : 0) +
                                                (pub.largest_army_holder == p ? 2 : 0));
    }
    hid.dev_bought_this_turn = byte_field<NUM_DEV>(d, "dev_bought_this_turn");
    for (const uint8_t c : hid.dev_bought_this_turn) {
        g.belief.bought_this_turn = static_cast<uint8_t>(g.belief.bought_this_turn + c);
    }

    pub.phase = field<Phase>(d, "phase");
    switch (pub.phase) {
        case Phase::SETUP:
        case Phase::ROLL:
        case Phase::DISCARD:
        case Phase::MOVE_ROBBER:
        case Phase::MAIN:
        case Phase::ROAD_BUILDING: break;
        default: throw py::value_error("from_position: a position must be at the start of a move");
    }
    pub.current_player = byte_field(d, "current_player");
    const auto turn = field<int64_t>(d, "turn"), actions = field<int64_t>(d, "actions");
    if (turn < 0 || turn > 65535 || actions < 0 || actions > 65535) {
        throw py::value_error("from_position: 'turn' or 'actions' out of range");
    }
    pub.turn = static_cast<uint16_t>(turn);
    pub.actions = static_cast<uint16_t>(actions);
    pub.ply = pub.actions;
    pub.setup_step = byte_field(d, "setup_step");
    pub.dice = byte_field(d, "dice");
    pub.robber_hex = byte_field(d, "robber");
    pub.played_dev_this_turn = byte_field(d, "played_dev_this_turn");
    pub.free_roads = byte_field(d, "free_roads");
    pub.traded_for = byte_field(d, "traded_for");

    BalancedDice& bd = pub.balanced;
    bd.left = byte_field<11>(dice, "left");
    const auto recent = field<vector<int64_t>>(dice, "recent");
    if (recent.size() > bd.recent.size()) {
        throw py::value_error("from_position: 'recent' has more than 5 rolls");
    }
    bd.n_recent = static_cast<uint8_t>(recent.size());
    for (size_t i = 0; i < recent.size(); ++i) bd.recent[i] = byte_of(recent[i], "recent");
    const auto sevens = field<vector<int64_t>>(dice, "sevens");
    if (sevens.size() < seats) throw py::value_error("from_position: 'sevens' needs 2 seats");
    for (int p = 0; p < n; ++p) bd.sevens[p] = byte_of(sevens[p], "sevens");
    bd.streak_seat = seat_field(dice, "streak_seat");
    bd.streak = byte_field(dice, "streak");
    for (const int64_t p : field<vector<int64_t>>(dice, "rolled")) {
        bd.rolled = static_cast<uint8_t>(bd.rolled | (1u << seat_arg(p, "rolled")));
    }

    if (pub.phase == Phase::SETUP && pub.setup_step % 2 == 1) {
        // setup_decision relies on the settlement this road starts from.
        const Topology& topo = topology();
        bool found = false;
        for (int v = 0; v < NUM_VERTICES; ++v) {
            if (pub.current_player >= n || pub.vertex[v] != make_settlement(pub.current_player)) {
                continue;
            }
            const EdgeSet &inc = topo.vertex_edge_mask[v], &own = pub.roads[pub.current_player];
            found = found || ((inc[0] & own[0]) | (inc[1] & own[1])) == 0;
        }
        if (!found) throw py::value_error("from_position: no settlement to start a setup road from");
    }
    if (const char* why = invariant_violation(g.board, g.state)) {
        throw py::value_error(string("from_position: ") + why);
    }
    if (const char* why = belief_violation(g.board, g.belief, g.state)) {
        throw py::value_error(string("from_position: ") + why);
    }
    g.decision = next_decision(g.board, g.state);
    return g;
}

vector<int> game_traded_for(const Game& g) {
    vector<int> out;
    for (int r = 0; r < NUM_RES; ++r) {
        if ((g.state.pub.traded_for >> r) & 1) out.push_back(r);
    }
    return out;
}

py::array_t<uint8_t> game_mask(const Game& g) {
    py::array_t<uint8_t> out(MASK_SIZE);
    g.encode_legal_mask(out.mutable_data());
    return out;
}

string game_describe(const Game& g, int64_t type, int64_t arg) {
    if (!g.player_to_act()) {
        throw py::value_error(string("describe: no player to act, ") + kind_text(g.decision.kind));
    }
    const optional<Action> a = to_action(type, arg);
    if (!a || arg >= head_size(param_head(g.decision.phase, a->type))) {
        throw py::value_error("describe: no such action " + action_label(type, arg));
    }
    return describe_action(*a, g.decision.phase, g.decision.player, g.board.rules.num_players);
}

string game_render(const Game& g, optional<int64_t> observer, bool vertex_ids, bool edge_ids) {
    return render_state(g.board, g.state, observer_arg(observer), {vertex_ids, edge_ids});
}

py::dict game_board(const Game& g) {
    py::dict d;
    d["hex_type"] = ints(g.board.hex_type);
    d["token"] = ints(g.board.token);
    d["port_type"] = ints(g.board.port_type);
    vector<tuple<int, int, int, int>> ports;
    for (const PortSlot& p : g.board.ports) ports.emplace_back(p.edge, p.v0, p.v1, p.hex);
    d["ports"] = ports;
    vector<optional<int>> vertex_port;
    for (const uint8_t t : g.board.vertex_port) vertex_port.push_back(seat_or_none(t));
    d["vertex_port"] = vertex_port;
    d["robber"] = int{g.state.pub.robber_hex};
    return d;
}

vector<int> game_vp(const Game& g) {
    vector<int> out;
    for (int p = 0; p < NUM_PLAYERS; ++p) out.push_back(final_vp(g.state, p));
    return out;
}

// ---- Events ----------------------------------------------------------------------------------

string event_describe(const Event& e, optional<int64_t> observer) {
    return describe_event(e, observer_arg(observer));
}

string event_repr(const Event& e) {
    const auto seat = [](uint8_t p) { return p == NONE ? string("None") : to_string(p); };
    const string type = py::str(py::cast(e.type).attr("name"));
    return "Event(type=EventType." + type + ", player=" + seat(e.player) +
           ", target=" + seat(e.target) + ", a=" + to_string(e.a) + ", b=" + to_string(e.b) + ")";
}

// ---- Static data -----------------------------------------------------------------------------

// Fixed board geometry (topology.h) as nested lists; NONE padding is dropped.
py::dict topology_dict() {
    const Topology& t = topology();
    const auto unpadded = [](const auto& row) {
        vector<int> out;
        for (const uint8_t x : row) {
            if (x != NONE) out.push_back(x);
        }
        return out;
    };
    const auto rows = [&](const auto& table) {
        vector<vector<int>> out;
        for (const auto& row : table) out.push_back(unpadded(row));
        return out;
    };

    vector<pair<int, int>> hex_coord;
    for (const HexCoord& c : t.hex_coord) hex_coord.emplace_back(c.q, c.r);

    vector<vector<optional<int>>> hex_neighbors;
    for (const auto& row : t.hex_neighbors) {
        vector<optional<int>> r;
        for (const uint8_t x : row) r.push_back(seat_or_none(x));
        hex_neighbors.push_back(r);
    }

    vector<vector<int>> hex_vertices, hex_edges;
    for (int h = 0; h < NUM_HEXES; ++h) {
        hex_vertices.push_back(ints(t.hex_vertices[h]));
        hex_edges.push_back(ints(t.hex_edges[h]));
    }
    vector<pair<int, int>> edge_vertices;
    for (const auto& e : t.edge_vertices) edge_vertices.emplace_back(e[0], e[1]);
    vector<tuple<int, int, int, int>> port_slots;
    for (const PortSlot& p : t.port_slots) port_slots.emplace_back(p.edge, p.v0, p.v1, p.hex);

    py::dict d;
    d["hex_coord"] = hex_coord;
    d["hex_vertices"] = hex_vertices;
    d["hex_edges"] = hex_edges;
    d["hex_neighbors"] = hex_neighbors;
    d["vertex_hexes"] = rows(t.vertex_hexes);
    d["vertex_vertices"] = rows(t.vertex_vertices);
    d["vertex_edges"] = rows(t.vertex_edges);
    d["edge_vertices"] = edge_vertices;
    d["port_slots"] = port_slots;
    vector<tuple<int, int, int, int>> coast;
    for (const PortSlot& p : t.coast) coast.emplace_back(p.edge, p.v0, p.v1, p.hex);
    d["coast"] = coast;
    d["port_slot_coast"] = ints(t.port_slot_coast);
    return d;
}

py::dict obs_sections() {
    py::dict d;
    for (const ObsSection& s : OBS_SECTIONS) d[s.name] = py::make_tuple(s.offset, s.rows, s.width);
    return d;
}

py::dict mask_sections() {
    py::dict d;
    const auto add = [&](const char* name, int offset, int size) {
        d[name] = py::make_tuple(offset, size);
    };
    add("type", MASK_TYPE, NUM_ACTION_TYPES);
    add("settlement", MASK_SETTLEMENT, NUM_VERTICES);
    add("city", MASK_CITY, NUM_VERTICES);
    add("edge", MASK_EDGE, NUM_EDGES);
    add("tile", MASK_TILE, NUM_HEXES);
    add("devcard", MASK_DEVCARD, NUM_DEV);
    add("player", MASK_PLAYER, 3);
    add("resource", MASK_RESOURCE, NUM_RES);
    return d;
}

uint32_t random_below_arg(uint64_t seed, uint64_t stream, uint64_t index, int64_t bound) {
    if (bound < 1 || bound > UINT32_MAX) {
        throw py::value_error("random_below: bound must be in 1..2^32-1, got " + to_string(bound));
    }
    return random_below(seed, stream, index, static_cast<uint32_t>(bound));
}

// ---- VecGames --------------------------------------------------------------------------------

using IntArray = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

// A length-n integer vector from any integer ndarray or sequence of ints; ValueError otherwise
// (floats and bools are rejected rather than truncated).
IntArray int_vector(py::handle h, const char* name, py::ssize_t n) {
    const py::array a = py::array::ensure(h);
    const string want = string(name) + " must be an integer array of shape (" + to_string(n) + ",)";
    if (!a || a.ndim() != 1 || a.shape(0) != n) throw py::value_error(want);
    const char kind = a.dtype().kind();
    if (kind != 'i' && kind != 'u') throw py::value_error(want);
    return IntArray::ensure(a);
}

// n games that always wait on a PLAYER decision. A game that ends is reported and restarted at
// once on the next unused seed.
class VecGames {
public:
    VecGames(py::ssize_t n, uint64_t first_seed, bool standard, Variant variant)
        : next_seed_(first_seed + n) {
        if (n < 1) throw py::value_error("VecGames: n must be at least 1, got " + to_string(n));
        games_.reserve(n);
        for (py::ssize_t i = 0; i < n; ++i) {
            games_.emplace_back(first_seed + i, standard, true, variant);
        }
    }

    py::ssize_t n() const { return static_cast<py::ssize_t>(games_.size()); }

    py::array_t<uint64_t> seeds() const {
        py::array_t<uint64_t> out(n());
        lock_guard<mutex> lock(mu_);
        for (py::ssize_t i = 0; i < n(); ++i) out.mutable_data()[i] = games_[i].seed;
        return out;
    }

    py::tuple observe() const {
        py::array_t<uint8_t> obs(vector<py::ssize_t>{n(), OBS_SIZE});
        py::array_t<uint8_t> mask(vector<py::ssize_t>{n(), MASK_SIZE});
        py::array_t<int8_t> decider(n());
        uint8_t* const op = obs.mutable_data();
        uint8_t* const mp = mask.mutable_data();
        int8_t* const dp = decider.mutable_data();
        {
            py::gil_scoped_release nogil;
            lock_guard<mutex> lock(mu_);
            for (size_t i = 0; i < games_.size(); ++i) {
                const Game& g = games_[i];
                if (g.player_to_act()) {
                    dp[i] = static_cast<int8_t>(g.decision.player);
                    g.encode_obs(g.decision.player, op + i * OBS_SIZE);
                } else {  // unreachable: slots always wait on a player
                    dp[i] = -1;
                    memset(op + i * OBS_SIZE, 0, OBS_SIZE);
                }
                g.encode_legal_mask(mp + i * MASK_SIZE);
            }
        }
        return py::make_tuple(obs, mask, decider);
    }

    // Each game's rules block for its decider, (n, RULES_FEATURES).
    py::array_t<uint8_t> rules_observations() const {
        py::array_t<uint8_t> out(vector<py::ssize_t>{n(), RULES_FEATURES});
        uint8_t* const op = out.mutable_data();
        {
            py::gil_scoped_release nogil;
            lock_guard<mutex> lock(mu_);
            for (size_t i = 0; i < games_.size(); ++i) {
                const Game& g = games_[i];
                if (g.player_to_act()) {
                    g.encode_rules_obs(g.decision.player, op + i * RULES_FEATURES);
                } else {
                    memset(op + i * RULES_FEATURES, 0, RULES_FEATURES);
                }
            }
        }
        return out;
    }

    py::tuple step(py::handle types, py::handle args) {
        const IntArray t = int_vector(types, "types", n());
        const IntArray a = int_vector(args, "args", n());
        py::array_t<bool> done(n());
        py::array_t<int8_t> winner(n());
        py::array_t<uint8_t> vp(vector<py::ssize_t>{n(), NUM_PLAYERS});
        py::array_t<uint16_t> turns(n());
        const Out out{done.mutable_data(), winner.mutable_data(), vp.mutable_data(),
                      turns.mutable_data()};

        int64_t bad = -1;
        {
            py::gil_scoped_release nogil;
            lock_guard<mutex> lock(mu_);
            bad = step_all(t.data(), a.data(), out);
        }
        if (bad >= 0) {
            throw py::value_error("step: illegal action " +
                                  action_label(t.data()[bad], a.data()[bad]) + " in game " +
                                  to_string(bad));
        }
        return py::make_tuple(done, winner, vp, turns);
    }

    py::tuple greedy_actions() const {
        py::array_t<uint8_t> types(n());
        py::array_t<uint8_t> args(n());
        uint8_t* const tp = types.mutable_data();
        uint8_t* const ap = args.mutable_data();
        {
            py::gil_scoped_release nogil;
            lock_guard<mutex> lock(mu_);
            for (size_t i = 0; i < games_.size(); ++i) {
                const Action act = games_[i].greedy();
                tp[i] = static_cast<uint8_t>(act.type);
                ap[i] = act.arg;
            }
        }
        return py::make_tuple(types, args);
    }

    Game game(int64_t i) const {
        if (i < 0 || i >= n()) {
            throw py::value_error("game: index must be in 0.." + to_string(n() - 1) + ", got " +
                                  to_string(i));
        }
        lock_guard<mutex> lock(mu_);
        return games_[i];
    }

private:
    // Raw outputs of one step, one entry (or four VP bytes) per game.
    struct Out {
        bool* done;
        int8_t* winner;
        uint8_t* vp;
        uint16_t* turns;
    };

    // Checks every action, then applies them; returns the first illegal game's index (nothing
    // changed) or -1. Games that end are recorded in `out` and restarted on the next seed, in
    // game order.
    int64_t step_all(const int64_t* types, const int64_t* args, const Out& out) {
        for (size_t i = 0; i < games_.size(); ++i) {
            if (!games_[i].legal(types[i], args[i])) return static_cast<int64_t>(i);
        }
        memset(out.done, 0, games_.size() * sizeof(bool));
        memset(out.winner, 0xFF, games_.size());  // -1: no winner yet
        memset(out.vp, 0, games_.size() * NUM_PLAYERS);
        memset(out.turns, 0, games_.size() * sizeof(uint16_t));

        for (size_t i = 0; i < games_.size(); ++i) {
            Game& g = games_[i];
            g.act(*to_action(types[i], args[i]), nullptr);
            if (g.decision.kind != DecisionKind::TERMINAL) continue;
            out.done[i] = true;
            out.winner[i] = g.winner == NONE ? int8_t{-1} : static_cast<int8_t>(g.winner);
            for (int p = 0; p < NUM_PLAYERS; ++p) {
                out.vp[i * NUM_PLAYERS + p] = static_cast<uint8_t>(final_vp(g.state, p));
            }
            out.turns[i] = g.state.pub.turn;
            g.restart(next_seed_++);
        }
        return -1;
    }

    vector<Game> games_;
    uint64_t next_seed_;
    // The GIL is released while stepping and encoding, so two Python threads could otherwise
    // work on the same VecGames at once. Never held while waiting for the GIL.
    mutable mutex mu_;
};

// ---- Module ----------------------------------------------------------------------------------

template <class E>
void bind_enum(py::module_& m, const char* name, const vector<pair<const char*, E>>& values) {
    py::native_enum<E> e(m, name, "enum.IntEnum");
    for (const auto& [label, value] : values) e.value(label, value);
    e.finalize();
}

void bind_enums(py::module_& m) {
    using A = ActionType;
    bind_enum<A>(m, "ActionType",
                 {{"ROLL", A::ROLL}, {"BUILD_ROAD", A::BUILD_ROAD},
                  {"BUILD_SETTLEMENT", A::BUILD_SETTLEMENT}, {"BUILD_CITY", A::BUILD_CITY},
                  {"BUY_DEV", A::BUY_DEV}, {"PLAY_DEV", A::PLAY_DEV},
                  {"BANK_EXCHANGE", A::BANK_EXCHANGE}, {"MOVE_ROBBER", A::MOVE_ROBBER},
                  {"STEAL", A::STEAL}, {"DISCARD", A::DISCARD}, {"END_TURN", A::END_TURN},
                  {"PROPOSE_TRADE", A::PROPOSE_TRADE}, {"RESPOND_TRADE", A::RESPOND_TRADE}});
    using P = Phase;
    bind_enum<P>(m, "Phase",
                 {{"SETUP", P::SETUP}, {"ROLL", P::ROLL}, {"DISCARD", P::DISCARD},
                  {"MOVE_ROBBER", P::MOVE_ROBBER}, {"STEAL", P::STEAL}, {"MAIN", P::MAIN},
                  {"ROAD_BUILDING", P::ROAD_BUILDING}, {"YOP_PICK", P::YOP_PICK},
                  {"MONOPOLY_PICK", P::MONOPOLY_PICK}, {"EXCHANGE_RECV", P::EXCHANGE_RECV},
                  {"TERMINAL", P::TERMINAL}});
    using R = Resource;
    bind_enum<R>(m, "Resource",
                 {{"BRICK", R::BRICK}, {"LUMBER", R::LUMBER}, {"WOOL", R::WOOL},
                  {"GRAIN", R::GRAIN}, {"ORE", R::ORE}});
    using D = DevCard;
    bind_enum<D>(m, "DevCard",
                 {{"KNIGHT", D::KNIGHT}, {"VICTORY_POINT", D::VICTORY_POINT},
                  {"ROAD_BUILDING", D::ROAD_BUILDING}, {"YEAR_OF_PLENTY", D::YEAR_OF_PLENTY},
                  {"MONOPOLY", D::MONOPOLY}});
    using K = DecisionKind;
    bind_enum<K>(m, "DecisionKind",
                 {{"PLAYER", K::PLAYER}, {"CHANCE", K::CHANCE}, {"TERMINAL", K::TERMINAL}});
    using T = EventType;
    bind_enum<T>(m, "EventType",
                 {{"SETTLEMENT_BUILT", T::SETTLEMENT_BUILT}, {"CITY_BUILT", T::CITY_BUILT},
                  {"ROAD_BUILT", T::ROAD_BUILT}, {"GAIN", T::GAIN}, {"SPEND", T::SPEND},
                  {"DISCARD", T::DISCARD}, {"DICE_ROLLED", T::DICE_ROLLED},
                  {"ROBBER_MOVED", T::ROBBER_MOVED}, {"STEAL", T::STEAL},
                  {"DEV_BOUGHT", T::DEV_BOUGHT}, {"DEV_PLAYED", T::DEV_PLAYED},
                  {"MONOPOLY", T::MONOPOLY}, {"LONGEST_ROAD", T::LONGEST_ROAD},
                  {"LARGEST_ARMY", T::LARGEST_ARMY}, {"TURN_ENDED", T::TURN_ENDED},
                  {"GAME_OVER", T::GAME_OVER}});
}

void bind_event(py::module_& m) {
    py::class_<Event>(m, "Event", "One thing that happened, carrying the full truth.")
        .def_property_readonly("type", [](const Event& e) { return e.type; })
        .def_property_readonly("player", [](const Event& e) { return seat_or_none(e.player); })
        .def_property_readonly("target", [](const Event& e) { return seat_or_none(e.target); })
        .def_property_readonly("a", [](const Event& e) { return int{e.a}; })
        .def_property_readonly("b", [](const Event& e) { return int{e.b}; })
        .def("describe", event_describe, py::arg("observer") = py::none(),
             "describe_event: hides a steal's resource / a bought card from other observers.")
        .def("__str__", [](const Event& e) { return event_describe(e, nullopt); })
        .def("__repr__", event_repr);
}

void bind_game(py::module_& m) {
    py::class_<Game>(m, "Game",
                     "One game: board, full state, every observer's belief, and the seed for "
                     "chance.")
        .def(py::init([](uint64_t seed, bool standard, bool auto_chance, const string& variant) {
                 return Game(seed, standard, auto_chance, variant_arg(variant));
             }),
             py::arg("seed"), py::arg("standard_board") = false, py::arg("auto_chance") = true,
             py::arg("variant") = "standard")
        .def_property_readonly("seed", [](const Game& g) { return g.seed; })
        .def_property_readonly("variant", [](const Game& g) { return variant_name(g.variant); })
        .def_property_readonly("rules", [](const Game& g) { return rules_dict(g.board.rules); })
        .def_property_readonly("num_players",
                               [](const Game& g) { return int{g.board.rules.num_players}; })
        // state
        .def_property_readonly("kind", [](const Game& g) { return g.decision.kind; })
        .def_property_readonly("phase", [](const Game& g) { return g.state.pub.phase; })
        .def_property_readonly("decider", game_decider)
        .def_property_readonly("current_player",
                               [](const Game& g) { return int{g.state.pub.current_player}; })
        .def_property_readonly("turn", [](const Game& g) { return int{g.state.pub.turn}; })
        .def_property_readonly("ply", [](const Game& g) { return int{g.state.pub.ply}; })
        .def_property_readonly(
            "done", [](const Game& g) { return g.decision.kind == DecisionKind::TERMINAL; })
        .def_property_readonly("winner", [](const Game& g) { return seat_or_none(g.winner); })
        .def_property_readonly("public_vp",
                               [](const Game& g) { return ints(g.state.pub.public_vp); })
        .def_property_readonly("vp", game_vp)
        .def_property_readonly("capped",
                               [](const Game& g) { return ended_by_cap(g.board, g.state.pub); })
        .def_property_readonly("actions", [](const Game& g) { return int{g.state.pub.actions}; })
        .def_property_readonly("bank", [](const Game& g) { return ints(g.state.pub.bank); })
        .def_property_readonly("traded_for", game_traded_for)
        .def("dice_state", game_dice_state)
        .def("state_dict", game_state_dict)
        .def("robber_protected",
             [](const Game& g, int64_t p) {
                 return robber_protected(g.board, g.state.pub, seat_arg(p, "player"));
             },
             py::arg("player"))
        .def("hand",
             [](const Game& g, int64_t p) {
                 return ints(g.state.hid.hands[seat_arg(p, "player")]);
             },
             py::arg("player"))
        .def("dev_cards",
             [](const Game& g, int64_t p) {
                 return ints(g.state.hid.dev_held[seat_arg(p, "player")]);
             },
             py::arg("player"))
        .def("board", game_board)
        // acting
        .def_static("from_position", game_from_position, py::arg("board"), py::arg("state"),
                    py::arg("dice"), py::arg("seed") = 0, py::arg("variant") = "dcog1v1")

        .def("legal_actions", game_legal_actions)
        .def("is_legal", &Game::legal, py::arg("type"), py::arg("arg") = 0)
        .def("step", game_step, py::arg("type"), py::arg("arg") = 0)
        .def("chance_weights", game_chance_weights)
        .def("next_roll_weights", game_next_roll_weights, py::arg("roller") = py::none())
        .def("apply_chance", game_apply_chance, py::arg("outcome"))
        .def("greedy_action", game_greedy_action)
        // network input
        .def("observation", game_observation, py::arg("observer") = py::none())
        .def("rules_observation", game_rules_observation, py::arg("observer") = py::none())
        .def("graph_observation", game_graph_observation, py::arg("observer") = py::none())
        .def("mask", game_mask)
        // text
        .def("describe", game_describe, py::arg("type"), py::arg("arg") = 0)
        .def("render", game_render, py::arg("observer") = py::none(),
             py::arg("vertex_ids") = false, py::arg("edge_ids") = false)
        .def("__str__", [](const Game& g) { return game_render(g, nullopt, false, false); })
        // misc
        .def("copy", [](const Game& g) { return g; })
        .def("state_hash", [](const Game& g) { return state_hash(g.state); });
}

// ---- GraphPlayer: a GraphNet (raw or with search) choosing a Game's move --------------------------

// The network player (players.h NetworkPlayer) or the search player (search.h, SO-ISMCTS over
// the seat's belief) behind a GraphEvaluator, for Python drivers that play one Game at a time
// (tools/h2h.py). Both read only what the decider may know (encode_graph; Search copies out the
// public state, the searcher's own cards and its belief row), so the true Game can be handed in.
class GraphPlayer {
public:
    GraphPlayer(shared_ptr<GraphNet> net, int simulations, bool sample, int determinizations,
                double c_puct, double temperature, const string& opponents, const string& leaf,
                const string& values, const string& chance, bool legacy_features,
                const string& root, int gumbel_m, double gumbel_scale, double c_visit, double c_scale,
                bool early_stop, int max_simulations, double extend_ratio, bool plan,
                int plan_candidates, int plan_screen, int plan_confirm, int plan_turns,
                double plan_z, double plan_min_gain, bool check, py::object check_forward,
                int check_local, int check_threads)
        : net_(std::move(net)), eval_(make_eval(*net_, legacy_features)) {
        if (simulations < 0) throw py::value_error("GraphPlayer: simulations must be >= 0");
        if (plan && simulations < 2) {
            throw py::value_error("GraphPlayer: the opening planner needs simulations >= 2");
        }
        if (check && simulations < 2) {
            throw py::value_error("GraphPlayer: the move check needs simulations >= 2");
        }
        if (simulations >= 2) {
            SearchConfig c;
            c.simulations = simulations;
            c.determinizations = determinizations;
            c.c_puct = c_puct;
            c.temperature = temperature;
            if (opponents == "network") {
                c.opponents = OpponentModel::NETWORK;
            } else if (opponents == "policy") {
                c.opponents = OpponentModel::POLICY;
            } else if (opponents == "greedy") {
                c.opponents = OpponentModel::GREEDY;
            } else {
                throw py::value_error("GraphPlayer: opponents must be network, policy or greedy");
            }
            try {
                c.values = leaf_values_from(values);
                c.chance = chance_mode_from(chance);
                c.root = root_mode_from(root);
            } catch (const invalid_argument& e) {
                throw py::value_error(string("GraphPlayer: ") + e.what());
            }
            c.gumbel_m = gumbel_m;
            c.gumbel_scale = gumbel_scale;
            c.c_visit = c_visit;
            c.c_scale = c_scale;
            c.early_stop = early_stop;
            c.max_simulations = max_simulations;
            c.extend_ratio = extend_ratio;
            OpeningConfig o;
            o.enabled = plan;
            o.candidates = plan_candidates;
            o.screen = plan_screen;
            o.confirm = plan_confirm;
            o.turns = plan_turns;
            o.z = plan_z;
            o.min_gain = plan_min_gain;
            if (leaf == "value") {
                c.leaf = Leaf::VALUE;
            } else if (leaf == "greedy-rollout") {
                c.leaf = Leaf::GREEDY_ROLLOUT;
            } else if (leaf == "net-rollout") {
                c.leaf = Leaf::NETWORK_ROLLOUT;
            } else {
                throw py::value_error(
                    "GraphPlayer: leaf must be value, greedy-rollout or net-rollout");
            }
            try {
                search_ = make_unique<SearchPlayer>(*eval_, c, o);
                if (check) {
                    MoveCheckConfig m;
                    m.local_sixteenths = check_local;
                    m.threads = check_threads;
                    check_forward_ = std::move(check_forward);
                    if (!check_forward_.is_none()) {
                        m.forward = catan_bind::batch_forward(
                            check_forward_, eval_->mask_layout().size(), "GraphPlayer");
                    }
                    check_ = make_unique<MoveCheck>(*eval_, m);
                    search_->set_review(check_.get());
                }
            } catch (const invalid_argument& e) {
                throw py::value_error(e.what());
            }
        } else {
            net_player_ = make_unique<NetworkPlayer>(*eval_, sample);
        }
    }

    // The decider's move as (type, arg); rng seeds the search / the sampled move.
    pair<int, int> choose(const Game& g, uint64_t rng) {
        if (!g.player_to_act()) {
            throw py::value_error(string("GraphPlayer.choose: no player to act, ") +
                                  kind_text(g.decision.kind));
        }
        if (g.board.rules.num_players != 2) {
            throw py::value_error("GraphPlayer: the graph encoder is for dcog1v1 games");
        }
        Action a;
        {
            py::gil_scoped_release nogil;
            a = search_ ? search_->choose_with_belief(g.board, g.state, g.belief, g.decision, rng)
                        : net_player_->choose_with_belief(g.board, g.state, g.belief,
                                                          g.decision, rng);
        }
        return {idx(a.type), a.arg};
    }

    // The latest searched decision (SearchResult), root moves in legal order.
    py::dict last_search() const {
        if (!search_ || search_->stats().searched == 0) {
            throw py::value_error("GraphPlayer.last_search: nothing searched yet");
        }
        const SearchResult& r = search_->last();
        py::list root;
        for (const RootMove& m : r.root) {
            py::dict d;
            d["action"] = py::make_tuple(idx(m.action.type), static_cast<int>(m.action.arg));
            d["visits"] = m.visits;
            d["prior"] = m.prior;
            d["log_prior"] = m.log_prior;
            d["q"] = m.q;
            d["policy"] = m.policy;
            root.append(d);
        }
        py::dict out;
        out["action"] = py::make_tuple(idx(r.action.type), static_cast<int>(r.action.arg));
        out["simulations"] = r.simulations;
        out["evaluations"] = r.evaluations;
        out["root_value"] = r.root_value;
        out["root"] = root;
        out["plan"] = py::none();
        if (const OpeningPlan* p = search_->last_plan()) {
            const auto move = [](Action a) {
                return py::make_tuple(idx(a.type), static_cast<int>(a.arg));
            };
            py::dict d;
            d["action"] = move(p->action);
            d["challenger"] = move(p->challenger);
            d["overridden"] = p->overridden;
            d["gain"] = p->gain;
            d["std_error"] = p->std_error;
            d["samples"] = p->samples;
            d["evaluations"] = p->evaluations;
            out["plan"] = d;
        }
        out["check"] = py::none();
        if (const ReviewedMove* p = search_->last_review()) {
            const auto move = [](Action a) {
                return py::make_tuple(idx(a.type), static_cast<int>(a.arg));
            };
            py::dict d;
            d["action"] = move(p->action);
            d["challenger"] = move(p->challenger);
            d["overridden"] = p->overridden;
            d["gain"] = p->gain;
            d["std_error"] = p->std_error;
            d["samples"] = p->samples;
            d["evaluations"] = p->evaluations;
            out["check"] = d;
        }
        return out;
    }

    py::dict stats() const {
        const PlayerStats& s = search_ ? search_->stats() : net_player_->stats();
        py::dict d;
        d["decisions"] = s.decisions;
        d["searched"] = s.searched;
        d["simulations"] = s.simulations;
        d["evaluations"] = s.evaluations;
        d["planned"] = s.planned;
        d["overrides"] = s.overrides;
        d["reviewed"] = s.reviewed;
        d["replaced"] = s.replaced;
        d["review_rows"] = s.review_rows;
        d["seconds"] = s.seconds;
        return d;
    }

private:
    static unique_ptr<GraphEvaluator> make_eval(const GraphNet& net, bool legacy_features) {
        try {
            return make_unique<GraphEvaluator>(net, legacy_features);
        } catch (const invalid_argument& e) {
            throw py::value_error(e.what());
        }
    }

    shared_ptr<GraphNet> net_;
    unique_ptr<GraphEvaluator> eval_;
    py::object check_forward_ = py::none();
    unique_ptr<MoveCheck> check_;
    unique_ptr<SearchPlayer> search_;
    unique_ptr<NetworkPlayer> net_player_;
};

// graph_playouts: selfplay/playout.h over a list of Games (see catan_engine.pyi).
py::dict graph_playouts(const shared_ptr<GraphNet>& net, const vector<const Game*>& games,
                        const vector<vector<pair<int64_t, int64_t>>>& first,
                        const vector<uint64_t>& streams, int samples, int first_sample,
                        uint64_t seed, const vector<int>& horizons, bool to_end, int simulations,
                        bool early_stop, int threads, int batch, const py::object& forward,
                        int max_batch, int record) {
    if (!net) throw py::value_error("graph_playouts: net is None");
    if (first.size() != games.size() || streams.size() != games.size()) {
        throw py::value_error("graph_playouts: games, first and streams must have equal lengths");
    }
    vector<PlayoutJob> jobs(games.size());
    for (size_t i = 0; i < games.size(); ++i) {
        if (!games[i] || !games[i]->player_to_act()) {
            throw py::value_error("graph_playouts: every game needs a player to act");
        }
        const Game& g = *games[i];
        jobs[i] = {&g.board, g.state, g.belief, g.decision.player, {}, streams[i]};
        for (const auto& [type, arg] : first[i]) {
            const optional<Action> a = to_action(type, arg);
            if (!a) throw py::value_error("graph_playouts: no such move " + action_label(type, arg));
            jobs[i].first.push_back(*a);
        }
    }
    PlayoutResults r;
    py::ssize_t shape[3] = {static_cast<py::ssize_t>(jobs.size()), samples,
                            static_cast<py::ssize_t>(horizons.size())};
    try {
        const GraphEvaluator eval(*net);
        PlayoutOptions o;
        o.samples = samples;
        o.first_sample = first_sample;
        o.seed = seed;
        o.horizons = horizons;
        o.to_end = to_end;
        o.record = record;
        o.search.simulations = simulations;
        o.search.early_stop = early_stop && simulations >= 2;
        o.threads = min(threads, 1024);
        o.batch = min(batch, 4096);
        o.max_batch = max_batch;
        if (!forward.is_none()) {
            o.forward =
                catan_bind::batch_forward(forward, eval.mask_layout().size(), "graph_playouts");
        }
        py::gil_scoped_release nogil;
        r = run_playouts(eval, jobs, o);
    } catch (const invalid_argument& e) {
        throw py::value_error(e.what());
    }
    py::array_t<float> result({shape[0], shape[1]}), value({shape[0], shape[1], shape[2]});
    py::array_t<int32_t> evaluations({shape[0], shape[1]});
    copy(r.result.begin(), r.result.end(), result.mutable_data());
    copy(r.value.begin(), r.value.end(), value.mutable_data());
    copy(r.evaluations.begin(), r.evaluations.end(), evaluations.mutable_data());
    py::dict out;
    out["result"] = result;
    out["value"] = value;
    out["evaluations"] = evaluations;
    out["rows"] = r.rows;
    if (record > 0) {
        out["input"] = py::array(py::dtype("float16"),
                                 vector<py::ssize_t>{shape[0], record, GRAPH_INPUT_SIZE},
                                 r.input.data());
        py::array_t<uint8_t> mine({shape[0], static_cast<py::ssize_t>(record)});
        copy(r.input_mine.begin(), r.input_mine.end(), mine.mutable_data());
        out["input_mine"] = mine;
    }
    return out;
}

void bind_graph_player(py::module_& m) {
    m.def("graph_playouts", graph_playouts, py::arg("net"), py::arg("games"), py::arg("first"),
          py::arg("streams"), py::arg("samples"), py::arg("first_sample") = 0,
          py::arg("seed") = 0, py::arg("horizons") = vector<int>{}, py::arg("to_end") = true,
          py::arg("simulations") = 0, py::arg("early_stop") = true, py::arg("threads") = 1,
          py::arg("batch") = 64, py::arg("forward") = py::none(), py::arg("max_batch") = 1024,
          py::arg("record") = 0,
          "Playouts of positions in bulk (selfplay/playout.h; see catan_engine.pyi).");
    py::class_<GraphPlayer>(m, "GraphPlayer",
                            "A GraphNet choosing a dcog1v1 Game's move: raw or with search.")
        .def(py::init<shared_ptr<GraphNet>, int, bool, int, double, double, const string&,
                      const string&, const string&, const string&, bool, const string&,
                      int, double, double, double, bool, int, double, bool, int, int, int, int,
                      double, double, bool, py::object, int, int>(),
             py::arg("net"), py::arg("simulations") = 0, py::arg("sample") = false,
             py::arg("determinizations") = 8, py::arg("c_puct") = 0.05,
             py::arg("temperature") = 0.0, py::arg("opponents") = "network",
             py::arg("leaf") = "value", py::arg("values") = "auto",
             py::arg("chance") = "auto", py::arg("legacy_features") = false,
             py::arg("root") = "puct", py::arg("gumbel_m") = 16, py::arg("gumbel_scale") = 0.0, py::arg("c_visit") = 50.0,
             py::arg("c_scale") = 0.1, py::arg("early_stop") = false,
             py::arg("max_simulations") = 0, py::arg("extend_ratio") = 0.3,
             py::arg("plan") = false, py::arg("plan_candidates") = 6,
             py::arg("plan_screen") = 32, py::arg("plan_confirm") = 128,
             py::arg("plan_turns") = 8, py::arg("plan_z") = 2.0,
             py::arg("plan_min_gain") = 0.01, py::arg("check") = false,
             py::arg("check_forward") = py::none(), py::arg("check_local") = 0,
             py::arg("check_threads") = 1)
        .def("last_search", &GraphPlayer::last_search)
        .def("choose", &GraphPlayer::choose, py::arg("game"), py::arg("rng") = 0)
        .def("stats", &GraphPlayer::stats);
}

void bind_vec_games(py::module_& m) {
    py::class_<VecGames>(m, "VecGames", "n independent games for batched play.")
        .def(py::init([](py::ssize_t n, uint64_t first_seed, bool standard,
                         const string& variant) {
                 return make_unique<VecGames>(n, first_seed, standard, variant_arg(variant));
             }),
             py::arg("n"), py::arg("first_seed") = 1, py::arg("standard_board") = false,
             py::arg("variant") = "standard")
        .def_property_readonly("n", &VecGames::n)
        .def_property_readonly("seeds", &VecGames::seeds)
        .def("observe", &VecGames::observe,
             "(obs (n, OBS_SIZE), mask (n, MASK_SIZE), decider (n,)) of every game's decider.")
        .def("step", &VecGames::step, py::arg("types"), py::arg("args"),
             "Apply one action per game; returns (done, winner, vp, turns). Finished games "
             "restart at once.")
        .def("rules_observations", &VecGames::rules_observations,
             "(n, RULES_FEATURES) rules block of every game's decider.")
        .def("greedy_actions", &VecGames::greedy_actions)
        .def("game", &VecGames::game, py::arg("i"));
}

}  // namespace

PYBIND11_MODULE(catan_engine, m) {
    m.doc() = "Python bindings for the C++ Catan engine (see catan_engine.pyi).";

    m.attr("ENCODE_VERSION") = ENCODE_VERSION;
    m.attr("OBS_SIZE") = OBS_SIZE;
    m.attr("MASK_SIZE") = MASK_SIZE;
    m.attr("NUM_PLAYERS") = NUM_PLAYERS;
    m.attr("NUM_ACTION_TYPES") = NUM_ACTION_TYPES;
    m.attr("VICTORY_POINTS_TO_WIN") = VICTORY_POINTS_TO_WIN;
    m.attr("TURN_CAP") = int{TURN_CAP};
    m.attr("RULES_FEATURES") = RULES_FEATURES;
    m.attr("RULES_ENCODE_VERSION") = RULES_ENCODE_VERSION;
    {
        vector<string> names;
        for (int i = 0; i < NUM_VARIANTS; ++i) {
            names.push_back(variant_name(static_cast<Variant>(i)));
        }
        m.attr("VARIANTS") = names;
    }
    m.attr("OBS_SECTIONS") = obs_sections();
    m.attr("MASK_SECTIONS") = mask_sections();

    bind_enums(m);
    bind_event(m);
    bind_game(m);
    bind_vec_games(m);
    catan_bind::bind_rollout(m);
    catan_bind::bind_graph(m);
    bind_graph_player(m);

    m.def("random_below", random_below_arg, py::arg("seed"), py::arg("stream"), py::arg("index"),
          py::arg("bound"), "The engine's counter-based RNG: uniform in [0, bound).");
    m.def("topology", topology_dict, "Fixed board geometry as nested lists.");
    m.def(
        "rules", [](const string& variant) { return rules_dict(rules_of(variant_arg(variant))); },
        py::arg("variant") = "standard", "A variant's rules table as a dict.");
}
