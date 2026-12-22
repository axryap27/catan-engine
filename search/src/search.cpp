// Information-set MCTS over determinizations, guided by a policy-value network (see search.h).
//
// The tree lives in flat arrays rebuilt for every decision: the nodes (each with its edges) and one
// pool of the network's logits, MASK_SIZE floats per evaluated node. Indices, never pointers,
// link them, since both arrays grow while a simulation walks the tree.

#include "catan/search.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "catan/chance.h"
#include "catan/encode.h"
#include "catan/mask.h"
#include "catan/policy.h"
#include "catan/rng.h"
#include "catan/rules.h"
#include "catan/sample.h"

using namespace std;

namespace catan {

namespace {

constexpr uint64_t DETERMINIZE_STREAM = 7;
constexpr uint64_t SIMULATE_STREAM = 8;
constexpr uint64_t CHOOSE_STREAM = 9;

using Values = array<double, NUM_PLAYERS>;

struct Edge {
    Action action{};         // decision: the move; chance: arg is the outcome
    bool legal = false;      // decision: legal under the node's prior_mask
    float prior = 0;         // decision: P(move) under the node's logits and prior_mask
    int32_t child = -1;      // first node reached through this edge, -1 before any
    uint32_t visits = 0;
    uint32_t available = 0;  // the parent's selections in which this move was legal
    Values value{};          // sums of backed-up values, per seat
};

enum class Kind : uint8_t { DECISION, CHANCE };

struct Node {
    Kind kind = Kind::DECISION;
    uint8_t player = NONE;  // the decider; NONE at a chance node
    Phase phase = Phase::SETUP;
    int32_t alt = -1;       // the next node reached through the same edge at another kind of point
    int32_t logits = -1;    // offset of the decider's logits in the pool once evaluated, else -1
    bool has_priors = false;
    uint32_t visits = 0;
    Values value{};
    ActionMask prior_mask{};  // the mask the edges' priors and legal flags were computed under
    vector<Edge> edges;       // decision: in nth_legal's order; chance: by outcome
};

constexpr uint16_t key(Action a) { return static_cast<uint16_t>(idx(a.type) << 8 | a.arg); }

bool same_mask(const ActionMask& a, const ActionMask& b) {
    return a.type == b.type && a.edge == b.edge && a.settlement == b.settlement &&
           a.city == b.city && a.tile == b.tile && a.devcard == b.devcard &&
           a.player == b.player && a.resource == b.resource;
}

// 1 for the winner, 0 for everyone else; nobody wins a game ended by the turn or action cap
// (rules: winner).
Values terminal_values(const Board& board, const GameState& s) {
    Values v{};
    const uint8_t w = winner(board, s.pub);
    if (w != NONE) v[w] = 1;
    return v;
}

// Whether `me` observes the outcome of the pending chance event.
bool visible(const ChanceDist& chance, const PublicState& pub, uint8_t me) {
    switch (chance.kind) {
        case ChanceKind::DICE: return true;
        case ChanceKind::DEV_DRAW: return pub.current_player == me;  // the buyer sees the card
        case ChanceKind::STEAL: return pub.current_player == me || pub.steal_victim == me;
        case ChanceKind::NONE: break;
    }
    return true;
}

// One deal of the hidden cards and the belief that goes with it (resampled_belief).
struct Deal {
    GameState state;
    BeliefState belief;
};

}  // namespace

struct Search::Impl {
    unique_ptr<ObsEvaluator> owned;  // when built from a Network
    const PositionEvaluator& eval;
    SearchConfig config;
    unique_ptr<Policy> greedy = make_greedy_policy();

    EvalScratch scratch;
    MaskBuffer mask{};
    array<float, MASK_SIZE> logits{};
    array<Action, MAX_LEGAL_MOVES> moves{};
    array<double, MAX_LEGAL_MOVES> probs{};

    vector<Node> nodes;
    vector<float> pool;  // logits of evaluated nodes
    vector<Deal> deals;
    vector<pair<int, int>> path;  // (node, edge) taken by the current simulation

    // The search in progress.
    const Board* board = nullptr;
    uint8_t me = NONE;
    uint64_t seed = 0;
    int evaluations = 0;
    int max_depth = 0;
    // The simulation in progress: its key, and how many values it has drawn from it.
    uint64_t sim_key = 0;
    uint64_t draws = 0;

    Impl(unique_ptr<ObsEvaluator> o, const PositionEvaluator& e, const SearchConfig& c)
        : owned(std::move(o)), eval(e), config(c) {}

    int seats() const { return board->rules.num_players; }

    // The simulation's next random value: chance outcomes, opponent-model and rollout moves.
    uint64_t draw() { return random_u64(sim_key, 0, draws++); }

    // Forward pass from seat q's observation of (s, b): logits into `out`, and q's value
    // (clamped to [0, 1]) if asked.
    void forward(const GameState& s, const BeliefState& b, uint8_t q, float* out,
                 double* value) {
        const EvalPosition p{board, &s, &b, q};
        float v = 0;
        eval.evaluate(&p, 1, nullptr, out, value ? &v : nullptr, scratch);
        ++evaluations;
        if (value) *value = clamp(static_cast<double>(v), 0.0, 1.0);
    }

    // The node reached through `edge` of `parent` at a point of this kind, created if new; the
    // root (node 0) when there is no parent yet.
    int node_at(int parent, int edge, Kind kind, uint8_t player, Phase phase) {
        if (parent < 0) return 0;
        int n = nodes[parent].edges[edge].child;
        int last = -1;
        while (n >= 0) {
            const Node& node = nodes[n];
            if (node.kind == kind && node.player == player && node.phase == phase) return n;
            last = n;
            n = node.alt;
        }
        const int created = static_cast<int>(nodes.size());
        nodes.emplace_back();
        nodes.back().kind = kind;
        nodes.back().player = player;
        nodes.back().phase = phase;
        if (last < 0) {
            nodes[parent].edges[edge].child = created;
        } else {
            nodes[last].alt = created;
        }
        return created;
    }

    // The edge of `node` for move (or outcome) `a`, inserted in order if new.
    int edge_for(int n, Action a) {
        vector<Edge>& edges = nodes[n].edges;
        const auto it = lower_bound(edges.begin(), edges.end(), key(a),
                                    [](const Edge& e, uint16_t k) { return key(e.action) < k; });
        const int at = static_cast<int>(it - edges.begin());
        if (it != edges.end() && key(it->action) == key(a)) return at;
        // The index is taken before inserting: insert may reallocate, and in
        // `insert(...) - edges.begin()` either operand may be evaluated first.
        Edge e;
        e.action = a;
        edges.insert(it, e);
        return at;
    }

    // Sets the node's edge priors and legal flags for this decision's mask, unless they are
    // already for it (always, at the searcher's own nodes).
    void set_priors(int n, const Decision& d) {
        if (nodes[n].has_priors && same_mask(nodes[n].prior_mask, d.mask)) return;
        encode_mask(d, mask);
        const int count = legal_move_probs(pool.data() + nodes[n].logits, mask.data(), d.phase,
                                           moves.data(), probs.data());
        for (Edge& e : nodes[n].edges) e.legal = false;
        for (int j = 0; j < count; ++j) {
            const int e = edge_for(n, moves[j]);
            nodes[n].edges[e].legal = true;
            nodes[n].edges[e].prior = static_cast<float>(probs[j]);
        }
        nodes[n].prior_mask = d.mask;
        nodes[n].has_priors = true;
    }

    // PUCT over the moves legal now (see search.h); counts their availability.
    int select(int n, const Decision& d) {
        set_priors(n, d);
        Node& node = nodes[n];
        const uint8_t p = node.player;
        const double fpu = node.visits ? node.value[p] / node.visits : 0.0;
        int best = -1;
        double best_score = -numeric_limits<double>::infinity();
        for (int e = 0; e < static_cast<int>(node.edges.size()); ++e) {
            Edge& edge = node.edges[e];
            if (!edge.legal) continue;
            ++edge.available;
            const double q = edge.visits ? edge.value[p] / edge.visits : fpu;
            const double u = config.c_puct * edge.prior *
                             sqrt(static_cast<double>(edge.available)) / (1.0 + edge.visits);
            if (q + u > best_score) {
                best_score = q + u;
                best = e;
            }
        }
        return best;
    }

    // OpponentModel::POLICY: a move drawn from the node's priors over the moves legal now.
    int sample(int n, const Decision& d) {
        set_priors(n, d);
        Node& node = nodes[n];
        double total = 0;
        for (Edge& edge : node.edges) {
            if (!edge.legal) continue;
            ++edge.available;
            total += edge.prior;
        }
        const double target = unit_interval(draw()) * total;
        double cum = 0;
        int pick = -1;
        for (int e = 0; e < static_cast<int>(node.edges.size()); ++e) {
            if (!node.edges[e].legal) continue;
            pick = e;
            cum += node.edges[e].prior;
            if (cum >= target) break;
        }
        return pick;
    }

    // Stores the decider's logits at node n (a decision first reached with a choice).
    float* expand(int n, const GameState& s, const BeliefState& b, double* value) {
        const int offset = static_cast<int>(pool.size());
        pool.resize(pool.size() + MASK_SIZE);
        forward(s, b, nodes[n].player, pool.data() + offset, value);
        nodes[n].logits = offset;
        return pool.data() + offset;
    }

    // The leaf's values when it is not the end of the game; stores the decider's logits.
    Values evaluate(int n, const GameState& s, const BeliefState& b) {
        const uint8_t p = nodes[n].player;
        Values v{};
        const bool value_leaf = config.leaf == Leaf::VALUE;
        expand(n, s, b, value_leaf ? &v[p] : nullptr);
        if (!value_leaf) return rollout(s, b);

        // Only the searcher chooses against the greedy and policy models (the leaf is then its
        // own decision), so only its value is read, unless the values are shared out.
        const bool all = config.opponents == OpponentModel::NETWORK || config.value_share;
        for (uint8_t q = 0; q < seats(); ++q) {
            if (q == p || (!all && q != me)) continue;
            forward(s, b, q, logits.data(), &v[q]);
        }
        if (config.value_share) {
            double total = 0;
            for (const double x : v) total += x;
            for (int q = 0; q < seats(); ++q) v[q] = total > 1e-9 ? v[q] / total : 1.0 / seats();
        }
        return v;
    }

    // Plays the determinized game from (s, b) to its end (Leaf::*_ROLLOUT).
    Values rollout(GameState s, BeliefState b) {
        for (Decision d = next_decision(*board, s); d.kind != DecisionKind::TERMINAL;
             d = next_decision(*board, s)) {
            EventList events;
            if (d.kind == DecisionKind::CHANCE) {
                events = apply_chance(*board, s, pick_outcome(d.chance, draw()));
            } else if (config.leaf == Leaf::GREEDY_ROLLOUT) {
                events = apply(*board, s, greedy->choose(*board, s, d, draw()));
            } else if (d.n_legal == 1) {
                events = apply(*board, s, nth_legal(d.mask, d.phase, 0));
            } else {
                forward(s, b, d.player, logits.data(), nullptr);
                encode_mask(d, mask);
                const double u_type = unit_interval(draw());
                const double u_arg = unit_interval(draw());
                const SampledMove m =
                    sample_move(logits.data(), mask.data(), d.phase, u_type, u_arg);
                events = apply(*board, s, {static_cast<ActionType>(m.type), m.arg});
            }
            if (config.leaf == Leaf::NETWORK_ROLLOUT) observe(b, s.pub, events);
        }
        return terminal_values(*board, s);
    }

    void simulate(int i) {
        const Deal& deal = deals[static_cast<size_t>(i) % deals.size()];
        GameState s = deal.state;
        BeliefState b = deal.belief;
        sim_key = random_u64(seed, SIMULATE_STREAM, static_cast<uint64_t>(i));
        draws = 0;
        path.clear();
        int via_node = -1, via_edge = -1;  // the edge just taken; none at the root
        int leaf = -1;
        Values v{};

        for (;;) {
            const Decision d = next_decision(*board, s);
            if (d.kind == DecisionKind::TERMINAL) {
                v = terminal_values(*board, s);
                break;
            }
            EventList events;
            if (d.kind == DecisionKind::CHANCE) {
                const uint8_t outcome = pick_outcome(d.chance, draw());
                if (visible(d.chance, s.pub, me)) {
                    const int n = node_at(via_node, via_edge, Kind::CHANCE, NONE, d.phase);
                    via_node = n;
                    via_edge = edge_for(n, {ActionType::ROLL, outcome});
                    path.emplace_back(via_node, via_edge);
                }
                events = apply_chance(*board, s, outcome);
            } else if (d.player != me && config.opponents == OpponentModel::GREEDY) {
                events = apply(*board, s, greedy->choose(*board, s, d, draw()));
            } else {
                const int n = node_at(via_node, via_edge, Kind::DECISION, d.player, d.phase);
                const bool sampled =
                    d.player != me && config.opponents == OpponentModel::POLICY;
                int e;
                if (d.n_legal == 1) {
                    e = edge_for(n, nth_legal(d.mask, d.phase, 0));
                    ++nodes[n].edges[e].available;
                } else if (sampled) {
                    if (nodes[n].logits < 0) expand(n, s, b, nullptr);
                    e = sample(n, d);
                } else if (nodes[n].logits < 0) {
                    v = evaluate(n, s, b);
                    leaf = n;
                    break;
                } else {
                    e = select(n, d);
                }
                via_node = n;
                via_edge = e;
                path.emplace_back(n, e);
                events = apply(*board, s, nodes[n].edges[e].action);
            }
            observe(b, s.pub, events);
        }

        for (const auto& [n, e] : path) {
            Node& node = nodes[n];
            Edge& edge = node.edges[e];
            ++node.visits;
            ++edge.visits;
            for (int q = 0; q < NUM_PLAYERS; ++q) {
                node.value[q] += v[q];
                edge.value[q] += v[q];
            }
        }
        if (leaf >= 0) {
            ++nodes[leaf].visits;
            for (int q = 0; q < NUM_PLAYERS; ++q) nodes[leaf].value[q] += v[q];
        }
        max_depth = max(max_depth, static_cast<int>(path.size()) + (leaf >= 0 ? 1 : 0));
    }

    // The final choice among the root's moves legal in d (see search.h): the edge's index, or
    // -1 if none was visited.
    int choose(const Decision& d) const {
        const vector<Edge>& edges = nodes[0].edges;
        const auto counts = [&](const Edge& e) {
            return e.visits > 0 && is_legal(d.mask, d.phase, e.action);
        };
        int best = -1;
        for (int e = 0; e < static_cast<int>(edges.size()); ++e) {
            if (!counts(edges[e])) continue;
            if (best < 0 || edges[e].visits > edges[best].visits ||
                (edges[e].visits == edges[best].visits && edges[e].prior > edges[best].prior)) {
                best = e;
            }
        }
        if (best < 0 || config.temperature <= 0) return best;

        // Proportional to N^(1/T), each count divided by the largest first so powers stay finite.
        const double top = edges[best].visits;
        const auto weight = [&](const Edge& e) {
            return pow(e.visits / top, 1.0 / config.temperature);
        };
        double total = 0;
        for (const Edge& e : edges) {
            if (counts(e)) total += weight(e);
        }
        const double target = unit_interval(random_u64(seed, CHOOSE_STREAM, 0)) * total;
        double cum = 0;
        int pick = best;
        for (int e = 0; e < static_cast<int>(edges.size()); ++e) {
            if (!counts(edges[e])) continue;
            pick = e;
            cum += weight(edges[e]);
            if (cum >= target) break;
        }
        return pick;
    }
};

Search::Search(const Network& net, const SearchConfig& config)
    : Search(make_unique<ObsEvaluator>(net), nullptr, config) {}

Search::Search(const PositionEvaluator& evaluator, const SearchConfig& config)
    : Search(nullptr, &evaluator, config) {}

Search::Search(unique_ptr<ObsEvaluator> owned, const PositionEvaluator* evaluator,
               const SearchConfig& config) {
    const PositionEvaluator& e = owned ? *owned : *evaluator;
    impl_ = make_unique<Impl>(std::move(owned), e, config);
    if (config.simulations < 0) throw invalid_argument("Search: simulations must be >= 0");
    if (config.determinizations < 1) {
        throw invalid_argument("Search: determinizations must be >= 1");
    }
    if (!(config.c_puct >= 0)) throw invalid_argument("Search: c_puct must be >= 0");
    if (!(config.temperature >= 0)) throw invalid_argument("Search: temperature must be >= 0");
    if (config.leaf == Leaf::VALUE && !e.has_value()) {
        throw invalid_argument("Search: value leaves need a network with a value head");
    }
}

Search::~Search() = default;

const SearchConfig& Search::config() const { return impl_->config; }

SearchResult Search::run(const Board& board, const GameState& state, const BeliefState& belief,
                         const Decision& d, uint64_t seed) {
    if (d.kind != DecisionKind::PLAYER) {
        throw invalid_argument("Search::run: not a player decision");
    }
    Impl& m = *impl_;
    SearchResult result;
    if (d.n_legal == 1) {
        result.action = nth_legal(d.mask, d.phase, 0);
        result.forced = true;
        return result;
    }
    m.board = &board;
    m.me = d.player;
    m.seed = seed;
    m.evaluations = 0;
    m.max_depth = 0;

    // What the searcher may know: the public state and its own cards; its own row of the
    // belief (the public counters ride along). Nothing below reads `state` or `belief` again.
    GameState seen{};
    seen.pub = state.pub;
    seen.hid.hands[m.me] = state.hid.hands[m.me];
    seen.hid.dev_held[m.me] = state.hid.dev_held[m.me];
    if (state.pub.current_player == m.me) {
        seen.hid.dev_bought_this_turn = state.hid.dev_bought_this_turn;
    }
    BeliefState known = belief;
    for (int o = 0; o < NUM_PLAYERS; ++o) known.hand[o] = belief.hand[m.me];

    encode_mask(d, m.mask);
    if (m.config.simulations <= 1) {
        m.forward(seen, known, m.me, m.logits.data(), nullptr);
        result.action = top_move(m.logits.data(), m.mask.data(), d.phase);
        result.evaluations = m.evaluations;
        return result;
    }

    const int n_deals = min(m.config.determinizations, m.config.simulations);
    m.deals.clear();
    for (int k = 0; k < n_deals; ++k) {
        Deal deal;
        const uint64_t deal_seed = random_u64(seed, DETERMINIZE_STREAM, static_cast<uint64_t>(k));
        deal.state = resample_hidden(board, seen, known, m.me, deal_seed);
        deal.belief = resampled_belief(known, deal.state, m.me);
        m.deals.push_back(deal);
    }
    m.nodes.clear();
    m.pool.clear();
    m.nodes.emplace_back();
    m.nodes[0].player = m.me;
    m.nodes[0].phase = d.phase;

    for (int i = 0; i < m.config.simulations; ++i) m.simulate(i);

    const Node& root = m.nodes[0];
    const int pick = m.choose(d);
    result.action = pick >= 0 ? root.edges[pick].action
                              : top_move(m.pool.data() + root.logits, m.mask.data(), d.phase);
    result.simulations = m.config.simulations;
    result.evaluations = m.evaluations;
    result.nodes = static_cast<int>(m.nodes.size());
    result.max_depth = m.max_depth;
    for (const Edge& edge : root.edges) {
        if (!is_legal(d.mask, d.phase, edge.action)) continue;
        RootMove move{edge.action, edge.prior, edge.visits, {}};
        for (int q = 0; q < NUM_PLAYERS; ++q) {
            if (edge.visits) move.value[q] = edge.value[q] / edge.visits;
        }
        result.root.push_back(move);
    }
    return result;
}

}  // namespace catan
