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
constexpr uint64_t NOISE_STREAM = 11;  // root noise (selfplay's expert.h uses 10)
constexpr uint64_t GUMBEL_STREAM = 13;  // the Gumbel root's draws (selfplay's az.h uses 12)

using Values = array<double, NUM_PLAYERS>;

struct Edge {
    Action action{};         // decision: the move; chance: arg is the outcome
    bool legal = false;      // decision: legal under the node's prior_mask
    float prior = 0;         // decision: P(move) under the node's logits and prior_mask
    int32_t child = -1;      // first node reached through this edge, -1 before any
    uint32_t visits = 0;
    uint32_t available = 0;  // the parent's selections in which this move was legal
    Values value{};          // sums of backed-up values, per seat
    double mass = 0;         // chance: p(outcome) summed over the node's selections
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
// (rules: winner), which is worth 1/2 to each of two seats when values are zero-sum.
Values terminal_values(const Board& board, const GameState& s, bool zero_sum) {
    Values v{};
    const uint8_t w = winner(board, s.pub);
    if (w != NONE) {
        v[w] = 1;
    } else if (zero_sum) {
        v[0] = v[1] = 0.5;
    }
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

vector<int> halving_schedule(int m, int simulations) {
    vector<int> need;
    if (simulations <= 0) return need;
    need.reserve(static_cast<size_t>(simulations));
    if (m <= 1) {
        for (int k = 0; k < simulations; ++k) need.push_back(k);
        return need;
    }
    int rounds = 0;
    while ((1 << rounds) < m) ++rounds;  // ceil(log2 m)
    int visits = 0;  // of every move still considered
    for (int considered = m;; considered = max(2, considered / 2)) {
        const int extra = max(1, simulations / (rounds * considered));
        for (int j = 0; j < extra; ++j, ++visits) {
            for (int i = 0; i < considered; ++i) {
                need.push_back(visits);
                if (static_cast<int>(need.size()) == simulations) return need;
            }
        }
    }
}

void complete_q(const double* prior, const uint32_t* visits, const double* q, int n,
                double root_value, double* out) {
    double total = 0, mass = 0, weighted = 0;
    for (int i = 0; i < n; ++i) {
        if (!visits[i]) continue;
        const double p = max(prior[i], 1e-300);
        total += visits[i];
        mass += p;
        weighted += p * q[i];
    }
    const double mixed =
        mass > 0 ? (root_value + total * weighted / mass) / (total + 1) : root_value;
    for (int i = 0; i < n; ++i) out[i] = visits[i] ? q[i] : mixed;
}

void gumbel_sigma(const double* completed, const uint32_t* visits, int n, double c_visit,
                  double c_scale, double* sigma) {
    if (n <= 0) return;
    const auto [lo, hi] = minmax_element(completed, completed + n);
    const double low = *lo, range = max(*hi - *lo, 1e-8);
    const double scale = (c_visit + *max_element(visits, visits + n)) * c_scale;
    for (int i = 0; i < n; ++i) sigma[i] = scale * (completed[i] - low) / range;
}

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
    // The search's resolved modes (SearchConfig::values and ::chance for this board).
    bool zero_sum = false;
    bool exact_chance = false;
    bool gumbel = false;
    // The root's arrays, one entry per legal move (nodes[0].edges' order, fixed once set).
    vector<double> root_prior, root_logp, root_noise;  // clean priors; the Gumbel draws
    vector<uint32_t> root_n;                           // work space of root_scores
    vector<double> root_q, root_sigma;
    vector<int> schedule;       // halving_schedule
    int root_pick = -1;         // the root edge the current simulation goes through (GUMBEL)
    double root_net_value = 0;  // the first simulation's value, the root's own

    Impl(unique_ptr<ObsEvaluator> o, const PositionEvaluator& e, const SearchConfig& c)
        : owned(std::move(o)), eval(e), config(c) {}

    int seats() const { return board->rules.num_players; }

    // The simulation's next random value: chance outcomes, opponent-model and rollout moves.
    uint64_t draw() { return random_u64(sim_key, 0, draws++); }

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
        const bool first = !nodes[n].has_priors;
        nodes[n].prior_mask = d.mask;
        nodes[n].has_priors = true;
        if (n == 0 && first) {
            init_root(count);
            if (config.root_noise > 0) add_root_noise();
        }
    }

    // The root's clean priors (moves / probs hold them, every edge is in place) and, with
    // RootMode::GUMBEL, its draws and schedule.
    void init_root(int count) {
        const size_t n = nodes[0].edges.size();
        root_prior.assign(n, 0.0);
        root_logp.assign(n, 0.0);
        root_noise.assign(n, 0.0);
        root_n.assign(n, 0);
        root_q.assign(n, 0.0);
        root_sigma.assign(n, 0.0);
        for (int j = 0; j < count; ++j) root_prior[edge_for(0, moves[j])] = probs[j];
        for (size_t e = 0; e < n; ++e) root_logp[e] = log(max(root_prior[e], 1e-300));
        if (!gumbel) return;
        if (config.gumbel_scale > 0) {
            for (size_t e = 0; e < n; ++e) {
                // unit_interval is in [0, 1): kept off 0, where log(-log u) is infinite.
                const double u = max(unit_interval(random_u64(seed, GUMBEL_STREAM, e)), 1e-300);
                root_noise[e] = -config.gumbel_scale * log(-log(u));
            }
        }
        schedule = halving_schedule(min(config.gumbel_m, static_cast<int>(n)),
                                    config.simulations);
    }

    // root_n, root_q (completed, the searcher's) and root_sigma from the root's edges now.
    void root_scores() {
        const vector<Edge>& edges = nodes[0].edges;
        const int n = static_cast<int>(edges.size());
        for (int e = 0; e < n; ++e) {
            root_n[e] = edges[e].visits;
            root_sigma[e] = edge_value(edges[e], me);
        }
        complete_q(root_prior.data(), root_n.data(), root_sigma.data(), n, root_net_value,
                   root_q.data());
        gumbel_sigma(root_q.data(), root_n.data(), n, config.c_visit, config.c_scale,
                     root_sigma.data());
    }

    // The root edge with the best g + log P + sigma(q) among those with `need` visits, else (none
    // has exactly that many) among all.
    int best_root_edge(uint32_t need) {
        root_scores();
        int best = -1, any = -1;
        double best_score = 0, any_score = 0;
        for (int e = 0; e < static_cast<int>(root_n.size()); ++e) {
            const double score = root_noise[e] + root_logp[e] + root_sigma[e];
            if (any < 0 || score > any_score) {
                any = e;
                any_score = score;
            }
            if (root_n[e] == need && (best < 0 || score > best_score)) {
                best = e;
                best_score = score;
            }
        }
        return best >= 0 ? best : any;
    }

    // PUCT over the moves legal now (see search.h); counts their availability.
    int select(int n, const Decision& d) {
        set_priors(n, d);
        Node& node = nodes[n];
        if (n == 0 && gumbel) {
            for (Edge& edge : node.edges) ++edge.available;
            return root_pick;
        }
        const uint8_t p = node.player;
        const double fpu = node.visits ? node.value[p] / node.visits : 0.0;
        int best = -1;
        double best_score = -numeric_limits<double>::infinity();
        for (int e = 0; e < static_cast<int>(node.edges.size()); ++e) {
            Edge& edge = node.edges[e];
            if (!edge.legal) continue;
            ++edge.available;
            const double q = edge.visits ? edge_value(edge, p) : fpu;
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

    // A Gamma(a, 1) variate from the counter stream `key` (Marsaglia and Tsang 2000; a < 1 by
    // Gamma(a + 1) * U^(1/a)), n counting the draws.
    static double gamma_draw(double a, uint64_t key, uint64_t& n) {
        if (a < 1) {
            const double u = unit_interval(random_u64(key, 0, n++));
            return gamma_draw(a + 1, key, n) * pow(u, 1.0 / a);
        }
        const double d = a - 1.0 / 3.0, c = 1.0 / sqrt(9.0 * d);
        for (;;) {
            double x = 0, v = 0;
            do {
                const double u1 = unit_interval(random_u64(key, 0, n++));
                const double u2 = unit_interval(random_u64(key, 0, n++));
                x = sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
                v = 1.0 + c * x;
            } while (v <= 0);
            v = v * v * v;
            const double u = unit_interval(random_u64(key, 0, n++));
            if (u < 1.0 - 0.0331 * x * x * x * x) return d * v;
            if (log(u) < 0.5 * x * x + d * (1.0 - v + log(v))) return d * v;
        }
    }

    // SearchConfig::root_noise: the root's priors mixed with a Dirichlet(root_alpha) draw over
    // its legal moves, once per search (the root's mask never changes).
    void add_root_noise() {
        Node& root = nodes[0];
        const uint64_t key = random_u64(seed, NOISE_STREAM, 0);
        uint64_t n = 0;
        double total = 0;
        vector<double> g(root.edges.size(), 0.0);
        for (size_t e = 0; e < root.edges.size(); ++e) {
            if (!root.edges[e].legal) continue;
            g[e] = gamma_draw(config.root_alpha, key, n);
            total += g[e];
        }
        if (!(total > 0)) return;
        const double x = config.root_noise;
        for (size_t e = 0; e < root.edges.size(); ++e) {
            if (!root.edges[e].legal) continue;
            root.edges[e].prior =
                static_cast<float>((1 - x) * root.edges[e].prior + x * g[e] / total);
        }
    }

    // A forward pass from seat q's observation of (s, b) for a rollout move: logits only.
    void rollout_forward(const GameState& s, const BeliefState& b, uint8_t q, float* out) {
        const EvalPosition p{board, &s, &b, q};
        eval.evaluate(&p, 1, nullptr, out, nullptr, scratch);
        ++evaluations;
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
                rollout_forward(s, b, d.player, logits.data());
                encode_mask(d, mask);
                const double u_type = unit_interval(draw());
                const double u_arg = unit_interval(draw());
                const SampledMove m =
                    sample_move(logits.data(), mask.data(), d.phase, u_type, u_arg);
                events = apply(*board, s, {static_cast<ActionType>(m.type), m.arg});
            }
            if (config.leaf == Leaf::NETWORK_ROLLOUT) observe(b, s.pub, events);
        }
        return terminal_values(*board, s, zero_sum);
    }

    // Adds this selection's probabilities (the determinization's distribution) to the edges'
    // mass of chance node n, every possible outcome's edge made.
    void add_mass(int n, const ChanceDist& chance) {
        for (int o = 0; o < chance.n_outcomes; ++o) {
            if (chance.weight[o] == 0) continue;
            const int e = edge_for(n, {ActionType::ROLL, static_cast<uint8_t>(o)});
            nodes[n].edges[e].mass += static_cast<double>(chance.weight[o]) / chance.total;
        }
    }

    // ChanceMode::EXACT: the outcome of chance node n to descend into, among those possible
    // under `chance` (this determinization's distribution): the largest mean p(o) / (N(o) + 1),
    // ties to the lowest outcome (add_mass first).
    int select_outcome(int n, const ChanceDist& chance) {
        int best = -1;
        double best_score = -1;
        for (int e = 0; e < static_cast<int>(nodes[n].edges.size()); ++e) {
            const Edge& edge = nodes[n].edges[e];
            const int o = edge.action.arg;
            if (o >= chance.n_outcomes || chance.weight[o] == 0) continue;
            const double score = edge.mass / (edge.visits + 1.0);
            if (score > best_score) {
                best_score = score;
                best = e;
            }
        }
        return best;
    }

    // Seat p's value of a move: the mean backed-up value through the edge, or with
    // ChanceMode::EXACT, when every simulation through it went on (past forced decisions) into
    // one chance node, the mass-weighted mean of that node's visited outcomes, renormalized over
    // their mass. 0 if unvisited.
    double edge_value(const Edge& edge, int p) const {
        if (!edge.visits) return 0;
        const double plain = edge.value[p] / edge.visits;
        if (!exact_chance) return plain;
        int c = edge.child;
        uint32_t through = edge.visits;
        for (;;) {
            if (c < 0) return plain;
            const Node& node = nodes[c];
            if (node.alt >= 0 || node.visits != through) return plain;
            if (node.kind == Kind::CHANCE) break;
            if (node.edges.size() != 1 || node.logits >= 0) return plain;  // not forced
            c = node.edges[0].child;
            through = node.edges[0].visits;
            if (through != node.visits) return plain;
        }
        double mass = 0, v = 0;
        for (const Edge& o : nodes[c].edges) {
            if (!o.visits) continue;
            mass += o.mass;
            v += o.mass * o.value[p] / o.visits;
        }
        return mass > 0 ? v / mass : plain;
    }

    // ---- the stepwise search (search.h): simulations that stop to wait on the network --------

    enum class Wait : uint8_t {
        NONE,
        ROOT,    // simulations <= 1: the root's logits for top_move
        EXPAND,  // an opponent's node (OpponentModel::POLICY) needs its priors mid-descent
        LEAF,    // the simulation's leaf: the decider's logits, and values
    };

    // The search in progress, across start / answer calls.
    Decision root_d{};
    GameState seen{};
    BeliefState known{};
    int sim_index = 0;    // the simulation in progress or next
    bool in_sim = false;  // simulation sim_index has started (and waits)
    bool finished = true;
    Wait wait = Wait::NONE;
    int wait_node = -1;
    vector<EvalPosition> requests;
    SearchResult result;
    // The simulation in progress: its determinized state and belief, the edge just taken.
    GameState sim_s{};
    BeliefState sim_b{};
    int via_node = -1, via_edge = -1;

    // Simulations to run: with RootMode::GUMBEL the first, the root's own evaluation, is outside
    // the budget.
    int total_simulations() const { return config.simulations + (gumbel ? 1 : 0); }

    // Whether simulation sim_index is to run: the fixed budget, or the adaptive one (search.h).
    bool more() const {
        const int total = total_simulations(), cap = config.max_simulations;
        if (sim_index == 0 || (!config.early_stop && cap == 0)) return sim_index < total;
        uint32_t most = 0, second = 0;
        for (const Edge& e : nodes[0].edges) {
            if (e.visits > most) {
                second = most;
                most = e.visits;
            } else if (e.visits > second) {
                second = e.visits;
            }
        }
        // The runner-up's visits if every simulation up to `end` went to it.
        const auto reach = [&](int end) { return second + static_cast<uint32_t>(end - sim_index); };
        if (sim_index < total) {
            const double bar = cap > 0 ? config.extend_ratio * most : most;
            return !(config.early_stop && reach(total) < bar);
        }
        if (sim_index >= cap || second < config.extend_ratio * most) return false;
        return !(config.early_stop && reach(cap) < most);
    }

    void begin_simulation(int i) {
        size_t k = static_cast<size_t>(i);
        if (gumbel && i > 0) {
            set_priors(0, root_d);
            root_pick = best_root_edge(static_cast<uint32_t>(schedule[i - 1]));
            k = nodes[0].edges[root_pick].visits;
        }
        const Deal& deal = deals[k % deals.size()];
        sim_s = deal.state;
        sim_b = deal.belief;
        sim_key = random_u64(seed, SIMULATE_STREAM, static_cast<uint64_t>(i));
        draws = 0;
        path.clear();
        via_node = -1;
        via_edge = -1;
    }

    void backup(const Values& v, int leaf) {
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
        if (leaf == 0) root_net_value = v[me];
        if (leaf >= 0) {
            ++nodes[leaf].visits;
            for (int q = 0; q < NUM_PLAYERS; ++q) nodes[leaf].value[q] += v[q];
        }
        max_depth = max(max_depth, static_cast<int>(path.size()) + (leaf >= 0 ? 1 : 0));
    }

    // Descends the current simulation until it ends at the end of the game (backed up: true)
    // or waits on the network (requests filled: false). Re-entered after an EXPAND answer at
    // the same decision: nothing is changed before a wait, so the descent picks up there.
    bool advance() {
        GameState& s = sim_s;
        BeliefState& b = sim_b;
        for (;;) {
            const Decision d = next_decision(*board, s);
            if (d.kind == DecisionKind::TERMINAL) {
                backup(terminal_values(*board, s, zero_sum), -1);
                return true;
            }
            EventList events;
            if (d.kind == DecisionKind::CHANCE) {
                uint8_t outcome;
                if (visible(d.chance, s.pub, me)) {
                    const int n = node_at(via_node, via_edge, Kind::CHANCE, NONE, d.phase);
                    via_node = n;
                    add_mass(n, d.chance);  // in both modes: chance_nodes() reports it
                    if (exact_chance) {
                        via_edge = select_outcome(n, d.chance);
                        outcome = nodes[n].edges[via_edge].action.arg;
                    } else {
                        outcome = pick_outcome(d.chance, draw());
                        via_edge = edge_for(n, {ActionType::ROLL, outcome});
                    }
                    path.emplace_back(via_node, via_edge);
                } else {
                    outcome = pick_outcome(d.chance, draw());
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
                } else if (nodes[n].logits < 0) {
                    requests.clear();
                    requests.push_back({board, &s, &b, d.player});
                    wait_node = n;
                    if (sampled) {
                        wait = Wait::EXPAND;
                        return false;
                    }
                    wait = Wait::LEAF;
                    // Only the searcher chooses against the greedy and policy models (the leaf
                    // is then its own decision), so only its value is read, unless the values
                    // are shared out. Zero-sum values need only the decider's.
                    if (config.leaf == Leaf::VALUE && !zero_sum) {
                        const bool all =
                            config.opponents == OpponentModel::NETWORK || config.value_share;
                        for (uint8_t q = 0; q < seats(); ++q) {
                            if (q == d.player || (!all && q != me)) continue;
                            requests.push_back({board, &s, &b, q});
                        }
                    }
                    return false;
                } else if (sampled) {
                    e = sample(n, d);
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
    }

    // Stores answered logits as node n's.
    void store_logits(int n, const float* l) {
        const int offset = static_cast<int>(pool.size());
        pool.insert(pool.end(), l, l + MASK_SIZE);
        nodes[n].logits = offset;
    }

    // Runs simulations until one waits on the network or the budget is spent.
    void pump() {
        while (in_sim || more()) {
            if (!in_sim) {
                begin_simulation(sim_index);
                in_sim = true;
            }
            if (!advance()) return;
            in_sim = false;
            ++sim_index;
        }
        finish();
    }

    void answer(const float* l, const float* win_prob) {
        if (finished || requests.empty()) {
            throw logic_error("Search::answer: no evaluation is pending");
        }
        evaluations += static_cast<int>(requests.size());
        const auto value_of = [&](size_t k) {
            if (!win_prob) throw logic_error("Search::answer: value leaves need win_prob");
            return clamp(static_cast<double>(win_prob[k]), 0.0, 1.0);
        };
        switch (wait) {
            case Wait::ROOT:
                result.action = top_move(l, mask.data(), root_d.phase);
                result.evaluations = evaluations;
                requests.clear();
                wait = Wait::NONE;
                finished = true;
                return;
            case Wait::EXPAND:
                store_logits(wait_node, l);
                requests.clear();
                wait = Wait::NONE;
                pump();
                return;
            case Wait::LEAF: {
                store_logits(wait_node, l);
                Values v{};
                if (config.leaf == Leaf::VALUE && zero_sum) {
                    const uint8_t q = requests[0].seat;
                    v[q] = value_of(0);
                    v[1 - q] = 1 - v[q];
                } else if (config.leaf == Leaf::VALUE) {
                    for (size_t k = 0; k < requests.size(); ++k) v[requests[k].seat] = value_of(k);
                    if (config.value_share) {
                        double total = 0;
                        for (const double x : v) total += x;
                        for (int q = 0; q < seats(); ++q) {
                            v[q] = total > 1e-9 ? v[q] / total : 1.0 / seats();
                        }
                    }
                } else {
                    requests.clear();
                    v = rollout(sim_s, sim_b);
                }
                backup(v, wait_node);
                requests.clear();
                wait = Wait::NONE;
                in_sim = false;
                ++sim_index;
                pump();
                return;
            }
            case Wait::NONE: break;
        }
        throw logic_error("Search::answer: no evaluation is pending");
    }

    void finish() {
        const Decision& d = root_d;
        set_priors(0, d);  // already set by any simulation past the first
        const int pick = choose(d);
        const Node& root = nodes[0];
        root_scores();
        double top = -numeric_limits<double>::infinity(), z = 0;
        for (size_t e = 0; e < root_logp.size(); ++e) top = max(top, root_logp[e] + root_sigma[e]);
        for (size_t e = 0; e < root_logp.size(); ++e) z += exp(root_logp[e] + root_sigma[e] - top);
        result.root_value = root_net_value;
        result.action = pick >= 0 ? root.edges[pick].action
                                  : top_move(pool.data() + root.logits, mask.data(), d.phase);
        result.simulations = sim_index - (gumbel ? 1 : 0);
        result.evaluations = evaluations;
        result.nodes = static_cast<int>(nodes.size());
        result.max_depth = max_depth;
        result.root.clear();
        for (size_t e = 0; e < root.edges.size(); ++e) {
            const Edge& edge = root.edges[e];
            if (!is_legal(d.mask, d.phase, edge.action)) continue;
            RootMove move;
            move.action = edge.action;
            move.prior = edge.prior;
            move.visits = edge.visits;
            move.log_prior = root_logp[e];
            move.q = root_q[e];
            move.policy = exp(root_logp[e] + root_sigma[e] - top) / z;
            for (int q = 0; q < NUM_PLAYERS; ++q) {
                move.value[q] = edge_value(edge, q);
            }
            result.root.push_back(move);
        }
        finished = true;
    }

    void start(const Board& b, const GameState& state, const BeliefState& belief,
               const Decision& d, uint64_t s) {
        if (d.kind != DecisionKind::PLAYER) {
            throw invalid_argument("Search::run: not a player decision");
        }
        const bool two = b.rules.num_players == 2;
        if (config.values == LeafValues::ZERO_SUM && !two) {
            throw invalid_argument("Search: zero-sum values need a 2-player game");
        }
        zero_sum = config.values == LeafValues::ZERO_SUM ||
                   (config.values == LeafValues::AUTO && two);
        exact_chance = config.chance == ChanceMode::EXACT ||
                       (config.chance == ChanceMode::AUTO && two);
        gumbel = config.root == RootMode::GUMBEL;
        result = SearchResult{};
        requests.clear();
        wait = Wait::NONE;
        finished = false;
        root_d = d;
        if (d.n_legal == 1) {
            result.action = nth_legal(d.mask, d.phase, 0);
            result.forced = true;
            finished = true;
            return;
        }
        board = &b;
        me = d.player;
        seed = s;
        evaluations = 0;
        max_depth = 0;

        // What the searcher may know: the public state and its own cards; its own row of the
        // belief (the public counters ride along). Nothing below reads `state` or `belief`
        // again.
        seen = GameState{};
        seen.pub = state.pub;
        seen.hid.hands[me] = state.hid.hands[me];
        seen.hid.dev_held[me] = state.hid.dev_held[me];
        if (state.pub.current_player == me) {
            seen.hid.dev_bought_this_turn = state.hid.dev_bought_this_turn;
        }
        known = belief;
        for (int o = 0; o < NUM_PLAYERS; ++o) known.hand[o] = belief.hand[me];

        encode_mask(d, mask);
        if (config.simulations <= 1) {
            requests.push_back({board, &seen, &known, me});
            wait = Wait::ROOT;
            return;
        }

        const int n_deals = min(config.determinizations, config.simulations);
        deals.clear();
        for (int k = 0; k < n_deals; ++k) {
            Deal deal;
            const uint64_t deal_seed =
                random_u64(seed, DETERMINIZE_STREAM, static_cast<uint64_t>(k));
            deal.state = resample_hidden(b, seen, known, me, deal_seed);
            deal.belief = resampled_belief(known, deal.state, me);
            deals.push_back(deal);
        }
        nodes.clear();
        pool.clear();
        nodes.emplace_back();
        nodes[0].player = me;
        nodes[0].phase = d.phase;
        sim_index = 0;
        in_sim = false;
        root_pick = -1;
        root_net_value = 0;
        pump();
    }

    // The final choice among the root's moves legal in d (see search.h): the edge's index, or
    // -1 if none was visited.
    int choose(const Decision& d) {
        const vector<Edge>& edges = nodes[0].edges;
        if (gumbel) {
            uint32_t most = 0;
            for (const Edge& e : edges) most = max(most, e.visits);
            return most > 0 ? best_root_edge(most) : -1;
        }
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
    if (!(config.root_noise >= 0 && config.root_noise <= 1)) {
        throw invalid_argument("Search: root_noise must be in [0, 1]");
    }
    if (!(config.root_alpha > 0)) throw invalid_argument("Search: root_alpha must be > 0");
    if (config.root == RootMode::GUMBEL) {
        if (config.gumbel_m < 1) throw invalid_argument("Search: gumbel_m must be >= 1");
        if (!(config.gumbel_scale >= 0) || !(config.c_visit >= 0) || !(config.c_scale >= 0)) {
            throw invalid_argument("Search: gumbel_scale, c_visit and c_scale must be >= 0");
        }
        if (config.temperature > 0 || config.root_noise > 0) {
            throw invalid_argument("Search: a Gumbel root takes no temperature or root noise");
        }
    }
    if (config.max_simulations != 0 && config.max_simulations < config.simulations) {
        throw invalid_argument("Search: max_simulations must be 0 or >= simulations");
    }
    if (!(config.extend_ratio > 0 && config.extend_ratio <= 1)) {
        throw invalid_argument("Search: extend_ratio must be in (0, 1]");
    }
    if ((config.early_stop || config.max_simulations > 0) &&
        (config.root == RootMode::GUMBEL || config.temperature > 0)) {
        throw invalid_argument("Search: adaptive budgets need a PUCT root and temperature 0");
    }
    if (config.leaf == Leaf::VALUE && !e.has_value()) {
        throw invalid_argument("Search: value leaves need a network with a value head");
    }
}

Search::~Search() = default;

const SearchConfig& Search::config() const { return impl_->config; }

SearchResult Search::run(const Board& board, const GameState& state, const BeliefState& belief,
                         const Decision& d, uint64_t seed) {
    // The stepwise search with every request evaluated alone, in order.
    Impl& m = *impl_;
    start(board, state, belief, d, seed);
    vector<float> logits;
    vector<float> values;
    const bool value = m.eval.has_value();
    while (!m.requests.empty()) {
        const size_t n = m.requests.size();
        logits.resize(n * MASK_SIZE);
        values.resize(n);
        for (size_t k = 0; k < n; ++k) {
            m.eval.evaluate(&m.requests[k], 1, nullptr, logits.data() + k * MASK_SIZE,
                            value ? values.data() + k : nullptr, m.scratch);
        }
        answer(logits.data(), value ? values.data() : nullptr);
    }
    return m.result;
}

void Search::start(const Board& board, const GameState& state, const BeliefState& belief,
                   const Decision& d, uint64_t seed) {
    impl_->start(board, state, belief, d, seed);
}

const vector<EvalPosition>& Search::requests() const { return impl_->requests; }

void Search::answer(const float* logits, const float* win_prob) {
    impl_->answer(logits, win_prob);
}

bool Search::done() const { return impl_->finished; }

vector<ChanceNodeStats> Search::chance_nodes() const {
    const Impl& m = *impl_;
    vector<int> depth(m.nodes.size(), 0);
    for (size_t n = 0; n < m.nodes.size(); ++n) {
        for (const Edge& e : m.nodes[n].edges) {
            for (int c = e.child; c >= 0; c = m.nodes[c].alt) depth[c] = depth[n] + 1;
        }
    }
    vector<ChanceNodeStats> out;
    for (size_t n = 0; n < m.nodes.size(); ++n) {
        const Node& node = m.nodes[n];
        if (node.kind != Kind::CHANCE) continue;
        ChanceNodeStats st;
        st.visits = node.visits;
        st.depth = depth[n];
        for (const Edge& e : node.edges) {
            st.outcome_visits[e.action.arg] = e.visits;
            st.mass[e.action.arg] = e.mass;
        }
        out.push_back(st);
    }
    return out;
}

const SearchResult& Search::result() const {
    if (!impl_->finished) throw logic_error("Search::result: the search is not done");
    return impl_->result;
}

}  // namespace catan
