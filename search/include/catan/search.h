#pragma once
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "catan/action.h"
#include "catan/belief.h"
#include "catan/board.h"
#include "catan/decision.h"
#include "catan/evaluator.h"
#include "catan/network.h"
#include "catan/state.h"

// Look-ahead search for one decision, guided by a policy-value network behind evaluator.h's
// PositionEvaluator (an MLP or tiles Network through ObsEvaluator, or a GraphNet through
// GraphEvaluator):
// single-observer information-set Monte Carlo tree search (SO-ISMCTS; Cowling, Powley and
// Whitehouse 2012) over determinizations, with AlphaZero's PUCT selection, the network's move
// probabilities as priors and its value head at the leaves.
//
// Why one information-set tree rather than PIMC (one tree per determinization). Every player
// action in this engine is public; what is hidden is only the hands, the deck, and two chance
// outcomes (the card of a development draw, the resource of a steal). So the searcher's
// information sets after any sequence of public moves and outcomes it sees are exactly the nodes
// of one tree keyed by those moves and outcomes, the same tree for every determinization; only
// which opponent moves are legal varies with the dealt hands. One tree pools every simulation's
// statistics, where PIMC splits the budget (512 simulations over 8 determinizations is 64 per
// tree). And the searcher's own nodes, where its choices are made, have the same observation in
// every determinization, so their priors and its own value are exact; a PIMC tree's searcher
// instead plays every move below the root knowing the dealt hands (strategy fusion), choosing a
// robber hex or a steal victim it could not have chosen.
//
// The tree. A node is a point where the searcher sees something branch: a decision (any seat's;
// its edges are moves) or a chance event whose outcome the searcher observes: dice, its own
// development draws, steals it takes part in (edges are outcomes). Chance it cannot observe (an
// opponent's draw, a steal between two opponents) is sampled from the determinization and passed
// through without a node: the searcher cannot tell those outcomes apart, so they are one
// information set. The same path of edges can reach different kinds of point in different
// determinizations (a hidden VP card ends the game in one, a monopoly takes more cards in
// another), so a node is keyed by its path and its (kind, seat, phase).
//
// A simulation takes determinization i % determinizations (resample_hidden from the searcher's
// belief, seeds counter-based), and descends from the root. At a decision of seat p with at least
// two legal moves it picks, among the moves legal in this determinization,
//
//     argmax_a  Q_p(a) + c_puct P(a) sqrt(A(a)) / (1 + N(a))
//
// where Q_p(a) is p's mean backed-up value through a (unvisited: the node's mean for p, first-play
// urgency), N(a) its visits, and A(a) the node's visits in which a was legal: the parent's visit
// count when every determinization allows a, the subset-armed bandit's count when they disagree
// (opponents' legal moves depend on their dealt hands). P is the network's two-part move
// probability (sample.h) from p's own observation, renormalized over the moves legal now; it is
// computed the first time the node is reached with a choice, so at an opponent's node it comes
// from that first determinization's deal (an approximation; at the searcher's nodes it is exact).
// Forced decisions are passed through; chance outcomes come from the determinization's true
// distribution (dice, its deck, the victim's dealt hand): sampled, or stratified with
// ChanceMode::EXACT (the default in 2-player games, see ChanceMode).
//
// The simulation ends at the first decision with a choice whose node has no network output yet
// (only the searcher's, unless opponents are searched too), or at the end of the game, and backs
// up one value per seat:
//   * at the end of the game: 1 for the winner, 0 for the others (all 0 at the turn cap; 1/2
//     each with LeafValues::ZERO_SUM);
//   * Leaf::VALUE with LeafValues::ZERO_SUM (the default in 2-player games, see LeafValues): the
//     decider's value head w, 1 - w for the other seat, one forward pass per leaf;
//   * Leaf::VALUE with LeafValues::PER_SEAT: each seat's value head from its own observation of the determinized state
//     (seat q's belief there is the searcher's, with q's own dealt hand exact:
//     resampled_belief), clamped to [0, 1]; with value_share, divided by their sum. The value
//     head estimates the seat's (discounted) chance of winning. One forward pass is the
//     decider's, which also gives the node's priors; the other seats' cost one each, and are
//     computed only when opponents are searched (or value_share asks for them);
//   * Leaf::GREEDY_ROLLOUT / NETWORK_ROLLOUT: the game played out to its end by the greedy bot,
//     or by the network sampling its moves, in every seat (the decider's forward pass still
//     gives the node's priors).
//
// Opponents.
//   * OpponentModel::POLICY: an opponent's move is drawn from the network's priors at its node
//     (one forward pass from its observation, the first time the node is reached with a
//     choice), so only the searcher searches, and leaves are always the searcher's own
//     decisions. That matters for the value head, which was trained only on positions where its
//     observer is the one to move: read there, it is in its training distribution.
//   * OpponentModel::NETWORK: opponents searched like the searcher, each maximizing its own
//     value (max^n), so every leaf needs all four values, three of them (and at an opponent's
//     leaf, the searcher's own) read where the observer is not the one to move; in a 2-player
//     game with LeafValues::ZERO_SUM, one value instead, the decider's, always in distribution.
//   * OpponentModel::GREEDY: eval's greedy bot plays the opponents (no node): opponent-model
//     exploitation, sound only against that bot, and reported apart.
//
// The choice: the root move with the most visits (ties: the larger prior, then nth_legal's
// order), or with temperature T > 0 one drawn with probability proportional to N^(1/T). With at
// most 1 simulation nothing below the root is visited, so the search is skipped and the result
// is the network's top move (top_move): the plain network player. A forced decision is returned
// without a forward pass.
//
// The Gumbel root (RootMode::GUMBEL; Danihelka et al. 2022, as jvstokes/catan's search does it:
// halving_schedule, gumbel_sigma, choose_action). Only the root changes; every node below it
// keeps PUCT. A root candidate is one legal joint move (type, argument) of THIS engine decision,
// with prior P(type) P(argument | type). A move the reference makes in one action but this engine
// in several decisions (a bank trade's give then receive, Year of Plenty's two picks) is searched
// one decision at a time: the root chooses the first step, whose later steps are PUCT nodes of
// the tree below it, and each later step gets its own search when it is reached.
//   * The root is evaluated first, outside the budget (as in the reference): `simulations`
//     simulations then all go through a root move, simulations + 1 forward passes at most.
//   * Each move has a Gumbel draw g = gumbel_scale * Gumbel(0, 1); gumbel_scale 0 (the default,
//     for play) makes the search a deterministic function of the position and the deals' seed.
//   * With m = min(gumbel_m, legal moves), halving_schedule(m, simulations) says how many visits
//     the move simulated next must have: m moves share the first ~1/log2(m) of the budget, the
//     best half of them the next part, and so on down to 2. Among the moves with that count the
//     one with the largest score g + log P + sigma(q) is simulated.
//   * q is the completed Q (complete_q): the searcher's value of a visited move, and for an
//     unvisited one the mixed value of the root. sigma (gumbel_sigma) first rescales q to
//     [0, 1] by its min and max over the legal moves and then multiplies by
//     (c_visit + max N) c_scale. The min-max step makes it the same whatever affine scale the
//     values are on, so the reference's constants (50, 0.1, on values in [-1, 1]) carry over to
//     this engine's P(win) in [0, 1] unchanged. (A training target's temperature does not:
//     see train/catan_rl/mlx_net/az.py.)
//   * The choice is the best score among the moves with the most visits.
//   * Determinizations: a move's v-th visit uses deal v % determinizations, so the candidates of
//     a round are compared on the same deals (common random numbers), and each move's visits
//     cover the deals evenly. (With PUCT simulation i uses deal i % determinizations.)
//
// Adaptive budgets (SearchConfig::early_stop and ::max_simulations; PUCT root, temperature 0).
// Let b be the visits of the most visited root move and r those of the runner-up.
//   * early_stop: a simulation adds at most one root visit, so once r + (simulations left) < b
//     the choice is settled and the search stops. The move is always the one the full budget
//     would have chosen (test_search checks this); only the statistics are cut short.
//   * max_simulations: when the budget is spent with r >= extend_ratio * b, the search goes on
//     until that no longer holds or max_simulations have run. This can change the move, which is
//     its purpose. With both, the early stop also waits until the extension is ruled out,
//     r + left < extend_ratio * b, so it never changes the move of the extended search either.
//
// No cheating. run() is handed the true state (the driver's), but first copies out of it what
// the searcher may know, the public state and its own cards, and out of the belief only the
// searcher's row; everything after reads those copies. A different deal of the hidden cards
// consistent with the searcher's observations therefore gives bit-for-bit the same search
// (test_search checks this).
//
// Players and chance. Seats are those of the board's rules (rules.num_players: 4, or 2 in the
// dcog 1v1 game; values of empty seats stay 0). Every chance outcome is drawn from the pending
// CHANCE decision's distribution, which for dice is dice_distribution(board, pub, current
// player): under balanced dice (dcog1v1) the exact deck-and-history weights, which the
// determinizations share since the dice state is public.
//
// Determinism. A search runs on one thread; every random draw is random_u64(seed, stream, n)
// with a counter n: determinization k resamples with random_u64(seed, 7, k), simulation i draws
// its chance outcomes and rollout moves from key random_u64(seed, 8, i), and the temperature
// draw is random_u64(seed, 9, 0). The same inputs and seed give the same result on any thread
// (streams 7..9 follow rng.h's 1..5 and selfplay's 6). Root noise draws from stream 11, the
// Gumbel draws from stream 13 (selfplay's az.h uses 12).

namespace catan {

enum class OpponentModel : uint8_t {
    NETWORK,  // opponents searched with the network's priors and their own values (max^n)
    POLICY,   // opponents' moves drawn from the network's priors; only the searcher searches
    GREEDY,   // opponents play the greedy bot: opponent-model exploitation
};

// How a value leaf's numbers become every seat's backed-up value.
//   * PER_SEAT: each seat's value head from its own observation (see above); in a 2-player game
//     at an opponent's leaf that reads the searcher's value where the searcher is not the one to
//     move, an input the value head never trained on, and costs a second forward pass.
//   * ZERO_SUM (2 players only): one forward pass, the decider's; its value w is the decider's
//     and 1 - w the other seat's (the value is a win probability). The leaf is then always read
//     where its observer is the one to move. A game ended by the turn cap is worth 1/2 to each.
//   * AUTO: ZERO_SUM when the board's rules have 2 players, else PER_SEAT.
enum class LeafValues : uint8_t { AUTO, PER_SEAT, ZERO_SUM };

// How the outcomes of chance events the searcher observes are chosen (dice, its own development
// draws, steals it takes part in).
//   * SAMPLED: one outcome per simulation drawn from the determinization's distribution; the
//     chance node's value is the plain mean of its simulations.
//   * EXACT: stratified. The simulation descends into the outcome possible in its determinization
//     with the largest p(o) / (N(o) + 1), p(o) the outcome's probability averaged over the
//     node's visits so far (exact for dice, whose distribution is public; for draws and steals it
//     depends on the dealt hidden cards), N(o) its visits; visits then follow the probabilities
//     deterministically. A move whose child is a chance node (forced decisions passed through) is
//     valued at the probability-weighted mean of the visited outcomes' means, renormalized over
//     their mass (jvstokes/catan's search: select_outcome and node_value0).
//   * AUTO: EXACT when the board's rules have 2 players, else SAMPLED.
// Chance the searcher does not observe is always sampled (no node).
enum class ChanceMode : uint8_t { AUTO, SAMPLED, EXACT };

// The option names of LeafValues ("auto", "perseat", "zerosum") and ChanceMode ("auto",
// "sampled", "exact"); std::invalid_argument for any other.
inline LeafValues leaf_values_from(const std::string& name) {
    if (name == "auto") return LeafValues::AUTO;
    if (name == "perseat") return LeafValues::PER_SEAT;
    if (name == "zerosum") return LeafValues::ZERO_SUM;
    throw std::invalid_argument("leaf values must be auto, perseat or zerosum, got " + name);
}
inline ChanceMode chance_mode_from(const std::string& name) {
    if (name == "auto") return ChanceMode::AUTO;
    if (name == "sampled") return ChanceMode::SAMPLED;
    if (name == "exact") return ChanceMode::EXACT;
    throw std::invalid_argument("chance mode must be auto, sampled or exact, got " + name);
}

// How simulations are shared among the root's moves, and the move chosen (see above).
enum class RootMode : uint8_t {
    PUCT,    // as every other node; the most visited move
    GUMBEL,  // Gumbel noise + sequential halving; the best score among the most visited
};

// "puct" or "gumbel"; std::invalid_argument for any other.
inline RootMode root_mode_from(const std::string& name) {
    if (name == "puct") return RootMode::PUCT;
    if (name == "gumbel") return RootMode::GUMBEL;
    throw std::invalid_argument("root must be puct or gumbel, got " + name);
}

enum class Leaf : uint8_t {
    VALUE,            // the value head, from every seat's own observation
    GREEDY_ROLLOUT,   // play the determinized game to its end with the greedy bot in every seat
    NETWORK_ROLLOUT,  // ... with the network sampling its moves in every seat
};

// The defaults are the best of a sweep against 3 greedy bots with the PPO network of
// clone-tiles-ppo (README: Search). c_puct is small because the value head's numbers are: a
// discounted chance of winning, mostly 0.05 to 0.5, so moves differ by hundredths. Rollout
// leaves (0 or 1 per simulation) want a larger one, about 0.5.
struct SearchConfig {
    int simulations = 128;      // per searched decision; 0 or 1: the network's top move
    int determinizations = 8;   // hidden deals; simulation i uses deal i % determinizations
    double c_puct = 0.05;       // exploration weight
    double temperature = 0;     // 0: most visited root move; else sample by N^(1/T)
    OpponentModel opponents = OpponentModel::NETWORK;
    Leaf leaf = Leaf::VALUE;
    bool value_share = false;   // leaf values divided by their sum over the seats
    // Exploration noise at the root (AlphaZero): the root's priors become
    // (1 - root_noise) P + root_noise Dir(root_alpha) over its legal moves, the Dirichlet drawn
    // from random_u64(seed, 11, n). 0: none (play); self-play for training uses about 0.25.
    double root_noise = 0;
    double root_alpha = 0.3;
    LeafValues values = LeafValues::AUTO;  // value_share applies only to PER_SEAT
    ChanceMode chance = ChanceMode::AUTO;
    RootMode root = RootMode::PUCT;
    // RootMode::GUMBEL only (temperature and root_noise must then be 0: the Gumbel draws are
    // its exploration).
    int gumbel_m = 16;          // most root moves considered
    double gumbel_scale = 0;    // 0: deterministic (play); self-play for training uses 1
    double c_visit = 50;        // sigma's constants
    double c_scale = 0.1;
    // Adaptive budgets (see above); off by default.
    bool early_stop = false;    // stop once the runner-up cannot catch up
    int max_simulations = 0;    // extend close decisions up to this many; 0: never
    double extend_ratio = 0.3;  // close: runner-up visits >= extend_ratio * the most visits
};

// ---- the Gumbel root's arithmetic (exposed for tests and trainers) ------------------------------

// Per simulation k < simulations, the visits the root move simulated next must already have:
// rounds over m, m/2, ... 2 moves (never fewer than 2 when m >= 2), each giving its moves
// max(1, simulations / (ceil(log2 m) * moves)) visits, repeated at 2 until the budget is spent.
std::vector<int> halving_schedule(int m, int simulations);

// The completed Q of n moves (any affine value scale): out[i] = q[i] where visits[i] > 0, else
//     (root_value + N * sum_visited(prior q) / sum_visited(prior)) / (N + 1),  N = sum visits,
// or root_value when nothing was visited.
void complete_q(const double* prior, const uint32_t* visits, const double* q, int n,
                double root_value, double* out);

// sigma(q) of completed values (see above): (c_visit + max visits) c_scale (q - min) / (max - min).
void gumbel_sigma(const double* completed, const uint32_t* visits, int n, double c_visit,
                  double c_scale, double* sigma);

// One chance node of the last search's tree (Search::chance_nodes, for tests and diagnostics).
struct ChanceNodeStats {
    uint32_t visits = 0;
    int depth = 0;  // nodes above it on its path, the root's depth 0
    // Per outcome (ChanceDist's index): visits, and the probability summed over the node's
    // selections in which the outcome was possible (EXACT; divided by visits: the mean p(o)).
    std::array<uint32_t, 11> outcome_visits{};
    std::array<double, 11> mass{};
};

// One root move after a search.
struct RootMove {
    Action action{};
    double prior = 0;      // P(move) from the searcher's observation
    uint32_t visits = 0;
    // Every seat's mean backed-up value through it (0 if unvisited); the searcher's is
    // value[d.player].
    std::array<double, NUM_PLAYERS> value{};
    // The network's log P(move), before any root noise (a joint move's logit, normalized).
    double log_prior = 0;
    double q = 0;       // the searcher's completed Q (complete_q), P(win) in [0, 1]
    double policy = 0;  // the improved policy: softmax over the legal moves of log_prior + sigma(q)
};

struct SearchResult {
    Action action{};
    bool forced = false;   // one legal move: returned without a forward pass
    int simulations = 0;   // simulations run (0 when forced or with simulations <= 1)
    int evaluations = 0;   // network forward passes (rollouts' included)
    int nodes = 0;         // tree nodes built
    int max_depth = 0;     // most nodes on one simulation's path, the leaf included
    // The root's own value for the searcher, before any look-ahead (the value head's, or the
    // rollout's with rollout leaves); NaN when nothing was searched.
    double root_value = std::numeric_limits<double>::quiet_NaN();
    std::vector<RootMove> root;  // the root's legal moves in nth_legal's order (searched only)
};

class Search {
public:
    // std::invalid_argument for a negative budget, determinizations < 1, a negative c_puct or
    // temperature, a Gumbel root with bad constants, temperature or root noise, bad
    // adaptive settings or ones with a Gumbel root or a temperature, or value leaves with a net
    // that has no value head. `evaluator` must outlive this.
    Search(const PositionEvaluator& evaluator, const SearchConfig& config);
    // The same with a Network read through encode() (ObsEvaluator); `net` must outlive this.
    Search(const Network& net, const SearchConfig& config);
    ~Search();
    Search(const Search&) = delete;
    Search& operator=(const Search&) = delete;

    const SearchConfig& config() const;

    // Chooses d.player's move in `state` (d = next_decision(board, state), a PLAYER decision).
    // Reads only what d.player may know (see above). The result's action is legal in d.mask.
    SearchResult run(const Board& board, const GameState& state, const BeliefState& belief,
                     const Decision& d, uint64_t seed);

    // The same search in steps, so that a caller running many searches (selfplay's az.h) can
    // evaluate their positions together in one batched forward pass:
    //
    //     search.start(board, state, belief, d, seed);
    //     while (!search.done()) {
    //         const auto& r = search.requests();   // positions waiting on the network
    //         ... logits (r.size() x MASK_SIZE, encode.h's layout) and P(win) (r.size()) of
    //             each r[k] from r[k].seat's view (PositionEvaluator::forward)
    //         search.answer(logits, win_prob);
    //     }
    //     const SearchResult& result = search.result();
    //
    // run() is exactly this with each request evaluated alone, so the steps give run()'s result
    // whenever the network gives the same numbers in a batch as alone (GraphNet's portable
    // backend). A simulation asks at most once per node: at its leaf (the decider's logits and
    // value first, then, with per-seat values, the other seats' values when they are read;
    // zero-sum values ask for the decider's alone; win_prob may be null only for rollout
    // leaves), or at an opponent's node under OpponentModel::POLICY (logits only).
    // The requests point into the search and the board must outlive it; they stay valid until
    // the next answer() or start(). std::logic_error for an answer() with nothing pending, or a
    // result() before done().
    void start(const Board& board, const GameState& state, const BeliefState& belief,
               const Decision& d, uint64_t seed);
    bool done() const;
    const std::vector<EvalPosition>& requests() const;
    void answer(const float* logits, const float* win_prob);
    const SearchResult& result() const;

    // The chance nodes of the last search's tree, in creation order (empty before any search).
    std::vector<ChanceNodeStats> chance_nodes() const;

private:
    Search(std::unique_ptr<ObsEvaluator> owned, const PositionEvaluator* evaluator,
           const SearchConfig& config);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace catan
