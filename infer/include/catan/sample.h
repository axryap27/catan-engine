#pragma once
#include <cstdint>

#include "catan/action.h"
#include "catan/types.h"

// Choosing a move from the network's logits: the distribution of train/catan_rl/actions.py.
//
// The network gives one logit per entry of the legal-move mask (encode.h's layout: 13 types,
// then the argument sections). A move is two choices, so its probability is a product:
//
//     P(type, arg) = softmax over legal types (type logits)[type]
//                  * softmax over the type's legal arguments (its section's logits)[arg]
//
// Each type owns at most one argument section (arg_section): BUILD_SETTLEMENT the settlement
// mask, BUILD_CITY the city mask, BUILD_ROAD edges, MOVE_ROBBER tiles, STEAL players,
// BANK_EXCHANGE and DISCARD resources, PLAY_DEV dev cards except in YOP_PICK and MONOPOLY_PICK,
// where its argument names a resource. The rest (ROLL, BUY_DEV, END_TURN, the trade types)
// take no argument: arg 0, P(type) alone. Illegal entries have probability exactly 0.
//
// `mask` is an encode_mask() buffer (MASK_SIZE bytes, nonzero = legal); `phase` is the phase of
// the decision (the one-hot the observation carries, which actions.phase_of reads). The engine
// guarantees a legal type, and a legal argument for every legal type that takes one.

namespace catan {

struct ArgSection {
    int offset = 0;  // first entry in the mask and the logits
    int size = 0;    // 0: the type takes no argument
};

// The argument section of `type` (0..NUM_ACTION_TYPES - 1) chosen in `phase`.
ArgSection arg_section(Phase phase, int type);

struct SampledMove {
    uint8_t type = 0;
    uint8_t arg = 0;
    float log_prob = 0;  // log P(type, arg), computed in double from the float logits
};

// A uniform value in (0, 1] from 64 random bits: ((r >> 11) + 1) / 2^53.
double unit_interval(uint64_t r);

// Draws a move by inverse CDF, as actions.sample_np does: the type is the first legal one whose
// cumulative probability reaches u_type, then the argument likewise with u_arg; both in (0, 1].
SampledMove sample_move(const float* logits, const uint8_t* mask, Phase phase, double u_type,
                        double u_arg);

// log P(type, arg) of a legal move (what actions.log_prob_entropy gives it), in double.
double move_log_prob(const float* logits, const uint8_t* mask, Phase phase, int type, int arg);

// The network's top move, actions.mode: the legal type with the largest logit, then that type's
// legal argument with the largest logit (arg 0 for a type without one); ties go to the lower
// index, as torch's argmax gives them. Not always the single most likely move: a type whose
// probability is spread over many arguments can win the first choice.
Action top_move(const float* logits, const uint8_t* mask, Phase phase);

// The most legal moves a decision can have: every head entry at once (225, MASK_SIZE) bounds it.
inline constexpr int MAX_LEGAL_MOVES = 256;

// Every legal move with its probability P(type, arg), in nth_legal's order (by type, then arg
// ascending), into moves[] and probs[] (room for MAX_LEGAL_MOVES each). Returns their number.
// The probabilities are those of move_log_prob, computed once per softmax.
int legal_move_probs(const float* logits, const uint8_t* mask, Phase phase, Action* moves,
                     double* probs);

// The random bot of train/catan_rl/rollout.py (actions.uniform_legal_np): a uniformly random
// legal type (r_type % the number of legal types), then a uniformly random legal argument of its
// section (r_arg % their number); arg 0 for a type without one. Not the C++ random policy of
// eval/, which is uniform over all legal moves.
Action uniform_legal_move(const uint8_t* mask, Phase phase, uint64_t r_type, uint64_t r_arg);

}  // namespace catan
