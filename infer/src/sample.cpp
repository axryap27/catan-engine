// The two-part move distribution over a network's logits (see sample.h).
//
// Each part is a softmax over the legal entries of one stretch of the logits: the 13 types, or
// one argument section. Illegal entries are simply skipped, which is what actions.py's large
// negative logit achieves (their probability comes out exactly 0 there too). The arithmetic is
// in double from the float logits, so the log-probabilities are at least as accurate as
// torch's float32 log_softmax, and agree with it to about 1e-6.

#include "catan/sample.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "catan/encode.h"

using namespace std;

namespace catan {

namespace {

constexpr int MAX_ENTRIES = NUM_EDGES;  // the largest section (72); the types are 13

// One categorical choice over entries [0, n) of `logits` whose `mask` byte is nonzero.
struct Pick {
    int index = -1;
    double log_prob = 0;
};

// The softmax's maximum and normaliser over the legal entries: log P(i) = logits[i] - max -
// log(total). p (if not null) receives the unnormalised probabilities, 0 for illegal entries.
struct Softmax {
    double max = -numeric_limits<double>::infinity();
    double total = 0;
};

Softmax softmax(const float* logits, const uint8_t* mask, int n, double* p) {
    Softmax s;
    for (int i = 0; i < n; ++i) {
        if (mask[i] && logits[i] > s.max) s.max = logits[i];
    }
    for (int i = 0; i < n; ++i) {
        const double e = mask[i] ? exp(static_cast<double>(logits[i]) - s.max) : 0.0;
        if (p) p[i] = e;
        s.total += e;
    }
    return s;
}

// Inverse CDF: the first legal entry whose cumulative probability reaches u * total (u in
// (0, 1]), as actions._pick counts the entries strictly below it. If rounding leaves the sum a
// hair short of the target, the last legal entry is taken.
Pick draw(const float* logits, const uint8_t* mask, int n, double u) {
    double p[MAX_ENTRIES];
    const Softmax s = softmax(logits, mask, n, p);
    const double target = u * s.total;
    Pick pick;
    double cum = 0;
    for (int i = 0; i < n; ++i) {
        if (!mask[i]) continue;
        pick.index = i;
        cum += p[i];
        if (cum >= target) break;
    }
    if (pick.index < 0) throw logic_error("sample_move: no legal entry to choose from");
    pick.log_prob = static_cast<double>(logits[pick.index]) - s.max - log(s.total);
    return pick;
}

// The k-th (0-based) nonzero entry of mask[0..n).
int nth_set(const uint8_t* mask, int n, int k) {
    for (int i = 0; i < n; ++i) {
        if (mask[i] && k-- == 0) return i;
    }
    return -1;
}

int count_set(const uint8_t* mask, int n) {
    int c = 0;
    for (int i = 0; i < n; ++i) c += mask[i] != 0;
    return c;
}

}  // namespace

ArgSection arg_section(Phase phase, int type) {
    const auto t = static_cast<ActionType>(type);
    // In the two "pick a resource" phases the only legal type is PLAY_DEV, and its argument is
    // a resource there, not a dev card.
    if (t == ActionType::PLAY_DEV && (phase == Phase::YOP_PICK || phase == Phase::MONOPOLY_PICK)) {
        return {MASK_RESOURCE, NUM_RES};
    }
    switch (t) {
        case ActionType::BUILD_SETTLEMENT:
            return {MASK_SETTLEMENT, NUM_VERTICES};
        case ActionType::BUILD_CITY:
            return {MASK_CITY, NUM_VERTICES};
        case ActionType::BUILD_ROAD:
            return {MASK_EDGE, NUM_EDGES};
        case ActionType::MOVE_ROBBER:
            return {MASK_TILE, NUM_HEXES};
        case ActionType::PLAY_DEV:
            return {MASK_DEVCARD, NUM_DEV};
        case ActionType::STEAL:
            return {MASK_PLAYER, 3};
        case ActionType::BANK_EXCHANGE:
        case ActionType::DISCARD:
            return {MASK_RESOURCE, NUM_RES};
        default:
            return {};
    }
}

double unit_interval(uint64_t r) {
    return static_cast<double>((r >> 11) + 1) * 0x1.0p-53;
}

SampledMove sample_move(const float* logits, const uint8_t* mask, Phase phase, double u_type,
                        double u_arg) {
    const Pick type = draw(logits + MASK_TYPE, mask + MASK_TYPE, NUM_ACTION_TYPES, u_type);
    SampledMove move;
    move.type = static_cast<uint8_t>(type.index);
    double log_prob = type.log_prob;
    const ArgSection section = arg_section(phase, type.index);
    if (section.size > 0) {
        const Pick arg = draw(logits + section.offset, mask + section.offset, section.size, u_arg);
        move.arg = static_cast<uint8_t>(arg.index);
        log_prob += arg.log_prob;
    }
    move.log_prob = static_cast<float>(log_prob);
    return move;
}

double move_log_prob(const float* logits, const uint8_t* mask, Phase phase, int type, int arg) {
    if (type < 0 || type >= NUM_ACTION_TYPES || !mask[MASK_TYPE + type]) {
        throw invalid_argument("move_log_prob: type " + to_string(type) + " is not legal");
    }
    const Softmax types = softmax(logits + MASK_TYPE, mask + MASK_TYPE, NUM_ACTION_TYPES, nullptr);
    double log_prob = static_cast<double>(logits[MASK_TYPE + type]) - types.max - log(types.total);
    const ArgSection section = arg_section(phase, type);
    if (section.size == 0) return log_prob;
    if (arg < 0 || arg >= section.size || !mask[section.offset + arg]) {
        throw invalid_argument("move_log_prob: arg " + to_string(arg) + " of type " +
                               to_string(type) + " is not legal");
    }
    const Softmax args =
        softmax(logits + section.offset, mask + section.offset, section.size, nullptr);
    // Summed as sample_move sums its two parts, so the two agree to the last bit.
    const double arg_part =
        static_cast<double>(logits[section.offset + arg]) - args.max - log(args.total);
    return log_prob + arg_part;
}

Action top_move(const float* logits, const uint8_t* mask, Phase phase) {
    // First maximum over the legal entries of a stretch, -1 if none is legal.
    const auto argmax = [](const float* l, const uint8_t* m, int n) {
        int best = -1;
        for (int i = 0; i < n; ++i) {
            if (m[i] && (best < 0 || l[i] > l[best])) best = i;
        }
        return best;
    };
    const int type = argmax(logits + MASK_TYPE, mask + MASK_TYPE, NUM_ACTION_TYPES);
    if (type < 0) throw logic_error("top_move: no legal type");
    Action a{static_cast<ActionType>(type), 0};
    const ArgSection section = arg_section(phase, type);
    if (section.size == 0) return a;
    const int arg = argmax(logits + section.offset, mask + section.offset, section.size);
    if (arg < 0) throw logic_error("top_move: a legal type with no legal argument");
    a.arg = static_cast<uint8_t>(arg);
    return a;
}

int legal_move_probs(const float* logits, const uint8_t* mask, Phase phase, Action* moves,
                     double* probs) {
    double p_type[NUM_ACTION_TYPES];
    const Softmax types = softmax(logits + MASK_TYPE, mask + MASK_TYPE, NUM_ACTION_TYPES, p_type);
    int n = 0;
    for (int t = 0; t < NUM_ACTION_TYPES; ++t) {
        if (!mask[MASK_TYPE + t]) continue;
        const double pt = p_type[t] / types.total;
        const ArgSection section = arg_section(phase, t);
        if (section.size == 0) {
            moves[n] = {static_cast<ActionType>(t), 0};
            probs[n++] = pt;
            continue;
        }
        double p_arg[MAX_ENTRIES];
        const Softmax args =
            softmax(logits + section.offset, mask + section.offset, section.size, p_arg);
        for (int i = 0; i < section.size; ++i) {
            if (!mask[section.offset + i]) continue;
            moves[n] = {static_cast<ActionType>(t), static_cast<uint8_t>(i)};
            probs[n++] = pt * (p_arg[i] / args.total);
        }
    }
    return n;
}

Action uniform_legal_move(const uint8_t* mask, Phase phase, uint64_t r_type, uint64_t r_arg) {
    const int types = count_set(mask + MASK_TYPE, NUM_ACTION_TYPES);
    if (types == 0) throw logic_error("uniform_legal_move: no legal type");
    const int type = nth_set(mask + MASK_TYPE, NUM_ACTION_TYPES, static_cast<int>(r_type % types));
    Action a{static_cast<ActionType>(type), 0};
    const ArgSection section = arg_section(phase, type);
    if (section.size == 0) return a;
    const int args = count_set(mask + section.offset, section.size);
    if (args == 0) throw logic_error("uniform_legal_move: a legal type with no legal argument");
    a.arg = static_cast<uint8_t>(
        nth_set(mask + section.offset, section.size, static_cast<int>(r_arg % args)));
    return a;
}

}  // namespace catan
