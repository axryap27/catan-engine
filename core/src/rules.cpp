#include "catan/rules.h"

#include "catan/invariants.h"
#include "catan/mask.h"
#include "rules_internal.h"

using namespace std;

namespace catan {

using namespace detail;

namespace {

[[noreturn]] void unimplemented(Phase phase) {
    detail::unimplemented("phase", static_cast<int>(phase));
}
[[noreturn]] void unimplemented(ChanceKind kind) {
    detail::unimplemented("chance kind", static_cast<int>(kind));
}

// Phases that finish a dcog action begun by the previous decision: the bank trade's receive
// pick, Year of Plenty's and Monopoly's picks, and the steal after a robber move.
bool continues_action(Phase phase) {
    return phase == Phase::EXCHANGE_RECV || phase == Phase::YOP_PICK ||
           phase == Phase::MONOPOLY_PICK || phase == Phase::STEAL;
}

// Rules::action_cap: once the count reaches the cap, the game ends with no winner, but only
// between dcog actions (no chance owed, no continuation pending), as the dcog engine checks
// after each of its actions. A win by the capping action stands (check_victory ran first).
void check_action_cap(const Board& board, GameState& s, EventList& events) {
    PublicState& pub = s.pub;
    const uint16_t cap = board.rules.action_cap;
    if (cap == 0 || pub.phase == Phase::TERMINAL || pub.actions < cap) return;
    if (pub.pending_chance != 0 || continues_action(pub.phase)) return;
    pub.pending_discard.fill(0);  // the cap can land between two players' discards
    pub.discard_floor = 0;
    pub.free_roads = 0;
    pub.phase = Phase::TERMINAL;
    pub.action_capped = 1;
    events.push(event(EventType::GAME_OVER, NONE, 0));
}

// Checked build only: abort with the violated invariant after every transition.
void check_state([[maybe_unused]] const Board& board, [[maybe_unused]] const GameState& s) {
#if CATAN_CHECKED
    if (const char* why = invariant_violation(board, s)) {
        std::fprintf(stderr, "catan: invariant violated at ply %d: %s\n", s.pub.ply, why);
        std::abort();
    }
#endif
}

Decision chance_decision(const Board& board, const GameState& s) {
    Decision d{};
    d.kind = DecisionKind::CHANCE;
    d.phase = s.pub.phase;
    const auto kind = static_cast<ChanceKind>(s.pub.pending_chance);
    switch (kind) {
        case ChanceKind::DICE: d.chance = dice_dist(board, s); return d;
        case ChanceKind::STEAL: d.chance = steal_dist(s); return d;
        case ChanceKind::DEV_DRAW: d.chance = dev_draw_dist(s); return d;
        case ChanceKind::NONE: unimplemented(kind);
    }
    unimplemented(kind);
}

}  // namespace

Decision next_decision(const Board& board, const GameState& state) {
    const PublicState& pub = state.pub;
    if (pub.pending_chance != 0) return chance_decision(board, state);

    switch (pub.phase) {
        case Phase::SETUP: return setup_decision(board, pub);
        case Phase::ROLL: return roll_decision(state);
        case Phase::MAIN: return main_decision(board, state);
        case Phase::EXCHANGE_RECV: return exchange_recv_decision(board, state);
        case Phase::DISCARD: return discard_decision(state);
        case Phase::MOVE_ROBBER: return move_robber_decision(board, state);
        case Phase::STEAL: return steal_decision(board, state);
        case Phase::ROAD_BUILDING: return road_building_decision(state);
        case Phase::YOP_PICK: return yop_decision(state);
        case Phase::MONOPOLY_PICK: return monopoly_decision(state);
        case Phase::TERMINAL: {
            Decision d{};
            d.kind = DecisionKind::TERMINAL;
            d.phase = Phase::TERMINAL;
            return d;
        }
    }
    unimplemented(pub.phase);
}

EventList apply(const Board& board, GameState& state, Action action) {
    CATAN_CHECK(state.pub.pending_chance == 0);
    CATAN_CHECK(is_legal(next_decision(board, state).mask, state.pub.phase, action));

    // A dcog action is one of our decisions, or a run of them (bank trade, Year of Plenty,
    // Monopoly, robber and steal): the run's first decision counts, its continuations do not.
    const bool counted = board.rules.action_cap != 0 && !continues_action(state.pub.phase);

    EventList events;
    switch (state.pub.phase) {
        case Phase::SETUP: apply_setup(board, state, action, events); break;
        case Phase::ROLL: apply_roll(state, action, events); break;
        case Phase::MAIN: apply_main(board, state, action, events); break;
        case Phase::EXCHANGE_RECV: apply_exchange_recv(board, state, action, events); break;
        case Phase::DISCARD: apply_discard(state, action, events); break;
        case Phase::MOVE_ROBBER: apply_move_robber(board, state, action, events); break;
        case Phase::STEAL: apply_steal(board, state, action, events); break;
        case Phase::ROAD_BUILDING: apply_road_building(state, action, events); break;
        case Phase::YOP_PICK: apply_yop(state, action, events); break;
        case Phase::MONOPOLY_PICK: apply_monopoly(board, state, action, events); break;
        case Phase::TERMINAL: unimplemented(state.pub.phase);  // TERMINAL has no actions
    }
    if (counted) state.pub.actions = static_cast<uint16_t>(state.pub.actions + 1);
    if (state.pub.phase != Phase::SETUP) check_victory(board, state, events);
    check_action_cap(board, state, events);
    state.pub.ply = static_cast<uint16_t>(state.pub.ply + 1);
    check_state(board, state);
    return events;
}

EventList apply_chance(const Board& board, GameState& state, uint8_t outcome) {
    CATAN_CHECK(state.pub.pending_chance != 0);

    // Cleared before dispatch, so a handler that owes another chance can set it again.
    const auto kind = static_cast<ChanceKind>(state.pub.pending_chance);
    state.pub.pending_chance = 0;

    EventList events;
    switch (kind) {
        case ChanceKind::DICE: apply_dice(board, state, outcome, events); break;
        case ChanceKind::STEAL: apply_steal_outcome(state, outcome, events); break;
        case ChanceKind::DEV_DRAW: apply_dev_draw(state, outcome, events); break;
        case ChanceKind::NONE: unimplemented(kind);
    }
    check_victory(board, state, events);
    check_action_cap(board, state, events);
    state.pub.ply = static_cast<uint16_t>(state.pub.ply + 1);
    check_state(board, state);
    return events;
}

bool ended_by_cap(const Board& board, const PublicState& pub) {
    if (pub.phase != Phase::TERMINAL) return false;
    // A win never lands on the END_TURN that reaches the turn cap: end_turn ends the game first.
    return pub.action_capped != 0 ||
           (board.rules.turn_cap != 0 && pub.turn >= board.rules.turn_cap);
}

uint8_t winner(const Board& board, const PublicState& pub) {
    if (pub.phase != Phase::TERMINAL || ended_by_cap(board, pub)) return NONE;
    return pub.current_player;
}

bool robber_protected(const Board& board, const PublicState& pub, uint8_t seat) {
    return board.rules.friendly_robber_vp != 0 &&
           pub.public_vp[seat] < board.rules.friendly_robber_vp;
}

}  // namespace catan
