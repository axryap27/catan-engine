#pragma once
// One game as selfplay drives it (rollout.cpp, expert.cpp): exactly as the Python module's Game
// with auto_chance (bind/python/module.cpp) drives it. Apply the decider's action, feed the
// events to every observer's belief, then resolve chance from the board seed until a player
// must act or the game is over.

#include <cstdint>

#include "catan/belief.h"
#include "catan/board.h"
#include "catan/chance.h"
#include "catan/rules.h"

namespace catan::selfplay_detail {

// One game: board, true state, every observer's belief, the pending decision.
struct Game {
    uint64_t seed;
    Board board;
    GameState state;
    BeliefState belief;
    Decision decision;
    uint8_t winner = NONE;  // from the GAME_OVER event; NONE if a turn or action cap ended it

    Game(uint64_t seed_, bool standard, Variant variant = Variant::STANDARD)
        : seed(seed_),
          board(variant == Variant::STANDARD
                    ? (standard ? standard_board() : random_board(seed_))
                    : (standard ? standard_board(variant) : random_board(seed_, variant))),
          state(initial_state(board)),
          belief(initial_belief()),
          decision(next_decision(board, state)) {
        resolve_chance();
    }

    void absorb(const EventList& events) {
        observe(belief, state.pub, events);
        for (const Event& e : events) {
            if (e.type == EventType::GAME_OVER) winner = e.player;
        }
    }

    void resolve_chance() {
        while (decision.kind == DecisionKind::CHANCE) {
            absorb(apply_chance(board, state, sample_chance(decision.chance, state, seed)));
            decision = next_decision(board, state);
        }
    }

    void act(Action a) {
        absorb(apply(board, state, a));
        decision = next_decision(board, state);
        resolve_chance();
    }
};

}  // namespace catan::selfplay_detail
