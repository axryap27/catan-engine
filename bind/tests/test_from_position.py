"""Game.from_position: a game rebuilt from its board(), state_dict() and dice_state() is the same
game to every rule, encoder and player, whatever the cards its observer cannot see are said to be."""

import copy

import catan_engine as ce
import numpy as np
import pytest

P = ce.Phase
INSIDE = {P.STEAL, P.YOP_PICK, P.MONOPOLY_PICK, P.EXCHANGE_RECV}


def rebuild(g, state=None, **board):
    return ce.Game.from_position({**g.board(), **board}, state or g.state_dict(), g.dice_state())


def positions(seeds, greedy=0.7):
    """Games at every decision of dcog games, played partly by the greedy bot."""
    for seed in seeds:
        g = ce.Game(seed, variant="dcog1v1")
        rng = np.random.default_rng(seed)
        while not g.done:
            yield g
            legal = g.legal_actions()
            g.step(*(g.greedy_action() if rng.random() < greedy else legal[rng.integers(len(legal))]))


def plain(g):
    return {k: v for k, v in g.state_dict().items() if k != "ply"}


def test_round_trip():
    n, phases = 0, set()
    for g in positions(range(1, 7)):
        if g.phase in INSIDE or (g.phase == P.DISCARD and g.state_dict()["discard_floor"]):
            continue
        h = rebuild(g)
        assert plain(h) == plain(g)
        assert h.dice_state() == g.dice_state() and h.legal_actions() == g.legal_actions()
        assert h.decider == g.decider and h.bank == g.bank and h.vp == g.vp
        for p in (0, 1):
            np.testing.assert_array_equal(h.observation(p), g.observation(p))
            np.testing.assert_array_equal(h.rules_observation(p), g.rules_observation(p))
            np.testing.assert_array_equal(h.graph_observation(p), g.graph_observation(p))
        phases.add(g.phase)
        n += 1
    assert n > 1500 and phases == {P.SETUP, P.ROLL, P.DISCARD, P.MOVE_ROBBER, P.MAIN, P.ROAD_BUILDING}


def test_unseen_cards_change_nothing_the_seat_sees():
    n = 0
    for g in positions(range(20, 24), greedy=1.0):
        me, state = g.decider, g.state_dict()
        held, deck = state["dev_held"], state["dev_deck"]
        if g.phase in INSIDE or state["discard_floor"] or me != g.current_player:
            continue
        for a in range(5):      # swap a card of the opponent's for another type from the deck
            b = next((b for b in (0, 2, 3, 4) if b != a and deck[b]), None)
            if held[1 - me][a] and b is not None:
                other = copy.deepcopy(state)
                other["dev_held"][1 - me][a] -= 1
                other["dev_held"][1 - me][b] += 1
                h = rebuild(g, other)
                np.testing.assert_array_equal(h.graph_observation(me), g.graph_observation(me))
                np.testing.assert_array_equal(h.observation(me), g.observation(me))
                assert h.legal_actions() == g.legal_actions()
                n += 1
    assert n > 50


def test_bad_positions_are_refused():
    g = next(g for g in positions([3]) if g.phase == P.MAIN and g.turn > 20 and sum(g.hand(g.decider)))
    state, dice = g.state_dict(), g.dice_state()

    def refused(match, board=None, dice=dice, **changes):
        with pytest.raises(ValueError, match=match):
            ce.Game.from_position({**g.board(), **(board or {})}, {**state, **changes}, dice)

    refused("start of a move", phase=P.YOP_PICK)
    refused("start of a move", phase=P.TERMINAL)
    refused("too many", hands=[[20, 0, 0, 0, 0], [0] * 5])
    refused("out of range", hands=[[-1, 0, 0, 0, 0], [0] * 5])
    refused("road_len", road_len=[14, 14])
    refused("too many", dev_held=[[0, 6, 0, 0, 0], [0] * 5])
    refused("current_player", current_player=2)
    refused("bad value", phase="main")
    refused("above last turn", dev_held=[[0, 2, 0, 0, 0], [0, 2, 0, 0, 0]], vp_at_turn_end=[13, 13])
    refused("deck", dice={**dice, "left": [6] * 11})
    refused("recent", dice={**dice, "recent": [1] * 6})
    refused("one desert", board={"hex_type": [5] * 19, "token": [0] * 19})
    refused("harbor", board={"ports": [g.board()["ports"][0]] * 9})
    missing = {k: v for k, v in state.items() if k != "hands"}
    with pytest.raises(ValueError, match="missing 'hands'"):
        ce.Game.from_position(g.board(), missing, dice)
    with pytest.raises(ValueError, match="2-player"):
        ce.Game.from_position(g.board(), state, dice, variant="standard")
