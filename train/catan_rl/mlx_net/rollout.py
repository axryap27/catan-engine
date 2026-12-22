"""The rollout contract for MLX PPO: the adapter from a source's raw batch, GAE, and sources.

A *rollout source* is any callable

    source(weights_path: str, opponents: list[dict], n_games: int, seed: int) -> dict[str, ndarray]

weights_path   the C++-format export (graphnet_export) of the learner's current net.
opponents      who the learner plays, as dicts whose "games" sum to n_games:
                 {"kind": "mirror", "games": k}                                  both seats learner
                 {"kind": "snapshot", "id": i, "path": bin, "games": k}          learner vs a pool net
               The game's opponent is reported back through the optional "opponent" array.
seed           the rollout's seed (a pure function of the run seed and the update number).

and returns a raw batch (numpy arrays) over N recorded learner decisions. Names below are the
canonical ones; ALIASES is the ONE place to rename what the real C++ binding calls them, and
adapt() is the one place to change the structure.

  per decision (length N)
    x        float32 [N, input_size]   flat GraphNet input (GraphConfig.flat_size)
    mask     uint8   [N, mask_size]    legal moves
    phase    int     [N]               ce.Phase value (actions.phase_of(obs)): picks the argument
                                       section (YOP_PICK / MONOPOLY_PICK -> resource)
    type     int     [N]               move type 0..12   (actions.py's (type, arg) pair;
    arg      int     [N]               arg within the type's section, 0 for no-arg types.
                                       actions.py has no flat move index; if the binding emits
                                       one, decode it in a "type"/"arg" alias function here)
    logp     float32 [N]               behaviour log P(type, arg) (two-part, masked)
    value    float32 [N]               behaviour net's P(win) in [0, 1]
    game     int     [N]               game id, dense 0..G-1
    seat     int     [N]               seat that decided (optional, default 0)
    step     int     [N]               order of decisions within (game, seat)
    reward   float32 [N]  (optional)   shaping reward received right after the decision, in
                                       P(win) units (raw: the trainer applies the annealing)
  per game (length G)
    winner   int     [G]               winning seat, -1 = no winner (action-capped draw)
    capped   bool    [G]  (optional)   True = the game hit the action cap (outcome draw_value for
                                       every seat, whatever winner says)
    n_seats  int (scalar, default 2)   seats per game (only used with `winner`)
    outcomes float32 [G, S] (alternative to winner/n_seats) learner outcome per seat, NaN = the
                                       seat was not recorded / not a learner
    opponent int     [G]  (optional)   index into `opponents` of the game's opponent

Outcomes: win 1, loss 0, draw / capped `draw_value` (config, default 0: a capped game is a
loss, jvstokes' convention; 0.5 is the other sensible choice).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# canonical name -> accepted names in a raw batch. Edit here to match the C++ binding.
ALIASES: dict[str, tuple[str, ...]] = {
    "x": ("x", "obs"), "mask": ("mask",), "phase": ("phase", "phases"),
    "type": ("type", "action_type", "types"), "arg": ("arg", "action_arg", "args"),
    "logp": ("logp", "log_prob"), "value": ("value", "values"), "game": ("game", "game_id"),
    "seat": ("seat", "player"), "step": ("step",), "reward": ("reward", "shaping"),
    "winner": ("winner",), "capped": ("capped", "truncated"), "outcomes": ("outcomes",),
    "opponent": ("opponent",), "n_seats": ("n_seats",),
}

# optional aux targets (int class ids, graphnet.vp_margin_class / turns_left_class / own_corner / own_edge)
AUX_KEYS = ("vp_margin", "turns_left", "own_corner", "own_edge")

RolloutSource = Callable[[str, list, int, int], dict]


def _get(raw: dict, name: str, required: bool = True):
    for alias in ALIASES[name]:
        if alias in raw:
            return raw[alias]
    if required:
        raise KeyError(f"rollout batch lacks '{name}' (accepted names: {ALIASES[name]})")
    return None


@dataclass
class Rollout:
    """The normalised batch (all numpy), N decisions, G games, S seats."""
    x: np.ndarray
    mask: np.ndarray
    phase: np.ndarray
    type: np.ndarray
    arg: np.ndarray
    logp: np.ndarray
    value: np.ndarray
    game: np.ndarray
    seat: np.ndarray
    step: np.ndarray
    reward: np.ndarray            # (N,) float32, zeros if the source gave none
    outcomes: np.ndarray          # (G, S) float32, NaN = seat not recorded
    opponent: np.ndarray          # (G,) int, -1 unknown
    has_reward: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.type)

    @property
    def n_games(self) -> int:
        return self.outcomes.shape[0]

    def terminal(self) -> np.ndarray:
        """(N,) the outcome of each decision's own seat."""
        return self.outcomes[self.game, self.seat]


def adapt(raw: dict, draw_value: float = 0.0) -> Rollout:
    """Raw source batch -> Rollout, validating shapes, ranges and that every decision's seat has
    an outcome."""
    x = np.asarray(_get(raw, "x"))
    n = len(x)
    ints = {k: np.asarray(_get(raw, k)).astype(np.int64) for k in ("phase", "type", "arg", "game", "step")}
    seat_raw = _get(raw, "seat", required=False)
    seat = np.zeros(n, np.int64) if seat_raw is None else np.asarray(seat_raw).astype(np.int64)
    logp = np.asarray(_get(raw, "logp"), np.float32)
    value = np.asarray(_get(raw, "value"), np.float32)
    mask = np.asarray(_get(raw, "mask"))
    for name, arr in [("mask", mask), ("logp", logp), ("value", value), ("seat", seat), *ints.items()]:
        if len(arr) != n:
            raise ValueError(f"'{name}' has {len(arr)} rows, x has {n}")
    if n and (value.min() < -1e-6 or value.max() > 1 + 1e-6):
        raise ValueError("value must be P(win) in [0, 1]")
    if n and (ints["game"].min() < 0):
        raise ValueError("game ids must be dense 0..G-1")
    reward_raw = _get(raw, "reward", required=False)
    reward = np.zeros(n, np.float32) if reward_raw is None else np.asarray(reward_raw, np.float32)

    outcomes_raw = _get(raw, "outcomes", required=False)
    if outcomes_raw is not None:
        outcomes = np.array(outcomes_raw, np.float32)
    else:
        winner = np.asarray(_get(raw, "winner")).astype(np.int64)
        s = int(_get(raw, "n_seats", required=False) or 2)
        seats = np.arange(s)[None]
        outcomes = np.where(winner[:, None] < 0, np.float32(draw_value),
                            (seats == winner[:, None]).astype(np.float32))
        seen = np.zeros(outcomes.shape, bool)  # only recorded seats keep an outcome
        seen[ints["game"], seat] = True
        outcomes = np.where(seen, outcomes, np.nan).astype(np.float32)
    capped = _get(raw, "capped", required=False)
    if capped is not None:
        outcomes = np.where(np.asarray(capped, bool)[:, None] & ~np.isnan(outcomes),
                            np.float32(draw_value), outcomes)
    if n and (ints["game"].max() >= len(outcomes) or seat.max() >= outcomes.shape[1]):
        raise ValueError("a decision's game / seat is outside the per-game outcome array")
    opp = _get(raw, "opponent", required=False)
    opponent = np.full(len(outcomes), -1, np.int64) if opp is None else np.asarray(opp).astype(np.int64)
    r = Rollout(x=x, mask=mask, logp=logp, value=value, seat=seat, reward=reward,
                outcomes=outcomes, opponent=opponent, has_reward=reward_raw is not None, **ints,
                extra={k: np.asarray(raw[k]) for k in AUX_KEYS if k in raw})
    if n and np.isnan(r.terminal()).any():
        raise ValueError("a recorded decision's seat has no outcome")
    return r


# ---- GAE -----------------------------------------------------------------------------------------

def sequence_ids(game: np.ndarray, seat: np.ndarray) -> tuple[np.ndarray, int]:
    """Dense id of each decision's (game, seat) sequence."""
    key = game * (int(seat.max()) + 1 if len(seat) else 1) + seat
    _, inv = np.unique(key, return_inverse=True)
    return inv.astype(np.int64), int(inv.max()) + 1 if len(inv) else 0


def gae(values: np.ndarray, rewards: np.ndarray, terminal: np.ndarray, seq: np.ndarray,
        step: np.ndarray, gamma: float = 1.0, lam: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """GAE over each sequence's own decisions. All (N,); seq is the sequence id (any ints) and
    step the order within it (the rows may come in any order). `values` is P(win) at each
    decision, `rewards` the shaping reward after it (zeros if none), `terminal` the sequence's
    final outcome (the same on all rows of a sequence; read at its last decision), in the same
    P(win) space. With V(s_after_last) = 0 and the outcome as the last reward:

        delta_t = r_t + gamma * V_{t+1} - V_t          (t not last)
        delta_T = r_T + outcome - V_T                  (last decision)
        A_t     = delta_t + gamma * lam * A_{t+1}

    Returns (advantages, returns = advantages + values), float32, in the rows' original order.
    lam = 1, gamma = 1, no shaping: return = outcome exactly."""
    n = len(values)
    if n == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    order = np.lexsort((step, seq))
    s = seq[order]
    v = values[order].astype(np.float64)
    r = rewards[order].astype(np.float64)
    out = terminal[order].astype(np.float64)
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    lengths = np.diff(np.r_[starts, n])
    count, lmax = len(starts), int(lengths.max())
    row = np.repeat(np.arange(count), lengths)
    pos = np.arange(n) - starts[row]
    V = np.zeros((count, lmax + 1))
    R = np.zeros((count, lmax))
    V[row, pos] = v
    R[row, pos] = r
    last = lengths - 1
    R[np.arange(count), last] += out[starts]            # the outcome is the last reward
    # V[:, t + 1] is the next decision's value, 0 past the last one (V is zero-padded)
    delta = R + gamma * V[:, 1:] - V[:, :-1]
    A = np.zeros((count, lmax + 1))
    gl = gamma * lam
    for t in range(lmax - 1, -1, -1):
        A[:, t] = delta[:, t] + gl * A[:, t + 1]
    adv = np.empty(n)
    adv[order] = A[row, pos]
    return adv.astype(np.float32), (adv + values).astype(np.float32)


def normalise(adv: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return ((adv - adv.mean()) / (adv.std() + eps)).astype(np.float32) if len(adv) else adv


# ---- sources -------------------------------------------------------------------------------------

class CppRolloutSource:
    """Stub for the real C++ self-play binding. `play` is the binding's function; give it
    play(weights_path, opponents, n_games, seed) -> raw dict (see the module docstring), or
    subclass and override __call__ to translate. Not wired yet: calling without `play` raises."""

    def __init__(self, play: Callable | None = None):
        self.play = play

    def __call__(self, weights_path: str, opponents: list, n_games: int, seed: int) -> dict:
        if self.play is None:
            raise NotImplementedError(
                "the C++ rollout binding is not wired: pass CppRolloutSource(play=...) with "
                "play(weights_path, opponents, n_games, seed) -> batch dict (see "
                "catan_rl.mlx_net.rollout)")
        return self.play(weights_path, opponents, n_games, seed)


class SyntheticSource:
    """An in-memory stand-in for the C++ self-play, for tests and benchmarks.

    Each game has `seats` learner seats of `steps` decisions each, on random flat inputs and
    random legal masks (types ROLL, BUILD_ROAD, BUILD_SETTLEMENT, BUY_DEV, END_TURN, each legal
    with prob. 0.7, at least one; random legal arguments). Moves are SAMPLED FROM THE LIVE NET
    (net_fn() -> mlx GraphNet), so behaviour logp / value are exactly the net's: ratio is 1 at
    the first epoch. outcome_fn(rollout_arrays: dict, n_games, seats) -> outcomes [G, S] decides
    who wins (default: coin flips). Deterministic in `seed`.

    fixed_x: all decisions use one input (a bandit / contextual toy)."""

    TYPES = (0, 1, 2, 4, 10)  # ROLL, BUILD_ROAD, BUILD_SETTLEMENT, BUY_DEV, END_TURN

    def __init__(self, net_fn, tables, steps: int = 4, seats: int = 2, outcome_fn=None,
                 fixed_x: bool = False, shaping_fn=None, chunk: int = 4096):
        self.net_fn, self.tables = net_fn, tables
        self.steps, self.seats, self.outcome_fn = steps, seats, outcome_fn
        self.fixed_x, self.shaping_fn, self.chunk = fixed_x, shaping_fn, chunk

    def __call__(self, weights_path, opponents, n_games, seed):
        import mlx.core as mx

        from catan_rl.mlx_net import policy as P

        net = self.net_fn()
        cfg = net.cfg
        rng = np.random.default_rng(seed)
        n = n_games * self.seats * self.steps
        game = np.repeat(np.arange(n_games), self.seats * self.steps)
        seat = np.tile(np.repeat(np.arange(self.seats), self.steps), n_games)
        step = np.tile(np.arange(self.steps), n_games * self.seats)
        if self.fixed_x:
            x = np.repeat(rng.random((1, cfg.flat_size), dtype=np.float32), n, 0)
        else:
            x = rng.random((n, cfg.flat_size), dtype=np.float32)
        mask = np.zeros((n, cfg.mask_size), np.uint8)
        legal = rng.random((n, len(self.TYPES))) < 0.7
        legal[np.arange(n), rng.integers(0, len(self.TYPES), n)] = True
        for j, t in enumerate(self.TYPES):
            mask[:, t] = legal[:, j]
        for t in (1, 2):  # types with an argument: random legal entries, at least one
            sec = int(self.tables.type_section[t])
            cols = self.tables.section_columns[sec]
            cols = cols[cols < cfg.mask_size]
            m = (rng.random((n, len(cols))) < 0.3)
            m[np.arange(n), rng.integers(0, len(cols), n)] = True
            mask[:, cols] = m * mask[:, [t]]
        phase = np.full(n, 5, np.int64)  # MAIN
        types = np.empty(n, np.int64)
        args = np.empty(n, np.int64)
        logp = np.empty(n, np.float32)
        value = np.empty(n, np.float32)
        key = mx.random.key(int(seed) % (2 ** 31))
        for i in range(0, n, self.chunk):
            sl = slice(i, i + self.chunk)
            out = net.outputs(mx.array(x[sl]), aux=False)
            key, sub = mx.random.split(key)
            t, a = P.sample(out["logits"], mx.array(mask[sl]), mx.array(phase[sl]), self.tables, sub)
            lp, _ = P.log_prob_entropy(out["logits"], mx.array(mask[sl]), mx.array(phase[sl]), t, a,
                                       self.tables)
            mx.eval(t, a, lp, out["value"])
            types[sl], args[sl] = np.array(t), np.array(a)
            logp[sl], value[sl] = np.array(lp), np.array(out["value"])
        arrays = dict(x=x, mask=mask, phase=phase, type=types, arg=args, logp=logp, value=value,
                      game=game, seat=seat, step=step)
        if self.outcome_fn is None:
            winner = rng.integers(0, self.seats, n_games)
            batch_out = dict(winner=winner, n_seats=self.seats)
        else:
            batch_out = dict(outcomes=np.asarray(self.outcome_fn(arrays, n_games, self.seats),
                                                 np.float32))
        raw = {**arrays, **batch_out, "opponent": np.full(n_games, -1)}
        if self.shaping_fn is not None:
            raw["reward"] = self.shaping_fn(arrays).astype(np.float32)
        return raw
