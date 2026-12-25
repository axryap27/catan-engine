#!/usr/bin/env python3
"""Head-to-head matches on the dcog1v1 rules: our players (GraphNet, raw or with search, and our
greedy) against the jvstokes/catan players (their raw net, their search, their full
opening/rollout player, their greedy), or any two of them.

Architecture. One process plays a game in two engines in lockstep, as tools/dcog_diff.py does
(tools/dcog_bridge.py: index maps, our multi-step moves <-> their single actions, our board
written into their state; dcog_diff checks 0 mismatches over 23k games). Our ce.Game
(auto_chance off) is the game of record; their E.Game (catan.engine, their engine/libcatan.so,
Config(auto_forced=0)) mirrors it. Their Python package is imported into our venv (it runs on
mlx 0.33 with outputs identical to their venv's mlx 0.32.4), so no subprocess server is needed.
- A seat played by one of ours chooses on our Game: GraphPlayer (bind/python/module.cpp: the
  network's top or sampled move, or SO-ISMCTS search with the net, search/search.h) or our
  greedy. Its steps (a bank trade's give then receive, Year of Plenty's picks, ...) are mapped
  to their one action (Ours.their_action) and applied to their game.
- A seat played by theirs chooses on a copy of their game with the opponent's hidden cards
  resampled (see Hidden information); its action is expanded into our steps
  (Ours.composites). Their discards are one card at a time in any order, ours in non-decreasing
  order: their seat's whole discard is played on their game, then on ours sorted.
- Chance (dice, dev draws, steals) is drawn once, from our engine's distribution, and forced in
  both (apply_chance / game_apply_outcome; the distributions agree exactly, dcog_diff). Draws
  come from a shared stream keyed by (board, kind, n): the n-th roll of a board uses the same
  random number in both games of its pair, and so do the n-th dev draw and the n-th steal.
  Under balanced dice the n-th roll is always turn n's and its distribution depends only on the
  roll history, so both games of a pair get the same dice, roll for roll; the dev deck comes out
  in the same order; steals share the random number but depend on the victim's hand.

Fairness. Every board is played twice with the seats swapped (side 0: player A in seat 0, who
moves first; side 1: A in seat 1). Seeds of every player's randomness depend on (board, side,
ply), so a match is reproducible game by game whatever the worker count.

Luck-adjusted score (their catan/luck.py estimator, per game). At every chance event with at
least two outcomes, a reference value net V (default: their released net; --luck) values every
outcome from player A's side: f(o) = V(state after o) for the seat that decides next, negated
if that is B; +1 / -1 if o ends the game. luck_A += f(drawn) - sum_o p(o) f(o). The adjusted
score is score_A - luck_A / 2 (V is in [-1, 1], the score in [0, 1]). Each term has mean zero
given the past (it is drawn from exactly p), so the adjustment is unbiased for any V; a better
V removes more of the variance the dice cause. pred_var (sum of the events' predicted
variances / 4) checks calibration: mean(luck^2/4) should be close to mean(pred_var).
"trace" lists these events as [turn, kind (0 roll, 1 dev draw, 2 steal), mean, f(drawn), variance]:
the players' decisions between two events changed V by the later mean minus the earlier f(drawn).
With the final +-1 these changes sum to 2 x adjusted score - 1: where in the game it was won.

Hidden information. In 1v1 every resource transfer is seen by both players (a steal's card by
thief and victim), so hands are public; hidden are the dev cards in a hand (their types; how
many old and new is public) and the deck order.
- Their players read whatever is in the E.Game they are handed: their raw net reads game.obs()
  (opponent: only the hidden-card count), their search determinizes from the observer
  (search_set_root; but dets=0 would search the true state), the full player's rollouts
  determinize via observers, their greedy reads only its own cards. Rather than trust each,
  the harness never hands them the true game: their_view() clones it and calls their
  game_determinize(seat, seed), which deals the opponent's hidden dev cards and the deck afresh
  from the cards the seat has not seen (the full deck minus its own and every played card), so
  what they get is a function of their own information and the seed only (test: a second game
  differing only in our hidden card gives a bit-identical view). The full player's VP-card
  belief (belief=1) gets the opponent's public buy / play / end-turn history, as their dcog
  client feeds it.
- Our players read our Game, which holds the truth, but read it only through encode_graph (no
  opponent dev cards or deck order: encode/graph_encode.h, its leak tests) and Search, which
  copies out the public state, its own cards and its own belief row (search.h "No cheating",
  test_search). Our greedy reads only its own hidden cards (eval/src/greedy.cpp). Test: two
  games differing only in the opponent's dev card give our players identical moves.

Usage:
  .venv/bin/python tools/h2h.py run A B --boards N [--first-board S] [--workers W] [--out F]
  .venv/bin/python tools/h2h.py summary F [F ...]
Player specs:
  ours:greedy                      our greedy baseline
  ours:<file.bin>[?k=v&...]         a GraphNet export (CATANGRF); 'latest' = newest
                                   runs/1v1/ppo1/export/ckpt_*.bin. Keys: sims=N (search; 0
                                   or 1: raw net), sample=1 (raw net samples its move), dets=8,
                                   c=0.05, temp=0, opp=network|policy|greedy, leaf=value|...,
                                   values=auto|zerosum|perseat (leaf=zerosum|perseat is
                                   short for leaf=value&values=...), chance=auto|exact|sampled
                                   (auto: zerosum and exact in 1v1), backend=portable|blas,
                                   root=puct|gumbel (gumbel: m=16 moves considered, gscale=0
                                   Gumbel noise, cvisit=50, cscale=0.1).
                                   Adaptive budgets (puct, temp=0; search.h): stop=1 ends a
                                   search the runner-up can no longer win, cap=N extends close
                                   ones to at most N simulations, close=0.3 the runner-up's
                                   share of the most visits that counts as close.
                                   setup=N: N simulations for each setup placement (cap
                                   does not apply to them; default: sims).
                                   plan=1: the opening planner (opening.h) reviews setup
                                   placements: pk=6 candidates, pn=32 screening and pc=128
                                   confirming playouts, pt=8 turns played after the setup,
                                   gate pz=2 standard errors and pmin=0.01 P(win).
                                   check=1: the move check (selfplay/move_check.h) reviews
                                   the moves after the setup by playouts; evals and ms per
                                   decision then include them. Their positions go to the
                                   evaluation server when the match runs one, but for a
                                   fixed share (CHECK_LOCAL) that stays on the CPU.
                                   threads=N: CPU threads for its playouts (one game at a
                                   time: tools/ladder.py).
                                   A net of graph feature version 1 is given version 1
                                   features, so old and new nets can meet
  theirs:<load_player spec>        e.g. theirs:greedy, theirs:checkpoint:weights/catan.safetensors,
                                   theirs:search:weights/catan.safetensors?sims=64
  theirs:full                      their strongest player (weights/policy.txt)
Results: one JSON line per game (resumable: games already in --out for this match are
skipped). summary prints raw and luck-adjusted scores with Wilson and paired-bootstrap CIs.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcog_bridge import (  # noqa: E402
    A_BUYDEV, A_DISCARD, A_END, A_KNIGHT, A_ROADB, A_ROLL, A_YOP, P_DISCARD, P_OVER, Ours,
    Reference)

THEIRS_ROOT = Path(os.environ.get("CATAN_THEIRS", "/Users/aarya/Downloads/projects/jvstokes-catan"))
PPO_EXPORT = REPO / "runs" / "1v1" / "ppo1" / "export"
LUCK_DEFAULT = "theirs:weights/catan.safetensors"
STREAM_CHANCE = 40      # + kind (0 roll, 1 dev draw, 2 steal): the shared chance stream
STREAM_PLAYER = 50      # + side: our players' rng
STREAM_THEIRS = 60      # + side: their views' determinization / rng
CHECK_LOCAL = 8         # of 16 of a move check's playouts, those run on the CPU beside the server


# ---- the two engines --------------------------------------------------------------------------

def import_ce():
    """catan_engine with GraphPlayer: the first PYTHONPATH entry that holds one (so workers use
    the caller's build), else build/h2h-python if built there, else build/python."""
    env = [Path(x) for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x]
    for d in (*env, REPO / "build" / "h2h-python" / "bind", REPO / "build" / "python" / "bind"):
        d = d if d.is_absolute() else Path.cwd() / d
        if (d / "catan_engine.pyi").exists():
            while str(d) in sys.path:
                sys.path.remove(str(d))
            sys.path.insert(0, str(d))
            break
    import catan_engine as ce
    return ce


def import_theirs(root: Path = THEIRS_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from catan import engine as E
    return E


def latest_checkpoint(export_dir: Path = PPO_EXPORT) -> str:
    found = sorted(glob.glob(str(export_dir / "ckpt_*.bin")))
    if not found:
        raise FileNotFoundError(f"no ckpt_*.bin in {export_dir}")
    return found[-1]


def resolve_spec(spec: str) -> str:
    """Pins 'latest' and 'theirs:full' to what they mean now, so the results file records it."""
    if spec.startswith("ours:latest"):
        spec = "ours:" + latest_checkpoint() + spec[len("ours:latest"):]
    if spec == "theirs:full":
        spec = "theirs:" + (THEIRS_ROOT / "weights" / "policy.txt").read_text().strip()
    return spec


def mix(*xs: int) -> int:
    """A 62-bit seed from integers (splitmix64 steps)."""
    h = 0x9E3779B97F4A7C15
    for x in xs:
        h = (h ^ (int(x) & 0xFFFFFFFFFFFFFFFF)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
        h ^= h >> 31
    return h >> 2


# ---- players ----------------------------------------------------------------------------------

class OurGraph:
    side = "ours"
    # Spec keys. Any other is an error: a match must not run without an option its label names.
    KEYS = frozenset("""sims sample dets c temp opp leaf values chance backend root m gscale cvisit
        cscale stop cap close setup plan pk pn pc pt pz pmin check threads""".split())

    def __init__(self, ce, spec: str, forward=None):
        """forward(net): the move check's check_forward, where there is no evaluation server."""
        path, _, query = spec.partition("?")
        kv = dict(x.split("=", 1) for x in query.split("&") if x)
        if unknown := sorted(set(kv) - self.KEYS):
            raise ValueError(f"player spec {spec!r}: unknown options {', '.join(unknown)}")
        p = Path(path)
        if not p.is_absolute() and not p.exists():
            p = REPO / p
        net = ce.GraphNet(p.read_bytes())
        if "backend" in kv:
            net.set_backend(kv["backend"])
        self.sims = int(kv.get("sims", 0))
        # leaf=zerosum / leaf=perseat: value leaves backed up that way (the `values` option).
        leaf, values = kv.get("leaf", "value"), "auto"
        if leaf in ("zerosum", "perseat"):
            leaf, values = "value", leaf
        # A net of version 1 graph features plays on through the encoder's version 1 projection.
        old = {"legacy_features": True} if net.feature_version == 1 < ce.GRAPH_FEATURE_VERSION else {}
        self.setup_phase = ce.Phase.SETUP
        opts = dict(
            sample=kv.get("sample", "0") == "1",
            determinizations=int(kv.get("dets", 8)), c_puct=float(kv.get("c", 0.05)),
            temperature=float(kv.get("temp", 0)), opponents=kv.get("opp", "network"),
            leaf=leaf, values=kv.get("values", values), chance=kv.get("chance", "auto"),
            root=kv.get("root", "puct"), gumbel_m=int(kv.get("m", 16)),
            gumbel_scale=float(kv.get("gscale", 0)), c_visit=float(kv.get("cvisit", 50)),
            c_scale=float(kv.get("cscale", 0.1)),
            early_stop=kv.get("stop", "0") == "1", max_simulations=int(kv.get("cap", 0)),
            extend_ratio=float(kv.get("close", 0.3)), plan=kv.get("plan", "0") == "1",
            plan_candidates=int(kv.get("pk", 6)), plan_screen=int(kv.get("pn", 32)),
            plan_confirm=int(kv.get("pc", 128)), plan_turns=int(kv.get("pt", 8)),
            plan_z=float(kv.get("pz", 2)), plan_min_gain=float(kv.get("pmin", 0.01)), **old)
        if kv.get("check", "0") == "1":
            opts["check"] = True
            opts["check_threads"] = int(kv.get("threads", 1))
            if _SERVER:
                from eval_server import RemoteEvaluator
                ev = RemoteEvaluator(_SERVER, str(p.resolve()), ce.GRAPH_INPUT_SIZE, net.mask_size)
                opts["check_forward"] = lambda x: ev(x, None, len(x))
                opts["check_local"] = CHECK_LOCAL
            elif forward:
                opts["check_forward"] = forward(net)
        self.player = ce.GraphPlayer(net, simulations=self.sims, **opts)
        setup = int(kv.get("setup", 0))
        opts["max_simulations"] = 0
        self.setup = ce.GraphPlayer(net, simulations=setup, **opts) if setup else self.player

    def reset(self, seat: int, seed: int):
        pass

    def choose(self, g, rng: int) -> tuple[int, int]:
        return (self.setup if g.phase == self.setup_phase else self.player).choose(g, rng)


class OurGreedy:
    side = "ours"

    def reset(self, seat: int, seed: int):
        pass

    def choose(self, g, rng: int) -> tuple[int, int]:
        return g.greedy_action()


class Theirs:
    """A catan.players.load_player player, reseeded per game so results do not depend on which
    games a worker played before."""
    side = "theirs"

    def __init__(self, spec: str):
        from catan.players import load_player
        self.p = load_player(spec)
        self.belief = "belief=1" in spec

    def reset(self, seat: int, seed: int):
        self.p.reset(seat, seed)
        for holder in (self.p, getattr(self.p, "main", None)):
            sp = getattr(holder, "searcher", None)
            if sp is not None:  # SearchPlayer: a fresh single-search pool seeded by the game
                sp.config = replace(sp.config, seed=seed & 0x7FFFFFFF)
                sp._single = None

    def act(self, view) -> int:
        a, _ = self.p.act(view)
        return int(a)


def make_player(spec: str, ce):
    kind, _, rest = spec.partition(":")
    if kind == "ours":
        return OurGreedy() if rest == "greedy" else OurGraph(ce, rest)
    if kind == "theirs":
        return Theirs(rest)
    raise ValueError(f"player spec {spec!r}: expected ours:... or theirs:...")


# ---- luck reference ---------------------------------------------------------------------------

class TheirValue:
    """Their net's value (tanh, [-1, 1]) of a list of their games, each from its decider."""

    def __init__(self, ckpt: str):
        from catan import search as S
        p = Path(ckpt)
        if not p.is_absolute() and not p.exists():
            p = THEIRS_ROOT / p
        self.ev = S.load_evaluator(str(p), min_batch=16)
        self.dim = self.ev.obs_dim

    def __call__(self, games) -> np.ndarray:
        obs = np.zeros((16 if len(games) <= 16 else len(games), self.dim), np.float32)
        for i, c in enumerate(games):
            obs[i] = c.obs()
        _, v = self.ev(obs, None, len(games))
        return np.asarray(v, np.float64)


# ---- one game ---------------------------------------------------------------------------------

class Context:
    """Per process: the engines, the index maps, both players and the luck reference."""

    def __init__(self, spec_a: str, spec_b: str, luck: str | None):
        self.ce = ce = import_ce()
        self.E = E = import_theirs()
        if not hasattr(ce, "GraphPlayer"):
            raise RuntimeError("this catan_engine has no GraphPlayer: build build/h2h-python")
        self.ref = Reference(os.path.abspath(E._LIB_PATH))  # same library image as E.lib
        self.ours = Ours(ce, self.ref)
        from catan import search as S
        from catan import vp_belief as B
        self.S, self.B = S, B
        self.players = {"A": make_player(spec_a, ce), "B": make_player(spec_b, ce)}
        self.luck = TheirValue(luck.split(":", 1)[1]) if luck else None
        self.config = E.Config(auto_forced=0)


def ref_state(ctx: Context, tg) -> dict:
    """Their full state as arrays by field (dcog_diff's Reference.state on an E.Game)."""
    ctx.ref.g = tg._h
    try:
        return ctx.ref.state()
    finally:
        ctx.ref.g = None


def their_view(ctx: Context, tg, seat: int, seed: int, opp_events: list | None):
    """What their player at `seat` is handed: a copy of their game with the opponent's hidden
    dev cards and the deck dealt afresh from the cards `seat` has not seen."""
    view = tg.clone()
    view.determinize(seat, seed)
    view.seed(mix(seed, 1))
    view.vp_belief = None
    if opp_events is not None:
        try:
            ages = ctx.B.card_ages(opp_events)
            p = ctx.B.game_belief(view, seat, ages)
            view.vp_belief = None if p is None else [float(x) for x in p]
        except Exception:
            view.vp_belief = None
    return view



def play_game(ctx: Context, board: int, side: int, check: bool = False) -> dict:
    """Board `board`, player A in seat `side`. Returns the game's record."""
    ce, E, ours, S = ctx.ce, ctx.E, ctx.ours, ctx.S
    P = ce.Phase
    sub = (P.YOP_PICK, P.MONOPOLY_PICK, P.EXCHANGE_RECV)
    g = ce.Game(board, variant="dcog1v1", auto_chance=False)
    tg = E.Game(seed=board, config=ctx.config)
    st = tg.state()
    st.update({k: (v[0] if k == "robber" else v) for k, v in ours.board_fields(g).items()})
    tg.set_state(st)
    seat_of = {"A": side, "B": 1 - side}
    by_seat = {seat_of[k]: ctx.players[k] for k in "AB"}
    for k in "AB":
        ctx.players[k].reset(seat_of[k], mix(board, side, seat_of[k]))
    a_seat = side
    draws = [0, 0, 0]
    rolls = []
    luck = pred_var = 0.0
    trace = []
    think = [0.0, 0.0]
    decisions = [0, 0]
    events: dict[int, list] = {0: [], 1: []}   # public dev history per seat (their VP belief)
    ends = 0
    t_game = time.perf_counter()
    stats0 = {seat: _search_stats(pl) for seat, pl in by_seat.items()}

    def chance_kind(a: int) -> int:
        return 0 if a == A_ROLL else 1 if a == A_BUYDEV else 2

    while not g.done:
        if g.kind != ce.DecisionKind.PLAYER:
            raise RuntimeError(f"board {board}: expected a player decision")
        seat = g.decider
        p = by_seat[seat]
        if p.side == "theirs" and g.phase == P.DISCARD:
            picks = []
            while tg.phase == P_DISCARD and tg.decision == seat:
                legal = tg.legal_actions()
                if len(legal) == 1:
                    a = int(legal[0])
                else:
                    t0 = time.perf_counter()
                    a = p.act(their_view(ctx, tg, seat, mix(board, STREAM_THEIRS + side, g.ply,
                                                            len(picks)), None))
                    think[seat] += time.perf_counter() - t0
                    decisions[seat] += 1
                if a not in legal or not A_DISCARD <= a < A_DISCARD + 5:
                    raise RuntimeError(f"their player chose {a}, not a legal discard")
                tg.apply(a)
                picks.append(a - A_DISCARD)
            for r in sorted(picks):
                g.step(int(ce.ActionType.DISCARD), r)
            continue

        if p.side == "ours":
            stepped = []
            t0 = time.perf_counter()
            rng = mix(board, STREAM_PLAYER + side, g.ply)
            forced = len(g.legal_actions()) == 1
            while True:
                t, arg = p.choose(g, mix(rng, len(stepped)))
                stepped.append((t, arg))
                g.step(t, arg)
                if not (g.kind == ce.DecisionKind.PLAYER and g.phase in sub):
                    break
            think[seat] += time.perf_counter() - t0
            decisions[seat] += not forced
            a = ours.their_action(stepped)
            if not tg.legal()[a]:
                raise RuntimeError(f"board {board}: our move {stepped} -> {a}, illegal in theirs")
            steps = []
        else:
            legal = tg.legal_actions()
            if len(legal) == 1:
                a = int(legal[0])
            else:
                opp = 1 - seat
                t0 = time.perf_counter()
                view = their_view(ctx, tg, seat, mix(board, STREAM_THEIRS + side, g.ply),
                                  events[opp] if p.belief else None)
                a = p.act(view)
                think[seat] += time.perf_counter() - t0
                decisions[seat] += 1
            comp = ours.composites(g)
            if a not in comp:
                raise RuntimeError(f"board {board}: their action {E.action_name(a)} has no move "
                                   f"of ours (theirs legal: {a in set(legal)})")
            steps = comp[a]

        # Public dev history (for their VP-card belief): buys, plays and turn ends per seat.
        if a == A_BUYDEV:
            events[seat].append(("buy", ends))
        elif a == A_KNIGHT or a == A_ROADB or A_YOP <= a < A_ROLL:
            events[seat].append(("play", ends))
        elif a == A_END:
            events[seat].append(("end", ends))
            ends += 1

        codes, probs = S.chance_outcomes(tg, a)
        for t, arg in steps:
            g.step(t, arg)
        while g.kind == ce.DecisionKind.PLAYER and g.phase == P.STEAL:
            (t, arg), = g.legal_actions()
            g.step(t, arg)
        outcome = None
        if g.kind == ce.DecisionKind.CHANCE:
            w = g.chance_weights()
            k = chance_kind(a)
            r = ce.random_below(board, STREAM_CHANCE + k, draws[k], sum(w))
            draws[k] += 1
            pick = 0
            while r >= w[pick]:
                r -= w[pick]
                pick += 1
            g.apply_chance(pick)
            outcome = pick + 2 if a == A_ROLL else pick
            if a == A_ROLL:
                rolls.append(outcome)
            if ctx.luck is not None and len(codes) >= 2:
                f, live, games = np.zeros(len(codes)), [], []
                for i, code in enumerate(codes):
                    c = tg.clone()
                    if not S.apply_outcome(c, a, int(code)):
                        raise RuntimeError("their engine refused a chance outcome")
                    if c.over:
                        f[i] = 1.0 if c.winner == a_seat else -1.0 if c.winner >= 0 else 0.0
                    else:
                        live.append(i)
                        games.append(c)
                if games:
                    v = ctx.luck(games)
                    for j, i in enumerate(live):
                        f[i] = v[j] if games[j].decision == a_seat else -v[j]
                mean = float(probs @ f)
                hit = int(np.flatnonzero(codes == outcome)[0])
                luck += float(f[hit] - mean)
                var = float(probs @ (f - mean) ** 2)
                pred_var += var / 4
                trace.append([g.turn, chance_kind(a), round(mean, 4), round(float(f[hit]), 4),
                              round(var, 6)])
        elif len(codes):
            raise RuntimeError(f"board {board}: their action {a} has chance, ours none")
        if outcome is None:
            tg.apply(a)
        elif not S.apply_outcome(tg, a, outcome):
            raise RuntimeError(f"board {board}: their engine refused outcome {outcome}")

        # Cheap lockstep check every move; the full state comparison with check.
        if (tg.phase == P_OVER) != g.done or (not g.done and tg.decision != g.decider):
            raise RuntimeError(f"board {board} ply {g.ply}: the engines diverged")
        if check:
            import dcog_diff as D
            tv = D.their_view(_RefShim(ctx, tg), ref_state(ctx, tg), ours)
            ov = D.our_view(g, ours)
            diff = D.compare_views(ov, tv)
            if diff:
                raise RuntimeError(f"board {board} ply {g.ply}: state differs in {diff}")

    w = g.winner
    vp = g.vp[:2]
    if w is None:
        score = 0.5
    else:
        score = 1.0 if w == a_seat else 0.0
    if (tg.winner if tg.winner >= 0 else None) != w:
        raise RuntimeError(f"board {board}: winners differ")
    return {"board": board, "side": side, "a_seat": a_seat, "winner_seat": w,
            "capped": bool(g.capped), "score_a": score, "vp_a": vp[a_seat], "vp_b": vp[1 - a_seat],
            "turns": g.turn, "actions": g.actions, "luck_a": luck, "pred_var": pred_var,
            "trace": trace,
            "think_a": think[a_seat], "think_b": think[1 - a_seat],
            "decisions_a": decisions[a_seat], "decisions_b": decisions[1 - a_seat],
            "seconds": time.perf_counter() - t_game, "draws": draws, "rolls": rolls,
            **_search_deltas(by_seat, stats0, a_seat)}


def _search_stats(player) -> dict | None:
    """Our GraphPlayers' cumulative counters (searched decisions, forward passes), else None."""
    gp = getattr(player, "player", None)
    if gp is None or not hasattr(gp, "stats"):
        return None
    out = dict(gp.stats())
    if getattr(player, "setup", gp) is not gp:
        out = {k: v + player.setup.stats()[k] for k, v in out.items()}
    return out


def _search_deltas(by_seat: dict, stats0: dict, a_seat: int) -> dict:
    """This game's searched decisions and forward passes per side ("searched_a", "evals_a"...)."""
    out = {}
    for seat, k in ((a_seat, "a"), (1 - a_seat, "b")):
        now, before = _search_stats(by_seat[seat]), stats0[seat]
        if now is not None and before is not None:
            out[f"searched_{k}"] = int(now["searched"] - before["searched"])
            out[f"evals_{k}"] = int(now["evaluations"] - before["evaluations"])
            if now.get("reviewed", 0) > before.get("reviewed", 0):     # the move check
                out[f"reviewed_{k}"] = int(now["reviewed"] - before["reviewed"])
                out[f"replaced_{k}"] = int(now["replaced"] - before["replaced"])
                out[f"review_rows_{k}"] = int(now["review_rows"] - before["review_rows"])
    return out


class _RefShim:
    """dcog_diff.their_view reads ref.L.game_public_vp(ref.g, p); point it at an E.Game."""

    def __init__(self, ctx: Context, tg):
        self.L, self.g = ctx.ref.L, tg._h


# ---- running a match --------------------------------------------------------------------------

_CTX: Context | None = None
_SERVER: str | None = None      # the evaluation server's address, in a worker of a match with one
_INIT_ERROR: str | None = None


def servable(*specs: str | None) -> bool:
    """Whether a match gains from the shared evaluation server: some search or luck net of theirs
    asks for small batches, and no opening player, whose rollouts already fill large ones; or a
    player of ours runs the move check."""
    if any(s.startswith("ours:") and "check=1" in s.partition("?")[2].split("&") for s in specs if s):
        return True
    theirs = [s for s in specs if s and s.startswith("theirs:")]
    return any("search:" in s or s is specs[-1] for s in theirs) and not any(
        s.startswith(("theirs:opening", "theirs:full")) for s in theirs)


def _use_server(address: str):
    """Their nets, wherever their code loads one from now on, evaluate on the server; so do our
    move checks."""
    global _SERVER
    _SERVER = address
    from catan import engine as E
    from catan import search as S

    from eval_server import RemoteEvaluator
    local = S.load_evaluator

    def load(path, min_batch=64, dtype=None):
        if dtype is not None:
            return local(path, min_batch=min_batch, dtype=dtype)
        return RemoteEvaluator(address, str(path), E.OBS_DIMS[2].obs_dim, E.NUM_ACTIONS)
    S.load_evaluator = load


def _init(spec_a: str, spec_b: str, luck: str | None, device: str, server: str | None = None):
    global _CTX, _INIT_ERROR
    try:  # an initializer that raises makes Pool respawn workers forever: report it per job
        if device == "cpu":
            import mlx.core as mx
            mx.set_default_device(mx.cpu)
        if server:
            import_theirs()
            _use_server(server)
        _CTX = Context(spec_a, spec_b, luck)
    except Exception as e:
        _INIT_ERROR = f"worker setup failed: {type(e).__name__}: {e}"


def _job(job):
    board, side, check = job
    if _INIT_ERROR is not None:
        return {"board": board, "side": side, "error": _INIT_ERROR}
    try:
        return play_game(_CTX, board, side, check)
    except Exception as e:  # report it, keep the match going
        return {"board": board, "side": side, "error": f"{type(e).__name__}: {e}"}


def match_key(spec_a: str, spec_b: str, luck: str | None) -> str:
    return f"{spec_a} | {spec_b} | luck={luck}"


def load_results(paths) -> list[dict]:
    rows = []
    for path in paths:
        if Path(path).exists():
            with open(path) as f:
                rows += [json.loads(line) for line in f if line.strip()]
    return rows


def run_match(spec_a: str, spec_b: str, boards: list[int], out: str, workers: int = 1,
              luck: str | None = LUCK_DEFAULT, device: str = "gpu", check: bool = False,
              log=print, server: bool | None = None) -> list[dict]:
    """`server`: evaluate their nets in one process that batches every worker's positions
    (eval_server.py; the same games, several times faster with ~3 workers a core). Default:
    whenever the match gains from it."""
    spec_a, spec_b = resolve_spec(spec_a), resolve_spec(spec_b)
    key = match_key(spec_a, spec_b, luck)
    done = {(r["board"], r["side"]) for r in load_results([out])
            if r.get("match") == key and "error" not in r}
    jobs = [(b, s, check) for b in boards for s in (0, 1) if (b, s) not in done]
    log(f"{key}: {len(jobs)} games to play ({len(done)} already in {out}), {workers} workers")
    rows = []
    if not jobs:
        return rows
    if server is None:
        server = workers > 1 and device == "gpu" and servable(spec_a, spec_b, luck)
    t0 = time.time()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    from eval_server import EvalServer
    with open(out, "a") as f, (EvalServer(THEIRS_ROOT) if server else nullcontext()) as srv:
        if workers <= 1 and not server:
            _init(spec_a, spec_b, luck, device)
            results = map(_job, jobs)
            pool = None
        else:
            pool = mp.get_context("spawn").Pool(workers, initializer=_init,
                                                initargs=(spec_a, spec_b, luck, device,
                                                          srv.address if srv else None))
            results = pool.imap_unordered(_job, jobs)
        for i, r in enumerate(results, 1):
            r = {"match": key, "a": spec_a, "b": spec_b, **r}
            f.write(json.dumps(r) + "\n")
            f.flush()
            rows.append(r)
            if "error" in r:
                log(f"  board {r['board']} side {r['side']}: ERROR {r['error']}")
            if i % max(1, len(jobs) // 20) == 0 or i == len(jobs):
                ok = [x for x in rows if "error" not in x]
                s = np.mean([x["score_a"] for x in ok]) if ok else float("nan")
                log(f"  {i}/{len(jobs)} games, A {100 * s:.1f}%, {time.time() - t0:.0f}s")
        if pool is not None:
            pool.close()
            pool.join()
        if srv is not None:
            log("  " + srv.summary())
    return rows


# ---- statistics -------------------------------------------------------------------------------

def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def paired_bootstrap(rows: list[dict], value, reps: int = 4000, seed: int = 0):
    """Mean of value(row) and a 95% percentile CI, resampling boards (both games of a pair
    together)."""
    by_board = defaultdict(list)
    for r in rows:
        by_board[r["board"]].append(value(r))
    sums = np.array([sum(v) for v in by_board.values()])
    cnts = np.array([len(v) for v in by_board.values()])
    mean = sums.sum() / cnts.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), (reps, len(sums)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(mean), float(lo), float(hi)


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    errors = len(rows) - len(ok)
    decisive = [r for r in ok if not r["capped"]]
    capped = [r for r in ok if r["capped"]]
    wins = sum(r["score_a"] == 1.0 for r in decisive)
    n = len(ok)
    pairs = defaultdict(int)
    for r in ok:
        pairs[r["board"]] += 1
    out = {"games": n, "errors": errors, "pairs": sum(c == 2 for c in pairs.values()),
           "wins_a": wins, "wins_b": len(decisive) - wins, "capped": len(capped)}
    if not n:
        return out
    out["win_rate_decisive"] = wins / len(decisive) if decisive else float("nan")
    out["wilson_decisive"] = wilson(wins, len(decisive))
    out["score"] = paired_bootstrap(ok, lambda r: r["score_a"])
    out["adjusted"] = paired_bootstrap(ok, lambda r: r["score_a"] - r["luck_a"] / 2)
    sc = np.array([r["score_a"] for r in ok])
    lk = np.array([r["luck_a"] / 2 for r in ok])
    adj = sc - lk
    out["sd_raw"], out["sd_adjusted"] = float(sc.std()), float(adj.std())
    # Regression coefficient on the luck (their LuckMatch.fitted_coef): less variance when the
    # score saturates (lopsided matches), at the price of a small bias.
    c = float(np.cov(sc, lk)[0, 1] / lk.var()) if n > 2 and lk.var() > 0 else 1.0
    out["fitted_coef"] = c
    out["fitted"] = paired_bootstrap(ok, lambda r: r["score_a"] - c * r["luck_a"] / 2)
    out["luck_calibration"] = (float(np.mean([r["luck_a"] ** 2 / 4 for r in ok])),
                               float(np.mean([r["pred_var"] for r in ok])))
    for s in (0, 1):
        sub = [r for r in ok if r["a_seat"] == s]
        if sub:
            out[f"score_a_seat{s}"] = float(np.mean([r["score_a"] for r in sub]))
    out["mean_turns"] = float(np.mean([r["turns"] for r in ok]))
    out["sec_per_game"] = float(np.mean([r["seconds"] for r in ok]))
    for k in "ab":
        d = sum(r[f"decisions_{k}"] for r in ok)
        out[f"ms_per_decision_{k}"] = 1000 * sum(r[f"think_{k}"] for r in ok) / max(1, d)
        if all(f"evals_{k}" in r for r in ok):
            out[f"evals_per_decision_{k}"] = (sum(r[f"evals_{k}"] for r in ok)
                                              / max(1, sum(r[f"searched_{k}"] for r in ok)))
    return out


def format_summary(key: str, s: dict) -> str:
    lines = [key]
    if not s["games"]:
        return key + "\n  no games"
    lines.append(f"  games {s['games']} ({s['pairs']} complete pairs), A wins {s['wins_a']}, "
                 f"B wins {s['wins_b']}, action-capped {s['capped']}, errors {s['errors']}")
    lo, hi = s["wilson_decisive"]
    lines.append(f"  A win rate (decisive games) {100 * s['win_rate_decisive']:.1f}%  "
                 f"Wilson 95% [{100 * lo:.1f}, {100 * hi:.1f}]")
    m, lo, hi = s["score"]
    lines.append(f"  A score (capped = 1/2)      {100 * m:.1f}%  paired bootstrap 95% "
                 f"[{100 * lo:.1f}, {100 * hi:.1f}]")
    m, lo, hi = s["adjusted"]
    lines.append(f"  A luck-adjusted score       {100 * m:.1f}%  paired bootstrap 95% "
                 f"[{100 * lo:.1f}, {100 * hi:.1f}]  (sd per game {s['sd_adjusted']:.3f} vs "
                 f"raw {s['sd_raw']:.3f})")
    m, lo, hi = s["fitted"]
    lines.append(f"  A score - {s['fitted_coef']:.2f} x luck/2   {100 * m:.1f}%  paired bootstrap 95% "
                 f"[{100 * lo:.1f}, {100 * hi:.1f}]  (fitted coefficient)")
    c, pv = s["luck_calibration"]
    lines.append(f"  luck calibration: mean (luck/2)^2 {c:.4f} vs predicted {pv:.4f}")
    lines.append(f"  A score as seat 0 {100 * s.get('score_a_seat0', float('nan')):.1f}%, as seat 1 "
                 f"{100 * s.get('score_a_seat1', float('nan')):.1f}%; mean turns "
                 f"{s['mean_turns']:.1f}; {s['sec_per_game']:.2f} s/game; ms/decision A "
                 f"{s['ms_per_decision_a']:.2f}, B {s['ms_per_decision_b']:.2f}")
    ev = [f"{k.upper()} {s[f'evals_per_decision_{k}']:.1f}" for k in "ab"
          if f"evals_per_decision_{k}" in s]
    if ev:
        lines.append("  forward passes per decision with a choice: " + ", ".join(ev))
    return "\n".join(lines)


def summary_main(paths, only: str | None = None) -> None:
    groups = defaultdict(list)
    for r in load_results(paths):
        if only is None or r["match"] == only:
            groups[r["match"]].append(r)
    for key, rows in groups.items():
        print(format_summary(key, summarize(rows)))
        print()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="play a match (paired boards, seats swapped)")
    r.add_argument("a")
    r.add_argument("b")
    r.add_argument("--boards", type=int, default=100, help="boards (2 games each)")
    r.add_argument("--first-board", type=int, default=1_000_001)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--out", default=str(REPO / "runs" / "h2h" / "results.jsonl"))
    r.add_argument("--luck", default=LUCK_DEFAULT,
                   help="theirs:<ckpt> value net for the luck adjustment, or 'none'")
    r.add_argument("--device", choices=["gpu", "cpu"], default="gpu",
                   help="MLX device for their nets")
    r.add_argument("--check", action="store_true",
                   help="compare the two engines' full states after every move (slow)")
    r.add_argument("--server", action=argparse.BooleanOptionalAction, default=None,
                   help="one GPU process batches every worker's evaluations of their nets "
                        "(default: when it helps; use ~3 workers a core)")
    s = sub.add_parser("summary", help="summarize results files")
    s.add_argument("paths", nargs="+")
    args = ap.parse_args()
    if args.cmd == "summary":
        summary_main(args.paths)
        return 0
    luck = None if args.luck == "none" else args.luck
    boards = list(range(args.first_board, args.first_board + args.boards))
    run_match(args.a, args.b, boards, args.out, args.workers, luck, args.device, args.check,
              server=args.server)
    print()
    summary_main([args.out], match_key(resolve_spec(args.a), resolve_spec(args.b), luck))
    return 0


if __name__ == "__main__":
    sys.exit(main())
