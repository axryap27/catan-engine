#!/usr/bin/env python3
"""Feature-by-feature lockstep diff: our graph encoder (encode/graph_encode.cpp, exposed as
Game.graph_observation) against the jvstokes/catan observation (engine/catan.cpp write_obs,
FEATURE_LAYOUT; docs/model.md), on the same positions.

Both engines play the same game in lockstep (tools/dcog_bridge.py: our board written into their
state, our moves mapped to their actions, chance drawn once from our distribution and forced in
both, as tools/dcog_diff.py). At sampled top-level decisions (our sub-decisions: steal, Year of
Plenty / Monopoly picks, the receive half of a bank trade, have no counterpart in theirs and
are skipped), each position is encoded by both from the decider's view, their node / edge
indexing is mapped onto our vertices / edges (tiles share indices), their columns are mapped
onto ours by name (CORNER_MAP, EDGE_MAP, TILE_MAP, GLOBAL_MAP below), and every mapped feature
is compared in OUR normalisation: where the two scale a count differently (e.g. turn /200 vs
/100) their value is rescaled first and the difference of constants is reported, not hidden.
Features that exist in one encoder only are listed separately with how often they are nonzero.

Games: a mix of greedy play with random moves mixed in (eps per game) and dcog_diff's
build-biased random play, so positions cover setup, early / mid / late game, discards, robber
moves, road building and dev-card states, both seats deciding.

Usage:
  PYTHONPATH=build/sf-python/bind .venv/bin/python tools/feature_diff.py \\
      [--positions 2000] [--first-seed 1] [--json out.json] [--examples 3]
The reference library: --lib, CATAN_DCOG_LIB, or <CATAN_THEIRS>/engine/libcatan.so.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dcog_bridge import A_ROLL, Ours, Reference  # noqa: E402

THEIRS_ROOT = Path(os.environ.get("CATAN_THEIRS", "/Users/aarya/Downloads/projects/jvstokes-catan"))
TOL = 1e-5

# Their phase index (P_SETUP_SETTLE .. P_FREE_ROAD) -> our Phase name.
THEIR_PHASE_TO_OURS = ["SETUP", "SETUP", "ROLL", "MAIN", "DISCARD", "MOVE_ROBBER", "ROAD_BUILDING"]


# ---- their encoder ----------------------------------------------------------------------------

class TheirObs:
    def __init__(self, ref: Reference):
        L = ref.L
        L.game_obs.restype = None
        L.game_obs.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
        L.catan_feature_layout.restype = ctypes.c_char_p
        L.catan_feature_dims.argtypes = [ctypes.POINTER(ctypes.c_int32)]
        L.catan_obs_dim.restype = ctypes.c_int
        dims = np.zeros(7, np.int32)
        L.catan_feature_dims(dims.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        nn, fn, ne, fe, nt, ft, fg = (int(x) for x in dims)
        self.nn, self.fn, self.ne, self.fe, self.nt, self.ft, self.fg = nn, fn, ne, fe, nt, ft, fg
        self.dim = int(L.catan_obs_dim())
        assert self.dim == nn * fn + ne * fe + nt * ft + fg
        self.layout: dict[str, dict[str, slice]] = {}
        for block in L.catan_feature_layout().decode().split(";"):
            name, items = block.split("=")
            off, fields = 0, {}
            for item in items.split(","):
                k, n = item.split(":")
                fields[k] = slice(off, off + int(n))
                off += int(n)
            self.layout[name] = fields
        self.L, self.buf = L, np.zeros(self.dim, np.float32)

    def __call__(self, handle, player: int):
        self.L.game_obs(handle, player, self.buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        o = self.buf.copy()
        a = self.nn * self.fn
        b = a + self.ne * self.fe
        c = b + self.nt * self.ft
        return (o[:a].reshape(self.nn, self.fn), o[a:b].reshape(self.ne, self.fe),
                o[b:c].reshape(self.nt, self.ft), o[c:])


# ---- column correspondence ---------------------------------------------------------------------
# Entity blocks: (their name, our group, our offset within the group or None for the whole
# group, note). Values compared as is (both encoders use the same constants on entities).

CORNER_MAP = [
    ("own_me_settle", "building", 0, ""), ("own_me_city", "building", 1, ""),
    ("own_op_settle", "building", 2, ""), ("own_op_city", "building", 3, ""),
    ("open", "open", None, ""), ("road_me", "road", 0, ""), ("road_op", "road", 1, ""),
    ("port", "port", None, ""), ("pips", "pips", None, ""), ("pips_total", "pips_total", None, ""),
    ("robber_adj", "robber", None, ""), ("settle_ok_me", "settle_ok", 0, ""),
    ("settle_ok_op", "settle_ok", 1, ""), ("dist_me", "dist_me", None, ""),
    ("dist_op", "dist_op", None, ""), ("pips_live", "pips_live", None, ""),
    ("land_tiles", "land", None, ""), ("res_kinds", "kinds", None, ""),
    ("p_pay_next", "pay_next", None, ""), ("lr_cut_op", "cut_op", None, ""),
    ("lr_cut_me", "cut_me", None, ""),
]
EDGE_MAP = [
    ("road_me", "road", 0, ""), ("road_op", "road", 1, ""), ("conn_me", "buildable", 0, ""),
    ("conn_op", "buildable", 1, ""), ("dlr_me", "gain", 0, ""), ("dlr_op", "gain", 1, ""),
    ("coastal", "coastal", None, ""), ("port_edge", "harbor", None, ""),
]
TILE_MAP = [
    ("res", "type", None, ""), ("pips", "pips", None, ""), ("number", "token", None, ""),
    ("robber", "robber", None, ""), ("bld_me", "level", 0, ""), ("bld_op", "level", 1, ""),
    ("prod_me", "prod", 0, ""), ("prod_op", "prod", 1, ""), ("robber_ok", "robber_ok", None, ""),
    # Their names are swapped relative to the formula: their 'steal_me' (col 23) is
    # lv_op > 0 && !prot_op && op holds cards, i.e. our steal_op (col 23).
    ("steal_me", "steal_op", None, "their name 'steal_me' = our steal_op (same formula, col 23)"),
    ("steal_op", "steal_me", None, "their name 'steal_op' = our steal_me (col 24)"),
    ("p_num_me", "p_me", None, ""), ("p_num_op", "p_op", None, ""),
]
TILE_THEIRS_ONLY = ["hurts_me"]
TILE_OURS_ONLY = ["open"]
CORNER_OURS_ONLY: list[str] = []
EDGE_OURS_ONLY: list[str] = []

# Global: (label, our columns (group, sub-index or None), their columns -> our units, note).
# Each 'theirs' is a function of their named global slices returning an array in our units.
PH_ORDER = ["SETUP", "ROLL", "DISCARD", "MOVE_ROBBER", "STEAL", "MAIN", "ROAD_BUILDING",
            "YOP_PICK", "MONOPOLY_PICK", "EXCHANGE_RECV", "TERMINAL"]


def _phase_ours(t):
    out = np.zeros(11, np.float32)
    ph = t["phase"]
    if ph.any():
        out[PH_ORDER.index(THEIR_PHASE_TO_OURS[int(np.argmax(ph))])] = 1
    return out


def _setup_step_ours(t):
    # Their round r and phase (0 setup_settle, 1 setup_road) -> our step 2 r + (1 for the road).
    out = np.zeros(8, np.float32)
    if t["setup_step"].any():
        out[2 * int(np.argmax(t["setup_step"])) + int(t["phase"][1] > 0)] = 1
    return out


def G(label, ours, theirs, note=""):
    return (label, ours, theirs, note)


GLOBAL_MAP = [
    G("phase", [("phase", None)], _phase_ours,
      "their 7 phases mapped: setup_settle/setup_road -> SETUP, pre_roll -> ROLL, robber -> "
      "MOVE_ROBBER, free_road -> ROAD_BUILDING; our STEAL/YOP_PICK/MONOPOLY_PICK/EXCHANGE_RECV/"
      "TERMINAL never occur at a lockstep point"),
    G("hand_me", [("hand_me", None)], lambda t: t["res_me"]),
    G("hand_op", [("hand_op", None)], lambda t: t["res_op"]),
    G("hand_size_me", [("hand_size_me", None)], lambda t: t["hand_me"]),
    G("hand_size_op", [("hand_size_op", None)], lambda t: t["hand_op"]),
    G("dev_me", [("dev_me", None)], lambda t: t["dev_me"]),
    G("dev_new_me", [("dev_new_me", None)], lambda t: t["dev_new_me"]),
    G("dev_op (count)", [("dev_op", None)], lambda t: t["dev_hidden_op"]),
    G("dev_played (both)", [("dev_played", None)], lambda t: t["played_me"] + t["played_op"],
      "ours: per type summed over both players; theirs: per type per player"),
    G("knights me/op", [("knights", None)],
      lambda t: np.array([t["played_me"][0], t["played_op"][0]])),
    G("deck", [("deck", None)], lambda t: t["deck"]),
    G("bank", [("bank", None)], lambda t: t["bank"]),
    G("vp true me", [("vp", 0)], lambda t: t["vp_me"]),
    G("vp pub me", [("vp", 1)], lambda t: t["vp_pub_me"]),
    G("vp pub op", [("vp", 2)], lambda t: t["vp_pub_op"]),
    G("vp still needed", [("vp", 3)], lambda t: t["vp_to_win"],
      "ours max(0, .); theirs unclamped (never negative at a decision)"),
    G("awards", [("awards", None)],
      lambda t: np.concatenate([t["lr_me"], t["lr_op"], t["la_me"], t["la_op"]])),
    G("road_len", [("road_len", None)], lambda t: np.concatenate([t["road_len_me"], t["road_len_op"]])),
    G("pieces_me", [("pieces_me", None)], lambda t: t["left_me"][[2, 0, 1]],
      "order differs: ours roads, settlements, cities; theirs settlements, cities, roads"),
    G("pieces_op", [("pieces_op", None)], lambda t: t["left_op"][[2, 0, 1]], "order differs"),
    G("ratio_me", [("ratio_me", None)], lambda t: t["ratio_me"]),
    G("ratio_op", [("ratio_op", None)], lambda t: t["ratio_op"]),
    G("turn", [("turn", None)], lambda t: t["turn"] * 100 / 200,
      "normalisation: ours turn/200, theirs turn/100 (rescaled)"),
    G("played_dev", [("played_dev", None)], lambda t: t["dev_played"]),
    G("free_roads", [("free_roads", None)], lambda t: t["free_roads"]),
    G("discard me/op", [("discard", None)],
      lambda t: np.concatenate([t["discard_me"], t["discard_op"]])),
    G("over_limit", [("over_limit", None)],
      lambda t: np.concatenate([t["over_limit_me"], t["over_limit_op"]])),
    G("my_turn", [("my_turn", None)], lambda t: t["my_turn"]),
    G("first (seat0)", [("first", None)], lambda t: t["seat0"]),
    G("rolled", [("rolled", None)], lambda t: t["has_rolled"]),
    G("i_roll_next", [("i_roll_next", None)], lambda t: t["i_roll_next"]),
    G("last_roll", [("last_roll", None)], lambda t: t["last_roll"]),
    G("roll_me", [("roll_me", None)], lambda t: t["roll_me"]),
    G("roll_op", [("roll_op", None)], lambda t: t["roll_op"]),
    G("protected", [("protected", None)], lambda t: np.concatenate([t["prot_me"], t["prot_op"]])),
    G("setup_step", [("setup_step", None)], _setup_step_ours,
      "ours: settlement and road of each round are steps; theirs: the round, with their phase "
      "telling settlement from road"),
    G("traded_for", [("traded_for", None)], lambda t: t["traded_me"],
      "ours: the current player's; theirs: mine (equal when I decide on my turn; theirs is "
      "cleared at my turn end, so it is 0 on op's turn too)"),
    G("prod_me", [("prod_me", None)], lambda t: t["prod_me"]),
    G("prod_op", [("prod_op", None)], lambda t: t["prod_op"]),
    G("prod_raw_me", [("prod_raw_me", None)], lambda t: t["prod_raw_me"]),
    G("prod_raw_op", [("prod_raw_op", None)], lambda t: t["prod_raw_op"]),
    G("spot_me", [("spot_me", None)], lambda t: t["spot_best_me"]),
    G("spots_me", [("spots_me", None)], lambda t: t["spot_n_me"]),
    G("spot_op", [("spot_op", None)], lambda t: t["spot_best_op"]),
    G("spots_op", [("spots_op", None)], lambda t: t["spot_n_op"]),
    G("short_me (need)", [("short_me", None)], lambda t: t["need_me"]),
    G("short_trade_me", [("short_trade_me", None)], lambda t: t["need_trade_me"]),
    G("eta_me", [("eta_me", None)], lambda t: t["eta_me"]),
    G("short_op (need)", [("short_op", None)], lambda t: t["need_op"]),
    G("short_trade_op", [("short_trade_op", None)], lambda t: t["need_trade_op"]),
    G("eta_op", [("eta_op", None)], lambda t: t["eta_op"]),
    G("army_need", [("army_need", None)],
      lambda t: np.concatenate([t["army_need_me"], t["army_need_op"]])),
    G("road_need", [("road_need", None)],
      lambda t: np.concatenate([t["road_need_me"], t["road_need_op"]])),
    G("dice_left (pairs)", [("dice_left", None)], lambda t: t["dice_pairs"]),
    G("dice_recent", [("dice_recent", None)], lambda t: t["dice_recent"]),
    G("dice_cards", [("dice_cards", None)], lambda t: t["dice_cards"]),
    G("streak", [("streak", None)], lambda t: np.concatenate([t["streak_me"], t["streak_op"]])),
    G("sevens", [("sevens", None)],
      lambda t: np.concatenate([t["sevens_me"], t["sevens_op"]]) * 5 / 10,
      "normalisation: ours /10, theirs /5 (rescaled)"),
    G("op_dev_exp", [("op_dev_exp", None)], lambda t: t["opp_dev_exp"],
      "belief condition differs: ours caps op VP cards below vp_to_win - max(op public VP, "
      "op VP at their last turn end); theirs uses op public VP only"),
    G("draw_odds", [("draw_odds", None)], lambda t: t["draw_odds"], "same belief difference"),
    G("op_vp_exp", [("op_vp_exp", None)], lambda t: t["opp_vp_exp"], "same belief difference"),
    G("op_near (win_in1/2)", [("op_near", None)],
      lambda t: np.concatenate([t["opp_win_in1"], t["opp_win_in2"]]), "same belief difference"),
    G("vp_gain_me", [("vp_gain_me", None)], lambda t: t["vp_gain_me"]),
    G("vp_gain_op", [("vp_gain_op", None)], lambda t: t["vp_gain_op"],
      "same belief difference (P(op holds a knight))"),
    G("played_me (non-knight)", [("played_me", None)], lambda t: t["played_me"][2:5],
      "road building, year of plenty, monopoly; knights are in 'knights me/op', and neither "
      "engine plays VP cards"),
    G("played_op (non-knight)", [("played_op", None)], lambda t: t["played_op"][2:5], "as played_me"),
]
GLOBAL_THEIRS_ONLY = ["balanced"]
GLOBAL_OURS_ONLY = ["dev_new_op", "actions", "yop", "exchange_give", "discard_floor", "op_vp_card"]


# ---- positions --------------------------------------------------------------------------------

def tags(g, d, decider):
    """Category tags of a position (for coverage and per-category mismatch counts)."""
    ph = g.phase.name
    out = {f"phase:{ph}", f"seat:{decider}"}
    if ph != "SETUP":
        top = max(g.public_vp[:2])
        out.add("stage:early" if top <= 5 else "stage:mid" if top <= 9 else "stage:late")
    else:
        out.add("stage:setup")
    if sum(g.dev_cards(decider)) > 0:
        out.add("dev:holding")
    if d.get("played_dev_this_turn"):
        out.add("dev:played_this_turn")
    if g.current_player != decider:
        out.add("off_turn_decider")
    return out


def play_positions(ce, ref, ours, their_obs, seed, rng, keep_prob, max_steps=4000):
    """One lockstep game; yields (meta, our flat obs, their blocks) at sampled decisions."""
    P = ce.Phase
    sub = (P.YOP_PICK, P.MONOPOLY_PICK, P.EXCHANGE_RECV)
    g = ce.Game(seed, variant="dcog1v1", auto_chance=False)
    ref.new(seed)
    ref.set_fields(ours.board_fields(g))
    style = seed % 3  # 0, 1: greedy with random moves mixed in; 2: build-biased random
    eps = [0.1, 0.35, 1.0][style]
    steps = 0
    while not g.done and steps < max_steps:
        decider = g.decider
        ph = g.phase
        rare = ph in (P.SETUP, P.DISCARD, P.MOVE_ROBBER, P.ROAD_BUILDING)
        if rng.random() < (1.0 if rare else keep_prob):
            ob = g.graph_observation(decider)
            th = their_obs(ref.g, decider)
            d = g.state_dict()
            meta = {"seed": seed, "ply": g.ply, "turn": g.turn, "phase": ph.name,
                    "decider": decider, "current": g.current_player,
                    "tags": sorted(tags(g, d, decider))}
            yield meta, ob, th
        if rng.random() < eps:
            comp = ours.composites(g)
            keys = sorted(comp)
            if style == 2:
                build = [a for a in keys if 54 <= a < 180 or a == 199 or (a < 54 and ph != P.SETUP)]
                a = rng.choice(build) if build and rng.random() < 0.6 else rng.choice(keys)
            else:
                a = rng.choice(keys)
            for t, arg in comp[a]:
                g.step(t, arg)
        else:
            stepped = []
            while True:
                t, arg = g.greedy_action()
                stepped.append((t, arg))
                g.step(t, arg)
                if not (g.kind == ce.DecisionKind.PLAYER and g.phase in sub):
                    break
            a = ours.their_action(stepped)
        while g.kind == ce.DecisionKind.PLAYER and g.phase == P.STEAL:
            (t, arg), = g.legal_actions()
            g.step(t, arg)
        outcome = None
        if g.kind == ce.DecisionKind.CHANCE:
            w = g.chance_weights()
            pick = rng.choices(range(len(w)), weights=w)[0]
            g.apply_chance(pick)
            outcome = pick + 2 if a == A_ROLL else pick
        ref.apply(a, outcome)
        steps += 1
        their_dec = ref.L.game_decision(ref.g)
        if not g.done and their_dec != g.decider:
            raise RuntimeError(f"seed {seed} ply {g.ply}: engines diverged")


# ---- comparison -------------------------------------------------------------------------------

class Stat:
    def __init__(self, note=""):
        self.n = 0
        self.diff = 0
        self.max = 0.0
        self.examples = []
        self.by_tag = Counter()
        self.note = note

    def add(self, meta, d, where, ours_v, theirs_v, k_examples):
        self.n += 1
        m = float(np.max(np.abs(d))) if d.size else 0.0
        if m > TOL:
            self.diff += 1
            self.max = max(self.max, m)
            for t in meta["tags"]:
                self.by_tag[t] += 1
            if len(self.examples) < k_examples:
                self.examples.append({**{k: meta[k] for k in ("seed", "ply", "turn", "phase",
                                                              "decider", "current")},
                                      "at": where, "ours": ours_v, "theirs": theirs_v})


def our_cols(groups, spec):
    name, sub = spec
    off, width = groups[name]
    return [off + sub] if sub is not None else list(range(off, off + width))


def r(x):
    return [round(float(v), 4) for v in np.atleast_1d(x)]


def run(lib, positions, first_seed, keep_prob, k_examples, log=print):
    import catan_engine as ce
    ref = Reference(lib)
    ref.L.game_decision.restype = ctypes.c_int
    ours = Ours(ce, ref)
    th = TheirObs(ref)
    GR = {blk: {n: (o, w) for n, o, w in v} for blk, v in ce.GRAPH_FEATURE_GROUPS.items()}
    C, E, T, GG = ce.GRAPH_CORNER_FEATURES, ce.GRAPH_EDGE_FEATURES, ce.GRAPH_TILE_FEATURES, \
        ce.GRAPH_GLOBAL_FEATURES
    assert th.fn == C and th.fe == E and th.ft == T, "entity widths differ"
    ca, ea, ta = 0, 54 * C, 54 * C + 72 * E
    ga = ta + 19 * T
    v2n, e2e = np.array(ours.v2n), np.array(ours.e2e)
    LT = th.layout

    stats: dict[str, Stat] = {}
    only: dict[str, list] = defaultdict(lambda: [0, 0, 0.0])  # name -> [n, nonzero, max]
    coverage = Counter()
    extra = defaultdict(Counter)

    def entity(block, mapping, ours_rows, their_rows, groups, meta):
        for tname, oname, sub, note in mapping:
            tcols = list(range(LT[block][tname].start, LT[block][tname].stop))
            ocols = our_cols(groups, (oname, sub))
            assert len(tcols) == len(ocols), (block, tname)
            ov, tv = ours_rows[:, ocols], their_rows[:, tcols]
            d = ov - tv
            key = f"{block}.{tname}->{oname}" + (f"[{sub}]" if sub is not None else "")
            st = stats.setdefault(key, Stat(note))
            bad = np.flatnonzero(np.abs(d).max(1) > TOL)
            where = int(bad[0]) if bad.size else -1
            st.add(meta, d, f"{block} {where} (ours index)", r(ov[where]) if where >= 0 else [],
                   r(tv[where]) if where >= 0 else [], k_examples)

    seed = first_seed
    n = 0
    rng = random.Random(first_seed * 1000003 + 7)
    while n < positions:
        for meta, ob, (tn, te, tt, tg) in play_positions(ce, ref, ours, th, seed, rng, keep_prob):
            n += 1
            for t in meta["tags"]:
                coverage[t] += 1
            corners = ob[ca:ea].reshape(54, C)
            edges = ob[ea:ta].reshape(72, E)
            tiles = ob[ta:ga].reshape(19, T)
            glob = ob[ga:]
            # Their rows in our order: our vertex v is their node v2n[v].
            entity("node", CORNER_MAP, corners, tn[v2n], GR["corner"], meta)
            entity("edge", EDGE_MAP, edges, te[e2e], GR["edge"], meta)
            entity("tile", TILE_MAP, tiles, tt, GR["tile"], meta)
            tgl = {k: tg[s] for k, s in LT["glob"].items()}
            for label, ospecs, fn, note in GLOBAL_MAP:
                ocols = sum((our_cols(GR["global"], s) for s in ospecs), [])
                ov = glob[ocols]
                tv = np.asarray(fn(tgl), np.float32).reshape(-1)
                assert ov.shape == tv.shape, label
                st = stats.setdefault("glob." + label, Stat(note))
                st.add(meta, ov - tv, "global", r(ov), r(tv), k_examples)
                if label == "i_roll_next" and abs(float(ov[0] - tv[0])) > TOL:
                    extra["i_roll_next_mismatch_by"][f"{meta['phase']} seat{meta['decider']}"] += 1
                if label == "last_roll" and abs(ov - tv).max() > TOL:
                    extra["last_roll_mismatch_by_phase"][meta["phase"]] += 1
            # One-sided features.
            for name in GLOBAL_THEIRS_ONLY:
                v = tgl[name]
                o = only["theirs glob." + name]
                o[0] += 1
                o[1] += bool(np.abs(v).max() > TOL)
                o[2] = max(o[2], float(np.abs(v).max()))
            for name in TILE_THEIRS_ONLY:
                v = tt[:, LT["tile"][name]]
                o = only["theirs tile." + name]
                o[0] += 1
                o[1] += bool(np.abs(v).max() > TOL)
                o[2] = max(o[2], float(np.abs(v).max()))
            for name in GLOBAL_OURS_ONLY:
                off, w = GR["global"][name]
                v = glob[off:off + w]
                o = only["ours glob." + name]
                o[0] += 1
                o[1] += bool(np.abs(v).max() > TOL)
                o[2] = max(o[2], float(np.abs(v).max()))
            for name in TILE_OURS_ONLY:
                off, w = GR["tile"][name]
                v = tiles[:, off:off + w]
                o = only["ours tile." + name]
                o[0] += 1
                o[1] += bool(np.abs(v).max() > TOL)
                o[2] = max(o[2], float(np.abs(v).max()))
            # Coverage of the per-player played counts and vp_gain.
            pm, po = tgl["played_me"] * 5, tgl["played_op"] * 5
            if (pm[1:] + po[1:]).sum() > 0:
                extra["played_non_knight"]["any played"] += 1
                if ((pm[1:] > 0) & (po[1:] > 0)).any():
                    extra["played_non_knight"]["both players played the same type"] += 1
            vg = np.concatenate([tgl["vp_gain_me"], tgl["vp_gain_op"]]) * 5
            extra["vp_gain_me"][f"{vg[0]:.2f}"[:3]] += 1
            extra["vp_gain_op"][f"{vg[1]:.2f}"[:3]] += 1
            if n >= positions:
                break
        seed += 1
    log(f"{n} positions from games {first_seed}..{seed - 1}")
    return {"positions": n, "games": seed - first_seed, "coverage": dict(sorted(coverage.items())),
            "stats": {k: {"n": s.n, "differ": s.diff, "frac": s.diff / max(1, s.n), "max": s.max,
                          "note": s.note, "by_tag": dict(s.by_tag.most_common()),
                          "examples": s.examples} for k, s in stats.items()},
            "one_sided": {k: {"n": v[0], "nonzero_frac": v[1] / max(1, v[0]), "max": v[2]}
                          for k, v in only.items()},
            "extra": {k: dict(v.most_common()) for k, v in extra.items()}}


def report(out, k_examples):
    lines = [f"positions {out['positions']} from {out['games']} games",
             "coverage: " + ", ".join(f"{k} {v}" for k, v in out["coverage"].items()), ""]
    rows = sorted(out["stats"].items(), key=lambda kv: (-kv[1]["frac"], -kv[1]["max"]))
    lines.append(f"{'feature':44s} {'differ':>7s} {'frac':>7s} {'max|d|':>8s}")
    for k, s in rows:
        lines.append(f"{k:44s} {s['differ']:7d} {s['frac']:7.3f} {s['max']:8.4f}"
                     + (f"   [{s['note']}]" if s["note"] else ""))
    lines.append("")
    lines.append("mismatching features, examples:")
    for k, s in rows:
        if not s["differ"]:
            continue
        top = ", ".join(f"{t} {c}" for t, c in list(s["by_tag"].items())[:8])
        lines.append(f"* {k}: {s['differ']}/{s['n']}  by tag: {top}")
        for ex in s["examples"][:k_examples]:
            lines.append(f"    seed {ex['seed']} ply {ex['ply']} turn {ex['turn']} {ex['phase']} "
                         f"decider {ex['decider']} cur {ex['current']} @ {ex['at']}: "
                         f"ours {ex['ours']} theirs {ex['theirs']}")
    lines.append("")
    lines.append("one-sided features (fraction of positions nonzero, max value):")
    for k, v in sorted(out["one_sided"].items()):
        lines.append(f"  {k:32s} nonzero {v['nonzero_frac']:.3f}  max {v['max']:.3f}")
    lines.append("")
    for k, v in out["extra"].items():
        lines.append(f"{k}: {v}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lib", default=os.environ.get("CATAN_DCOG_LIB",
                                                    str(THEIRS_ROOT / "engine" / "libcatan.so")))
    ap.add_argument("--positions", type=int, default=2000)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--keep", type=float, default=0.12,
                    help="sampling probability of a common (ROLL/MAIN) decision; setup, discard, "
                         "robber and road-building decisions are always kept")
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    out = run(args.lib, args.positions, args.first_seed, args.keep, args.examples)
    print(report(out, args.examples))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
