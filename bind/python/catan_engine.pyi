"""Python bindings for the C++ Catan engine.

Built by CMake with -DCATAN_BUILD_PYTHON=ON (preset `python`) as the extension module
`catan_engine`. For debugging, notebooks, tests and Python-driven training; the rules, legal
moves, belief tracking and encoding all run in C++.

Conventions
- Players are absolute seats 0..3. "No player" is None in scalars and -1 in numpy arrays.
- An action is a pair (type, arg) of ints: an ActionType and its parameter (vertex, edge, hex,
  dev card, resource, or for STEAL the victim relative to the decider: 0 = next seat,
  1 = across, 2 = previous). See core/include/catan/action.h.
- Observations and masks are uint8 numpy arrays laid out as in encode/include/catan/encode.h.
  Every returned array is a fresh copy, safe to keep (e.g. in a rollout buffer).
- Bad input (illegal action, wrong decision kind, out-of-range seat or index, wrong array
  shape or dtype) raises ValueError.
- Everything is deterministic in the seed: the board is random_board(seed) (or the standard
  board), and dice, dev draws and steals are drawn from the seed as the C++ drivers do.
- Rules variants (core/include/catan/variant.h): "standard" (the default: 4 players, 10 VP)
  and "dcog1v1" (the catan.dcog.com ranked 1v1 game: 2 players in seats 0 and 1, 15 VP,
  discard above 9, friendly robber below 3 public VP, balanced dice, no trading back,
  rotated harbor frame, 3000-action cap). In a 2-player game seats 2 and 3 are empty (zero
  everywhere), a STEAL arg 0 is the one opponent, and observation rows of relative seats 2
  and 3 are zero.
"""

import enum
from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

ENCODE_VERSION: int
OBS_SIZE: int  # 2355
MASK_SIZE: int  # 225
NUM_PLAYERS: int  # 4
NUM_ACTION_TYPES: int  # 13
VICTORY_POINTS_TO_WIN: int  # 10
TURN_CAP: int  # 1000 (standard rules)
RULES_FEATURES: int  # 64: size of rules_observation(); see RULES_* in encode.h
RULES_ENCODE_VERSION: int
VARIANTS: list[str]  # ["standard", "dcog1v1"]

# Observation sections: name -> (byte offset, rows, bytes per row); see OBS_SECTIONS in encode.h.
OBS_SECTIONS: dict[str, tuple[int, int, int]]
# Mask sections: "type", "settlement", "city", "edge", "tile", "devcard", "player",
# "resource" -> (byte offset, size); see MASK_* in encode.h.
MASK_SECTIONS: dict[str, tuple[int, int]]

class ActionType(enum.IntEnum):
    ROLL = 0
    BUILD_ROAD = 1
    BUILD_SETTLEMENT = 2
    BUILD_CITY = 3
    BUY_DEV = 4
    PLAY_DEV = 5
    BANK_EXCHANGE = 6
    MOVE_ROBBER = 7
    STEAL = 8
    DISCARD = 9
    END_TURN = 10
    PROPOSE_TRADE = 11
    RESPOND_TRADE = 12

class Phase(enum.IntEnum):
    SETUP = 0
    ROLL = 1
    DISCARD = 2
    MOVE_ROBBER = 3
    STEAL = 4
    MAIN = 5
    ROAD_BUILDING = 6
    YOP_PICK = 7
    MONOPOLY_PICK = 8
    EXCHANGE_RECV = 9
    TERMINAL = 10

class Resource(enum.IntEnum):
    BRICK = 0
    LUMBER = 1
    WOOL = 2
    GRAIN = 3
    ORE = 4

class DevCard(enum.IntEnum):
    KNIGHT = 0
    VICTORY_POINT = 1
    ROAD_BUILDING = 2
    YEAR_OF_PLENTY = 3
    MONOPOLY = 4

class DecisionKind(enum.IntEnum):
    PLAYER = 0
    CHANCE = 1
    TERMINAL = 2

class EventType(enum.IntEnum):
    SETTLEMENT_BUILT = 0
    CITY_BUILT = 1
    ROAD_BUILT = 2
    GAIN = 3
    SPEND = 4
    DISCARD = 5
    DICE_ROLLED = 6
    ROBBER_MOVED = 7
    STEAL = 8
    DEV_BOUGHT = 9
    DEV_PLAYED = 10
    MONOPOLY = 11
    LONGEST_ROAD = 12
    LARGEST_ARMY = 13
    TURN_ENDED = 14
    GAME_OVER = 15

class Event:
    """One thing that happened, carrying the full truth (see core/include/catan/event.h)."""

    type: EventType
    player: int | None
    target: int | None
    a: int
    b: int
    def describe(self, observer: int | None = None) -> str:
        """describe_event: hides a steal's resource / a bought card from other observers."""
    def __str__(self) -> str: ...  # describe(None)
    def __repr__(self) -> str: ...

def random_below(seed: int, stream: int, index: int, bound: int) -> int:
    """The engine's counter-based RNG (rng.h): uniform in [0, bound), pure in its inputs."""

def topology() -> dict[str, list]:
    """Fixed board geometry from topology.h: "hex_coord" [(q, r)] * 19, "hex_vertices",
    "hex_edges", "hex_neighbors" (None for sea) [[6 ints]] * 19, "vertex_hexes",
    "vertex_vertices", "vertex_edges" (variable-length lists, padding dropped) * 54,
    "edge_vertices" [(v0, v1)] * 72, "port_slots" [(edge, v0, v1, hex)] * 9 (the printed
    harbor frame), "coast" [(edge, v0, v1, hex)] * 30 (coastal edges clockwise from port slot
    0's), "port_slot_coast" [int] * 9 (each port slot's position on the coast)."""

def rules(variant: str = "standard") -> dict[str, object]:
    """A variant's rules table: "variant", "num_players", "vp_to_win", "discard_threshold",
    "friendly_robber_vp" (0: off), "balanced_dice", "no_trade_back", "rotate_ports",
    "turn_cap" (0: none), "action_cap" (0: none). ValueError for an unknown variant."""

class Game:
    """One game: board, full state, every observer's belief, and the seed for chance.

    With auto_chance (default), chance decisions (dice, dev draws, steals) are resolved from
    the seed right after each step, so a game only ever waits on a player or is over."""

    def __init__(self, seed: int, standard_board: bool = False,
                 auto_chance: bool = True, variant: str = "standard") -> None: ...
    @staticmethod
    def from_position(board: dict, state: dict, dice: dict, seed: int = 0,
                      variant: str = "dcog1v1") -> "Game":
        """A game that starts at a given position, e.g. one followed on another server
        (tools/ladder.py); auto_chance is off. `board` as board() ("hex_type", "token",
        "port_type", "ports", of which only the edge is read), `dice` as dice_state(), `state` as
        state_dict(): "vertex", "roads", "road_len", "hands", "dev_held", "dev_bought_this_turn",
        "dev_played_by", "vp_at_turn_end", "longest_road_holder", "largest_army_holder",
        "current_player", "phase", "turn", "actions", "setup_step", "dice", "robber",
        "played_dev_this_turn", "free_roads", "traded_for", "pending_discard"; what follows from
        these (bank, counts, public VP, the deck) is computed. 2-player variants only, whose hands
        both players know; `dev_held` of a seat whose cards you cannot see may be any cards that
        could be there: no player reads it. ValueError for a position inside a move (STEAL,
        YOP_PICK, MONOPOLY_PICK, EXCHANGE_RECV), a finished game, or one that breaks a rule of
        invariant_violation or belief_violation."""
    @property
    def seed(self) -> int: ...
    @property
    def variant(self) -> str: ...
    @property
    def rules(self) -> dict[str, object]: ...  # as rules(variant)
    @property
    def num_players(self) -> int: ...

    # ---- state (read-only) ----
    @property
    def kind(self) -> DecisionKind: ...
    @property
    def phase(self) -> Phase: ...
    @property
    def decider(self) -> int | None:
        """Seat that must act now (not always current_player: discards); None unless PLAYER."""
    @property
    def current_player(self) -> int: ...
    @property
    def turn(self) -> int: ...
    @property
    def ply(self) -> int: ...
    @property
    def done(self) -> bool: ...  # TERMINAL
    @property
    def winner(self) -> int | None:
        """The seat that reached the VP target; None while playing or if a cap (turn cap, or
        the dcog action cap) ended the game."""
    @property
    def capped(self) -> bool: ...  # over, ended by a cap with no winner
    @property
    def actions(self) -> int:
        """Actions counted toward the action cap (dcog counting); 0 without one."""
    @property
    def bank(self) -> list[int]: ...  # per Resource
    @property
    def traded_for(self) -> list[int]:
        """Resources received from the bank this turn (no_trade_back: not tradable back)."""
    def dice_state(self) -> dict[str, object]:
        """Balanced dice state (all zero under standard rules): "left" [int] * 11 cards per
        total 2..12, "recent" [outcome index] (last 5 rolls, oldest first), "sevens" [int] * 4,
        "streak_seat" int | None, "streak" int, "rolled" [seat]."""
    def state_dict(self) -> dict[str, object]:
        """The whole GameState as plain values (full truth; debugging and differential tests):
        PublicState fields by name ("vertex" [(owner, is_city) | None] * 54, "roads" [[edge]]
        per seat, "hand_size", "public_vp", "road_len", "pieces_left", "robber",
        "longest_road_holder", ... ) and HiddenState's "hands", "dev_held", "dev_deck",
        "dev_bought_this_turn", and the public part of the belief ("dev_played_by",
        "vp_at_turn_end")."""
    def robber_protected(self, player: int) -> bool:
        """The friendly robber spares this seat now (public VP below the threshold)."""
    @property
    def public_vp(self) -> list[int]: ...
    @property
    def vp(self) -> list[int]:
        """True VP: public VP plus hidden VP cards. Full truth; never show it to a policy."""
    def hand(self, player: int) -> list[int]:
        """True resource counts per Resource. Full truth (debugging only)."""
    def dev_cards(self, player: int) -> list[int]:
        """True dev cards held per DevCard. Full truth (debugging only)."""
    def board(self) -> dict[str, list]:
        """"hex_type" [int HexType] * 19 (5 = desert), "token" [int] * 19 (0 = desert),
        "port_type" [int PortType] * 9 (5 = 3:1) per port slot, "ports" [(edge, v0, v1, hex)]
        * 9 where each harbor actually is (rotated along the coast under dcog1v1),
        "vertex_port" [int PortType | None] * 54, "robber" int hex."""

    # ---- acting ----
    def legal_actions(self) -> list[tuple[int, int]]:
        """Every legal (type, arg), in the engine's canonical order (nth_legal); [] unless
        kind is PLAYER."""
    def is_legal(self, type: int, arg: int = 0) -> bool: ...
    def step(self, type: int, arg: int = 0) -> list[Event]:
        """Apply the decider's action, then (auto_chance) resolve chance until a player must
        act or the game ends. Returns every event, in order. Raises ValueError, leaving the
        game unchanged, if kind is not PLAYER or the action is illegal."""
    def chance_weights(self) -> list[int]:
        """Outcome weights of the pending chance decision, one per outcome (11 for dice, 5 for
        dev draws and steals; index = outcome, see decision.h); [] unless kind is CHANCE (only
        reachable with auto_chance=False). Integers: balanced dice weights can be large."""
    def next_roll_weights(self, roller: int | None = None) -> list[int]:
        """Integer weights of the next roll's totals 2..12 for `roller` (default: the current
        player before their roll, else the next seat) in the current state: 2d6 counts, or
        under balanced dice the exact weights the engine would use. For dice expectimax."""
    def apply_chance(self, outcome: int) -> list[Event]:
        """Resolve the pending chance decision; ValueError if none or weight 0."""
    def greedy_action(self) -> tuple[int, int]:
        """The greedy baseline's choice for the decider, with the rng value match.cpp uses
        (random_u64(seed, 100 + decider, ply)). ValueError unless kind is PLAYER."""

    # ---- network input ----
    def observation(self, observer: int | None = None) -> npt.NDArray[np.uint8]:
        """encode() for `observer` (default: the decider), shape (OBS_SIZE,). Uses only what
        that seat may know. ValueError if observer is None and no player is to act."""
    def rules_observation(self, observer: int | None = None) -> npt.NDArray[np.uint8]:
        """encode_rules() for `observer` (default: the decider), shape (RULES_FEATURES,):
        the rules and their public state (balanced dice, protection, traded_for, next-roll
        odds); public only."""
    def mask(self) -> npt.NDArray[np.uint8]:
        """encode_mask() of the current decision, shape (MASK_SIZE,); all zero unless PLAYER."""
    def graph_observation(self, observer: int | None = None) -> npt.NDArray[np.float32]:
        """encode_graph() (encode/graph_encode.h) for `observer` (default: the decider), shape
        (GRAPH_INPUT_SIZE,): the board-graph network's flat input (corners, edges, tiles,
        global). Uses only what that seat may know. ValueError unless the game has 2 players
        (dcog1v1) and observer is 0 or 1, or if observer is None and no player is to act."""

    # ---- text ----
    def describe(self, type: int, arg: int = 0) -> str:
        """describe_action for the current decider and phase."""
    def render(self, observer: int | None = None, vertex_ids: bool = False,
               edge_ids: bool = False) -> str:
        """render_state; observer None is the god view."""
    def __str__(self) -> str: ...  # render()

    # ---- misc ----
    def copy(self) -> "Game":
        """Independent deep copy: board, state, belief, seed and auto_chance."""
    def state_hash(self) -> int: ...  # state_hash(), as pinned by the C++ golden tests

class VecGames:
    """n independent games for batched play, e.g. PPO rollouts.

    Every game always waits on a PLAYER decision: chance is resolved from the seed, and a game
    that ends is reported by step() and restarted at once on the next unused seed. Seeds are
    handed out in order: game i starts on first_seed + i, and restarts take first_seed + n,
    first_seed + n + 1, ... in the order they happen (within one step, by game index), so a
    run is reproducible from (n, first_seed) and the actions. Each game resolves chance and
    greedy_actions exactly as a Game with that seed would. The GIL is released while stepping
    and encoding."""

    def __init__(self, n: int, first_seed: int = 1, standard_board: bool = False,
                 variant: str = "standard") -> None: ...
    @property
    def n(self) -> int: ...
    @property
    def seeds(self) -> npt.NDArray[np.uint64]:
        """Current seed of each game, shape (n,)."""

    def observe(self) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8], npt.NDArray[np.int8]]:
        """(obs (n, OBS_SIZE), mask (n, MASK_SIZE), decider (n,)): each game's current decider,
        its observation and the legal-move mask."""
    def rules_observations(self) -> npt.NDArray[np.uint8]:
        """(n, RULES_FEATURES): each game's rules block for its current decider."""
    def step(self, types: npt.ArrayLike, args: npt.ArrayLike) -> tuple[
            npt.NDArray[np.bool_], npt.NDArray[np.int8], npt.NDArray[np.uint8],
            npt.NDArray[np.uint16]]:
        """Apply one action per game (types and args: integer arrays of shape (n,)).

        Returns (done (n,), winner (n,), vp (n, 4), turns (n,)). For a game that ended in this
        step: done is True, winner its winning seat or -1 if a cap ended it, vp the true
        final VP of each seat, turns its turn count; that game has already restarted. For the
        others: False, -1, zeros, 0. Raises ValueError naming the first illegal game, before
        any game is changed."""
    def greedy_actions(self) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
        """(types (n,), args (n,)): the greedy baseline's choice for every game's decider."""
    def game(self, i: int) -> Game:
        """A copy of game i as a Game (auto_chance on), for inspection or rendering."""

# ---- the network and the C++ rollout (infer/, selfplay/) ----

MLP_FORMAT_VERSION: int  # 1: the weights file format of infer/include/catan/mlp.h
TILES_FORMAT_VERSION: int  # 1: the weights file format of infer/include/catan/tilenet.h

class Network:
    """A policy network run in C++ (infer/network.h): an MlpNet or a TileNet. Not constructed
    directly; rollout() takes any mix of them."""

    @property
    def has_value(self) -> bool: ...
    def forward(self, obs: npt.NDArray[np.uint8]) -> tuple[
            npt.NDArray[np.float32], npt.NDArray[np.float32] | None]:
        """(logits (B, MASK_SIZE), value (B,) or None without a value head) for obs, a uint8
        array (B, OBS_SIZE). Equal to torch's forward pass to float rounding (about 1e-6)."""

class MlpNet(Network):
    """A policy network run in C++ (infer/mlp.h): the MLP of train/catan_rl/policy.py
    (log1p, layers x [Linear, LayerNorm, ReLU], a Linear head to MASK_SIZE logits; with a value
    head if the file has one), read from the bytes train/catan_rl/export.py writes. It holds
    its own copy of the weights. Raises ValueError, saying why, for a file of another format
    version, encode version, OBS_SIZE or MASK_SIZE, of the wrong length for its shape, or with
    a weight that is not finite."""

    def __init__(self, weights: bytes) -> None: ...
    @property
    def hidden(self) -> int: ...
    @property
    def layers(self) -> int: ...

class TileNet(Network):
    """The attention-over-tiles network run in C++ (infer/tilenet.h): train/catan_rl/tiles.py's
    TileNet (with a value head if the file has one: TileActorCriticNet), read from the bytes
    train/catan_rl/export.py writes (magic b"CATANTIL"). It holds its own copy of the weights.
    Raises ValueError, saying why, as MlpNet does (and for heads that do not divide dim)."""

    def __init__(self, weights: bytes) -> None: ...
    @property
    def hidden(self) -> int: ...
    @property
    def layers(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def heads(self) -> int: ...
    @property
    def blocks(self) -> int: ...
    @property
    def ff(self) -> int: ...
    @staticmethod
    def board_map() -> npt.NDArray[np.float32]:
        """(TILES * BOARD_SCORES, MASK_SIZE): the weight of each tile score in each board
        logit, as the C++ forward pass builds it from the topology (equal to
        tiles.board_map())."""

def rollout(nets: list[Network], lineup: npt.ArrayLike, first_seed: int = 1,
            standard_board: bool = False, seed: int = 0, threads: int = 1,
            record: bool = True, trace: bool = False) -> dict:
    """Plays len(lineup) games to the end in C++ (selfplay/rollout.h), on `threads` threads,
    with the GIL released. Seat s of game i is played by controller lineup[i, s]: -2 the greedy
    bot, -1 the random bot (a uniformly random legal type, then argument), k >= 0 nets[k],
    sampling from actions.py's move distribution; nets[0] is the learner. Game i is a Game on
    board seed first_seed + i, observed and resolved exactly as Game and VecGames do. Every
    sampled move is drawn from (seed, i, decision number) with the engine's counter-based RNG,
    so the result does not depend on `threads`.

    Returns a dict of numpy arrays. The learner's moves (M rows, only with record; game by
    game, each game's in play order): "obs" (M, OBS_SIZE) uint8, "mask" (M, MASK_SIZE) uint8,
    "types", "args", "game", "seat" (M,) int64, "log_prob" (M,) float32 (log P(move) under
    nets[0]). Per game: "winner" (G,) int8 (-1: the turn cap ended it), "vp" (G, 4) int64 (true
    final VP), "turns" (G,) int64. "decisions": the learner's moves (an int, recorded or not).
    With trace, every player decision of every game (game by game, in play order):
    "trace_game", "trace_seat", "trace_controller", "trace_type", "trace_arg" int64 and
    "trace_log_prob" float32 (under the controller's net; NaN for a bot). ValueError for no
    nets, a lineup that is not a (games >= 1, 4) integer array of known ids, or threads < 1."""

def expert_games(net: Network, games: int, first_seed: int = 1_000_000, seed: int = 0,
                 threads: int = 1, simulations: int = 32, determinizations: int = 8,
                 c_puct: float = 0.05, temperature: float = 0.0,
                 opponents: str = "net") -> dict:
    """Expert-iteration games in C++ (selfplay/expert.h), on `threads` threads with the GIL
    released: search (search/search.h, `simulations` >= 2 per decision, the other arguments its
    SearchConfig; opponents "net" (max^n), "policy" or "greedy") with `net` in seat i % 4 of game
    i, greedy bots in the others, on board seed first_seed + i. The searcher's forced moves are
    played without a search and not recorded. Every search is seeded from (seed, i, decision
    number), so the result does not depend on `threads`.

    Returns a dict of numpy arrays. One row per searched decision (M rows, game by game, each
    game's in play order): "obs" (M, OBS_SIZE) uint8, "mask" (M, MASK_SIZE) uint8, "target"
    (M, MASK_SIZE) float32 (the root visit distribution as the two-part move distribution:
    pi(type) in the type columns, pi(arg | type) in the type's argument section), "types",
    "args" (M,) int64 (the move played), "game" (M,) int64, "index" (M,) int64 (the searcher's
    decision number in its game, forced moves counted), "root_value" (M,) float32 (the
    searcher's visit-weighted root value). Per game: "seat", "decisions" (the searcher's, forced
    included), "turns", "simulations", "evaluations" (G,) int64, "winner" (G,) int8 (-1: the turn
    cap ended it), "vp" (G, 4) int64. ValueError for games < 1, threads < 1, simulations < 2,
    determinizations < 1, an unknown opponent model or a bad search setting."""

# ---- the board-graph network and its self-play (encode/graph_encode.h, infer/graphnet.h,
# selfplay/batch_rollout.h) ----

GRAPH_FEATURE_VERSION: int  # version of encode_graph's features (graphnet_export feature_version)
GRAPH_CORNER_FEATURES: int  # 38
GRAPH_EDGE_FEATURES: int  # 8
GRAPH_TILE_FEATURES: int  # 28
GRAPH_GLOBAL_FEATURES: int  # 254
GRAPH_INPUT_SIZE: int  # 54 * 38 + 72 * 8 + 19 * 28 + 254 = 3414
# The four sizes as graphnet.GraphConfig keywords: GraphConfig(**GRAPH_SIZES, ...).
GRAPH_SIZES: dict[str, int]
# "corner" | "edge" | "tile" | "global" -> [(group name, offset in the row, width)], in order.
GRAPH_FEATURE_GROUPS: dict[str, list[tuple[str, int, int]]]
# The 2-player mask layout: (name, start, size), as GraphConfig.mask_sections; "player" has one
# entry (the only steal target), so GRAPH_MASK_SIZE = MASK_SIZE - 2 = 223.
GRAPH_MASK_SECTIONS: list[tuple[str, int, int]]
GRAPH_MASK_SIZE: int

class GraphNet:
    """The board-graph network run in C++ (infer/graphnet.h): graphnet.GraphNet read from the
    bytes graphnet_export.to_bytes writes (magic b"CATANGRF"). Holds its own copy of the
    weights. ValueError, saying why, for bytes that are not a valid GraphNet file."""

    def __init__(self, weights: bytes) -> None: ...
    @property
    def input_size(self) -> int: ...
    @property
    def mask_size(self) -> int: ...
    @property
    def mask_sections(self) -> list[tuple[str, int, int]]: ...
    @property
    def feature_version(self) -> int: ...
    @property
    def config(self) -> dict[str, int]: ...
    @property
    def backend(self) -> str: ...  # "portable" or "blas"
    def set_backend(self, backend: str) -> None:
        """"portable" (default; bit-identical in any batch) or "blas" (Accelerate; ValueError
        if this build has none). Set before using the net from several threads."""
    @staticmethod
    def blas_available() -> bool: ...
    @staticmethod
    def blas_single_threaded() -> None:
        """Keeps Accelerate from splitting a product over its own threads (process-wide)."""
    def forward(self, x: npt.ArrayLike, mask: npt.ArrayLike | None = None) -> tuple[
            npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        """(logits (B, mask_size), value_logit (B,)) of x (B, input_size) float32, with the
        GIL released; P(win) = sigmoid(value_logit). With mask (B, mask_size) uint8 the net may
        skip illegal entries (their logits are -inf); legal ones are unchanged. Equal to torch's
        forward pass to float rounding."""
    def mask_from_engine(self, masks: npt.ArrayLike) -> npt.NDArray[np.uint8]:
        """Engine masks (B, MASK_SIZE) -> this net's layout (B, mask_size). ValueError if a
        legal entry has no column in the net's layout."""

class GraphPlayer:
    """A GraphNet choosing the move of a dcog1v1 Game's decider (search/players.h behind a
    GraphEvaluator): with simulations 0 or 1 the network's top move (or, with sample, a move
    drawn from its two-part distribution with the rng), else SO-ISMCTS (search/search.h) with
    `simulations`, `determinizations`, `c_puct`, `temperature`, `opponents` ("network": max^n,
    "policy" or "greedy"), `leaf` ("value", "greedy-rollout", "net-rollout"), `values` (how value
    leaves back up: "zerosum", the decider's value w and 1 - w for the other seat, one forward
    pass per leaf; "perseat", each seat's own value head; "auto": zerosum in 2-player games) and
    `chance` ("exact": stratified chance outcomes valued by their probabilities; "sampled": one
    sampled outcome per simulation; "auto": exact in 2-player games) and `root` ("puct", or
    "gumbel": sequential halving over at most gumbel_m moves, the final choice by Gumbel noise
    (gumbel_scale; 0: deterministic play) + log prior + sigma(completed Q), sigma's constants
    c_visit and c_scale; temperature must then be 0). Adaptive budgets (PUCT, temperature 0):
    `early_stop` ends a search whose runner-up can no longer catch up, `max_simulations` (0: off)
    extends one whose runner-up has at least `extend_ratio` of the most visits. `plan`: the
    opening planner (search/opening.h) reviews each searched setup placement: plan_screen
    playouts of plan_candidates moves, then plan_confirm fresh ones of the best against the
    search's move, which it replaces if the gain exceeds max(plan_min_gain, plan_z standard
    errors); playouts read the value plan_turns turns after the setup. `check`: the move check
    (selfplay/move_check.h) reviews every searched move after the setup that is not a step inside
    one: 32 paired playouts of the search's move and the next 3, read 8 turns on, then 96 fresh
    ones of the best other against the search's, which it replaces if the gain exceeds max(0.005,
    one standard error). check_forward evaluates the playouts in the net's place, as
    graph_az_selfplay's `forward`, at most 128 positions a call; the first check_local
    of every 16 playouts then still run on the CPU, beside it. check_threads splits its playouts over threads. Reads only what
    the decider may know (encode_graph; the search copies out the public state, its own cards
    and its own belief; playouts deal the hidden cards afresh from that belief), so the true Game can be passed. Keeps per-player counters and scratch:
    one per thread. ValueError for bad settings or a net that does not read encode_graph (one of
    another feature version); with legacy_features a version 1 net is accepted and given the
    version 1 features of each position."""

    def __init__(self, net: GraphNet, simulations: int = 0, sample: bool = False,
                 determinizations: int = 8, c_puct: float = 0.05, temperature: float = 0.0,
                 opponents: str = "network", leaf: str = "value", values: str = "auto",
                 chance: str = "auto", legacy_features: bool = False,
                 root: str = "puct", gumbel_m: int = 16,
                 gumbel_scale: float = 0.0, c_visit: float = 50.0,
                 c_scale: float = 0.1, early_stop: bool = False, max_simulations: int = 0,
                 extend_ratio: float = 0.3, plan: bool = False, plan_candidates: int = 6,
                 plan_screen: int = 32, plan_confirm: int = 128, plan_turns: int = 8,
                 plan_z: float = 2.0, plan_min_gain: float = 0.01, check: bool = False,
                 check_forward: Callable[[npt.NDArray[np.float16]], tuple] | None = None,
                 check_local: int = 0, check_threads: int = 1) -> None: ...
    def last_search(self) -> dict:
        """The latest searched decision: "action", "simulations", "evaluations", "root_value"
        (the net's own value of the root) and "root", a list of dicts, one per legal move:
        "action", "visits", "prior", "log_prior" (the net's, without noise), "q" (completed Q,
        P(win) for the decider) and "policy" (the improved policy); "plan" is None, or for a
        setup placement the planner reviewed a dict: "action" (the move played), "challenger",
        "overridden", "gain" and "std_error" (P(win)), "samples", "evaluations" (not in the
        search's); "check" likewise for a move the move check reviewed. ValueError before any."""
    def choose(self, game: Game, rng: int = 0) -> tuple[int, int]:
        """(type, arg) for game's decider; rng seeds the search or the sampled move (forced
        decisions are returned without a forward pass). ValueError unless a player is to act
        in a 2-player game."""
    def stats(self) -> dict[str, float]:
        """"decisions", "searched", "simulations", "evaluations" (the planner's and the
        check's included), "planned" and "overrides" (the planner's), "reviewed" and "replaced"
        and "review_rows" (the check's; its forward passes, where equal positions share one, while
        "evaluations" counts each), "seconds" so far."""

def graph_rollout(nets: list[GraphNet], lineup: npt.ArrayLike, first_seed: int = 1,
                  standard_board: bool = False, seed: int = 0, threads: int = 1,
                  batch: int = 8, group: int = 0, half: bool = False,
                  variant: str = "dcog1v1", record: bool = True) -> dict:
    """Plays len(lineup) games of `variant` (2 seats for dcog1v1) to the end in C++
    (selfplay/batch_rollout.h), on `threads` threads with the GIL released, each thread stepping
    `batch` games together (one forward pass per net per round). Seat s of game i is played by
    lineup[i, s]: -2 the greedy bot, -1 the random bot, k >= 0 nets[k] (encode_graph + the net,
    sampling the two-part move distribution); nets[0] is the learner, recorded. Game i is on
    board seed first_seed + i. Forced decisions (one legal move) are played, not recorded.
    Moves are drawn from (seed, i, decision number); games are dealt to threads in groups of
    `group` (0: 4 x batch), so the result depends on batch and group but never on threads.

    Returns a dict. Per recorded learner decision (N rows, game by game, in play order): "x"
    (N, GRAPH_INPUT_SIZE) float32 (float16 with half), "mask" (N, nets[0].mask_size) uint8 (the
    learner's layout), "phase", "type", "arg", "seat" (N,) uint8, "logp" (N,) float32 (log
    P(type, arg) under nets[0]), "value" (N,) float32 (nets[0]'s P(win) for the decider),
    "game", "step" (the seat's recorded decisions before this one), "turn" (N,) int32. Per game:
    "winner" (G,) int32 (-1: the action or turn cap ended it), "capped" (G,) bool, "vp" (G, 2)
    int32 (true final VP), "turns", "actions", "decisions" (learner decisions with a choice),
    "forced" (G,) int32, "final_corner" (G, 54) uint8 (0 empty, else 1 + 2 * seat + city),
    "final_edge" (G, 72) uint8 (0 empty, else 1 + seat). "n_seats": 2. "stats": thread
    seconds encoding, in forward passes and in total, positions and forward calls. ValueError
    for no nets, a lineup that is not a (G >= 1, seats) array of known ids, a net that does not
    read encode_graph's features (sizes, or a feature_version other than 0 and
    GRAPH_FEATURE_VERSION), threads or batch < 1."""


def halving_schedule(m: int, simulations: int) -> list[int]:
    """The Gumbel root's schedule: per simulation, the visits the move simulated next must have."""

def gumbel_root(prior: npt.ArrayLike, visits: npt.ArrayLike, q: npt.ArrayLike, root_value: float,
                c_visit: float = 50.0, c_scale: float = 0.1
                ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """(completed Q, sigma(completed Q)) of a root's moves (search.h)."""

def graph_playouts(net: GraphNet, games: Sequence[Game],
                   first: Sequence[Sequence[tuple[int, int]]], streams: Sequence[int],
                   samples: int, first_sample: int = 0, seed: int = 0,
                   horizons: Sequence[int] = (), to_end: bool = True, simulations: int = 0,
                   early_stop: bool = True, threads: int = 1, batch: int = 64,
                   forward: Callable[[npt.NDArray[np.float16]], tuple] | None = None,
                   max_batch: int = 1024, record: int = 0) -> dict:
    """`samples` playouts of every games[j] (2 players, a player to act) after the moves first[j]
    (legal, no chance between them; may be empty): selfplay/playout.h. `net` plays both seats, its
    top move or with simulations >= 2 a PUCT search per choice (early_stop: GraphPlayer's). Jobs
    of equal streams[j] share deals, dice and draws sample by sample. `forward`, `max_batch` and
    `threads` x `batch` as graph_az_selfplay's.

    Returns float32 "result" (J, samples): 1 if games[j]'s decider won, 0 lost, 0.5 at a cap;
    float32 "value" (J, samples, len(horizons)): the net's P(win) for that seat at the first
    choice whose turn is >= the game's turn + horizon, or the result if the playout ended before;
    int32 "evaluations" (J, samples), positions evaluated; "rows", the forward passes run for them
    (playouts of a thread at equal inputs share one). to_end=False stops at the last horizon.
    With record > 0 also, for the first `record` samples, the net's input where the first horizon was
    read: float16 "input" (J, record, GRAPH_INPUT_SIZE) and uint8 "input_mine" (J, record), 1 if the
    decider there is games[j]'s, 0 if the other seat, 255 if the playout had ended (input 0)."""


def graph_az_selfplay(net: GraphNet, games: int, first_seed: int = 1,
                      standard_board: bool = False, seed: int = 0, threads: int = 1,
                      batch: int = 8, simulations: int = 64, fast_simulations: int = 0,
                      full_fraction: float = 1.0, determinizations: int = 8,
                      c_puct: float = 0.05, root_noise: float = 0.0, root_alpha: float = 0.3,
                      fast_noise: bool = False, temperature: float = 1.0,
                      temperature_turns: int = 0, opponents: str = "network",
                      half: bool = False, variant: str = "dcog1v1", record: bool = True,
                      record_fast: bool = True, values: str = "auto",
                      chance: str = "auto", root: str = "puct", gumbel_m: int = 16,
                      gumbel_scale: float = 1.0, c_visit: float = 50.0, c_scale: float = 0.1,
                      setup_multiplier: int = 1,
                      forward: Callable[[npt.NDArray[np.float16]], tuple] | None = None,
                      max_batch: int = 1024, local_threads: int = 0, local_batch: int = 16,
                      served_min: int = 32, stop_after: float = 0.0) -> dict:
    """Search self-play of `net` in every seat for expert iteration (selfplay/az.h), on
    `threads` threads with the GIL released, each thread searching `batch` games together (the
    positions all its searches wait on evaluated in one forward pass). Game i is on board seed
    first_seed + i. Each decision with a choice is searched (search.h, SO-ISMCTS with value
    leaves; `opponents` "network" or "policy"; `values` and `chance` as GraphPlayer's): a full search of `simulations` with root
    Dirichlet noise (root_noise, root_alpha), or with fast_simulations > 0 and probability
    1 - full_fraction a fast one without noise (playout cap randomization). While the turn is
    below temperature_turns the move is drawn from the root visits ** (1 / temperature), else it
    is the most visited. root="gumbel" uses the Gumbel root (as GraphPlayer's) instead: its
    draws are the exploration (fast searches have none unless fast_noise), and root_noise and
    temperature_turns must be 0. With setup_multiplier > 1 every setup decision gets a full
    search of setup_multiplier x simulations.

    `forward` replaces the net's CPU forward pass: called on this thread with (n,
    GRAPH_INPUT_SIZE) float16 inputs, n <= max(max_batch, batch), it returns (logits (n,
    net.mask_size), win_prob (n,)); the positions of all threads' games that wait are merged
    into each call, so threads x batch should be some hundreds of games for a GPU.
    local_threads more threads then run the net on the CPU, local_batch games each (hybrid);
    once every game has started, a thread left with fewer than served_min games for forward
    runs them on the CPU too.
    stop_after > 0 ends the run after that many seconds, games unfinished (benchmarks). "stats"
    adds "served_positions", "served_forwards", "served_seconds" (inside forward) and
    "served_idle_seconds" (forward's thread waiting for positions).

    A pure function of (net, options, seed, first_seed), up to BLAS rounding.

    Returns a dict. Per searched decision (N rows; with record_fast False only full searches),
    game by game in play order: "x" (N, GRAPH_INPUT_SIZE) float32 (float16 with half), "mask"
    (N, net.mask_size) uint8, "target" (N, net.mask_size) float32 (the root visit distribution
    in the two-part layout: type shares in the type columns, each type's argument shares in its
    section, as expert.visit_target, in the net's layout), "phase", "type", "arg" (the move
    played), "seat", "full" (1: a full search, a policy target) (N,) uint8, "root_value" (N,)
    float32 (the decider's visit-weighted root value), "net_value" (N,) float32 (the net's own
    value of the position), "played_q" (N,) float32 (the completed Q of the move played), and
    (N, net.mask_size) float32 in the target's layout, 0 where illegal: "logits" (the net's log
    P(type) and log P(arg | type)), "q" (the completed Q of every legal move, at its argument's
    entry or, for a type without argument, at the type's) and "improved" (the search's improved
    policy, two-part like "target"); "game", "step" (the seat's rows before
    this one), "turn" (N,) int32. Per game: "winner" (-1: a cap ended it), "capped", "vp" (G, 2),
    "turns", "actions", "searches", "full_searches", "forced" (G,) int32, "simulations",
    "evaluations" (G,) int64. "n_seats", and "stats" as graph_rollout's. ValueError for bad
    options (simulations < 2, fast_simulations 1, full_fraction outside [0, 1], ...)."""
