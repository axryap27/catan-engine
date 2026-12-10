"""Stage 7: imitation (behavior cloning) of the greedy bot, as a warm start for RL.

Everything so far learned from reward alone, and against the greedy bot that signal is almost
absent: a random-ish policy wins ~0% of the time, so almost no game says "this was good".
Behavior cloning sidesteps the problem. The greedy bot is an expert we can ask at any position
what it would do (VecGames.greedy_actions), so we treat that answer as a label and fit the net
by supervised learning:

    loss = -mean log pi(greedy move | position) + value_coef * mean (V(position) - G)^2

The first term is cross-entropy against a one-hot target: classification of the expert's move
(actions.log_prob_entropy scores the two-step type-then-argument distribution). The second
trains the critic on the return G of the seat's real game: the cloned net's value head then
starts out knowing roughly what a position is worth under greedy play, so PPO's first
advantages are meaningful. G is the discounted return (gamma 0.99, like PPO's default) of the
final reward, 1 if the seat won and else 0, via actor_critic.discounted_returns over each
(game, seat) trajectory.

Why a warm start, and the risks
- A cloned policy wins a fair share of games against greedy bots (it IS roughly greedy), so
  even a win-only reward has signal, and RL can improve on the expert instead of searching
  for it from scratch.
- Covariate shift: the data holds only positions greedy reaches. A clone that errs lands in
  positions the expert never showed it, and its mistakes compound over a ~120-move game.
  Training on all four greedy seats of many boards helps coverage; RL against the bots then
  trains on the clone's own states, which is exactly what repairs this.
- Entropy collapse: cloning is trained to be confident (log-loss), so its policy is much
  sharper than a fresh net's. RL needs some exploration: a policy that is nearly deterministic
  gives PPO nothing to compare. Watch entropy, KL and clip fraction early in the fine-tune; a
  smaller lr or an entropy bonus are the usual remedies. The opposite risk also exists: a big
  first PPO step can wipe out the clone before the critic is calibrated.

Dataset (collect; a compressed .npz, N = recorded decisions, G = games). Every decision of
every seat of games played by four greedy bots is a row, in play order within each game, games
one after another:

    obs (N, OBS_SIZE) uint8, mask (N, MASK_SIZE) uint8   what the decider saw, its legal moves
    types, args (N,) uint8                               the greedy bot's move
    phases (N,) uint8                                    the game phase (read from obs)
    game (N,) int32, seat (N,) int8                      row's game (0..G-1) and decider
    game_seed (G,) int64                                 board seed of each game
    won (G, 4) bool, vp (G, 4) uint8                     each seat's outcome (a capped game: no
                                                         winner)
    turns (G,) int32                                     game length

A trajectory is (game, seat): trajectory id game * 4 + seat. Board seeds: collect() uses seeds
from DATA_FIRST_SEED = 10_000_000 up, which never meet the evaluation boards (play_match: 1 ..
games) or the trainers' training boards (1_000_000 + 64 per update). fit() holds out whole
BOARDS (every row of a game together) so the held-out scores measure generalization to unseen
boards, not to unseen moves of seen ones.

DAgger. A clone trained only on greedy's own positions drifts into positions greedy never
visits and has no label there. DAgger (Ross et al. 2011) fixes the mismatch: play the CLONE,
but ask greedy what it would do at every position the clone reaches, add those rows, retrain.
collect(agent=clone) records such rows; merge()/load_dataset(several files) combine datasets.

Weights files (save_weights): torch.save of {"header": {arch, hidden, layers, has_value,
dataset info, ...}, "state_dict": ...}. Trainer(Config(init_from=path)) loads one into a fresh run.
"""

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from catan_rl import actions, actor_critic
from catan_rl.engine import ce
from catan_rl.policy import Agent, PolicyNet

DATA_FIRST_SEED = 10_000_000
FORMAT_VERSION = 1


# ---- collecting -------------------------------------------------------------------------------

def collect(games: int, first_seed: int = DATA_FIRST_SEED, slots: int = 64,
            standard_board: bool = False, agent: Agent | None = None,
            progress: Callable[[str], None] | None = None) -> dict[str, np.ndarray]:
    """Plays `games` complete games with the greedy bot in all four seats on VecGames(slots,
    first_seed) and records every decision (the module docstring has the format). The first
    `games` games to finish are kept (whole games only); each runs on its own board seed >=
    first_seed. Deterministic in the arguments. ValueError if games or slots < 1.

    With an `agent` (DAgger, see the module docstring), the agent plays all four seats and the
    greedy bot only labels: each row's move is what greedy would do in the position the agent
    reached. The positions are then the cloned policy's own, which is where its mistakes lead
    it, and `won`/`vp` are the agent's results."""
    if games < 1 or slots < 1:
        raise ValueError(f"games and slots must be at least 1, got games {games}, slots {slots}")
    env = ce.VecGames(slots, first_seed, standard_board)
    seeds_now = np.array(env.seeds)
    rows: list[list[tuple]] = [[] for _ in range(slots)]  # per slot: this game's decisions
    done_games: list[dict] = []
    start = time.perf_counter()
    while len(done_games) < games:
        obs, mask, decider = env.observe()
        types, args = env.greedy_actions()
        for i in range(slots):
            rows[i].append((obs[i].copy(), mask[i].copy(), types[i], args[i], decider[i]))
        if agent is not None:  # the label stays greedy's; the game goes on with the agent's move
            types, args, _ = agent.act(obs, mask)
        done, winner, vp, turns = env.step(types, args)
        for i in np.flatnonzero(done):
            if len(done_games) < games:
                done_games.append({"seed": int(seeds_now[i]), "rows": rows[i],
                                   "winner": int(winner[i]), "vp": vp[i].copy(),
                                   "turns": int(turns[i])})
            rows[i] = []
        if done.any():
            seeds_now = np.array(env.seeds)
            if progress:
                progress(f"{len(done_games)}/{games} games, {time.perf_counter() - start:.0f} s")
    return _assemble(done_games)


def _assemble(finished: list[dict]) -> dict[str, np.ndarray]:
    counts = [len(g["rows"]) for g in finished]
    n = sum(counts)
    data = {
        "obs": np.empty((n, ce.OBS_SIZE), np.uint8), "mask": np.empty((n, ce.MASK_SIZE), np.uint8),
        "types": np.empty(n, np.uint8), "args": np.empty(n, np.uint8),
        "seat": np.empty(n, np.int8),
        "game": np.repeat(np.arange(len(finished), dtype=np.int32), counts),
    }
    at = 0
    for g in finished:
        for k, (obs, mask, t, a, seat) in enumerate(g["rows"]):
            data["obs"][at + k], data["mask"][at + k] = obs, mask
            data["types"][at + k], data["args"][at + k], data["seat"][at + k] = t, a, seat
        at += len(g["rows"])
    data["phases"] = actions.phase_of_np(data["obs"]).astype(np.uint8)
    data["game_seed"] = np.array([g["seed"] for g in finished], np.int64)
    data["won"] = np.array([[g["winner"] == s for s in range(ce.NUM_PLAYERS)] for g in finished])
    data["vp"] = np.array([g["vp"] for g in finished], np.uint8)
    data["turns"] = np.array([g["turns"] for g in finished], np.int32)
    return data


def merge(datasets: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """One dataset holding all of `datasets` (games renumbered, in order). Datasets should use
    different board seeds (collect's first_seed): fit holds out boards by game, so a board in two
    datasets could be both trained on and held out."""
    out: dict[str, np.ndarray] = {}
    shift = np.cumsum([0] + [len(d["game_seed"]) for d in datasets])
    for key in datasets[0]:
        parts = [d[key] + shift[i] if key == "game" else d[key] for i, d in enumerate(datasets)]
        out[key] = np.concatenate(parts)
    return out


def save_dataset(path: str | Path, data: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, format_version=np.int64(FORMAT_VERSION), **data)


def load_dataset(*paths: str | Path) -> dict[str, np.ndarray]:
    """The arrays of a dataset file (collect's dict); several files are merged. ValueError for
    another format version."""
    loaded = []
    for path in paths:
        with np.load(path) as z:
            data = {k: z[k] for k in z.files}
        version = int(data.pop("format_version", -1))
        if version != FORMAT_VERSION:
            raise ValueError(f"{path}: dataset format version {version}, expected "
                             f"{FORMAT_VERSION}")
        loaded.append(data)
    return loaded[0] if len(loaded) == 1 else merge(loaded)


def returns_of(data: dict[str, np.ndarray], gamma: float = 0.99) -> np.ndarray:
    """(N,) float32 return G of every row: its seat's reward (1 for a win, else 0) arrives
    after the trajectory's last move, discounted by gamma per move
    (actor_critic.discounted_returns, one trajectory per (game, seat))."""
    game = data["game"].astype(np.int64)
    traj = game * ce.NUM_PLAYERS + data["seat"].astype(np.int64)
    trajectories = len(data["game_seed"]) * ce.NUM_PLAYERS
    last = np.full(trajectories, -1, dtype=np.int64)
    np.maximum.at(last, traj, np.arange(len(traj)))  # moves are in play order
    played = last >= 0
    rewards = np.zeros(len(traj), np.float32)
    rewards[last[played]] = data["won"].reshape(-1)[played].astype(np.float32)
    return actor_critic.discounted_returns(rewards, traj, trajectories, gamma)


# ---- fitting ----------------------------------------------------------------------------------

def has_choice(mask: np.ndarray, types: np.ndarray, phases: np.ndarray) -> np.ndarray:
    """(B,) bool: rows where the bot had a real choice (more than one legal type, or more than
    one legal argument of its type). Forced moves are always matched, so scores over the rest are
    the honest ones."""
    many_types = mask[:, :ce.NUM_ACTION_TYPES].sum(1) > 1
    sections = actions._arg_sections_np(types.astype(np.int64), phases.astype(np.int64))
    padded = np.concatenate([mask, np.zeros((len(mask), 1), mask.dtype)], 1)
    cols = actions._SECTION_COLUMNS_NP[sections]
    many_args = np.take_along_axis(padded, cols, 1).sum(1) > 1
    return many_types | many_args


@dataclass
class _Split:
    """Row indices of one side of the split, with tensors for scoring it."""

    rows: np.ndarray
    obs: torch.Tensor
    mask: torch.Tensor
    types: torch.Tensor
    args: torch.Tensor
    phases: torch.Tensor
    returns: torch.Tensor
    choice: np.ndarray
    sections: np.ndarray


def _split(data: dict, rows: np.ndarray, returns: np.ndarray) -> _Split:
    types, phases = data["types"][rows], data["phases"][rows]
    mask = data["mask"][rows]
    return _Split(rows=rows, obs=torch.as_tensor(data["obs"][rows]), mask=torch.as_tensor(mask),
                  types=torch.as_tensor(types.astype(np.int64)),
                  args=torch.as_tensor(data["args"][rows].astype(np.int64)),
                  phases=torch.as_tensor(phases.astype(np.int64)),
                  returns=torch.as_tensor(returns[rows]),
                  choice=has_choice(mask, types, phases),
                  sections=actions._arg_sections_np(types.astype(np.int64),
                                                    phases.astype(np.int64)))


@torch.no_grad()
def score(net: actor_critic.ActorCriticNet, split: _Split, chunk: int = 4096) -> dict:
    """Scores the net on a split: policy_loss (mean -log pi(move) over the rows with a real
    choice), match (share of those rows where the net's most likely move IS the bot's) overall
    and match_<section> per argument section, value_loss and explained_variance (all rows)."""
    n = len(split.rows)
    nll, hit, value = np.empty(n), np.empty(n, bool), np.empty(n, np.float32)
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        logits, v = net.logits_and_value(split.obs[sl]) if hasattr(net, "value_head") \
            else (net(split.obs[sl]), torch.zeros(len(split.types[sl])))
        lp, _ = actions.log_prob_entropy(logits, split.mask[sl], split.phases[sl],
                                         split.types[sl], split.args[sl])
        mt, ma = actions.mode(logits, split.mask[sl], split.phases[sl])
        nll[sl] = -lp.numpy()
        hit[sl] = ((mt == split.types[sl]) & (ma == split.args[sl])).numpy()
        value[sl] = v.numpy()
    choice = split.choice
    out = {"policy_loss": float(nll[choice].mean()) if choice.any() else float("nan"),
           "match": float(hit[choice].mean()) if choice.any() else float("nan")}
    for k, name in enumerate(actions.SECTIONS):
        sel = choice & (split.sections == k)
        if sel.any():
            out[f"match_{name}"] = float(hit[sel].mean())
    returns = split.returns.numpy()
    out["value_loss"] = float(np.mean((value - returns) ** 2))
    out["explained_variance"] = actor_critic.explained_variance(returns, value)
    return out


@dataclass
class FitResult:
    net: actor_critic.ActorCriticNet
    history: list[dict]   # per epoch: epoch, train_*, heldout_* scores, seconds
    best_epoch: int       # the epoch whose weights `net` holds (lowest held-out policy loss)
    header: dict


def fit(data: dict[str, np.ndarray], arch: str = "mlp", hidden: int = 256, layers: int = 2,
        epochs: int = 20, batch: int = 512, lr: float = 1e-3, value_coef: float = 0.5,
        gamma: float = 0.99, holdout: float = 0.1, patience: int = 2, steps_per_epoch: int = 0,
        seed: int = 0, log: Callable[[str], None] | None = print) -> FitResult:
    """Trains a fresh actor-critic net (actor_critic.make_net(arch, hidden, layers), initialized
    under `seed`) on the dataset with Adam: the module docstring's loss, minibatches of `batch`
    rows (steps_per_epoch > 0 caps an epoch's steps; else one pass over the training rows).

    A fraction `holdout` of the BOARDS (whole games, chosen by `seed`) is held out. After each
    epoch the net is scored (`score`) on the held-out rows and on an equally large sample of
    training rows, logged through `log`, and appended to the history. Training stops when the
    held-out policy loss has not improved for `patience` epochs, or after `epochs`; the result's
    net holds the best epoch's weights. ValueError if the split leaves either side empty."""
    games = len(data["game_seed"])
    rng = np.random.default_rng(seed)
    held_games = np.zeros(games, bool)
    held_games[rng.permutation(games)[:max(1, round(games * holdout))]] = True
    if games < 2 or held_games.all():
        raise ValueError("need at least 2 games to hold some out")
    held_rows = np.flatnonzero(held_games[data["game"]])
    train_rows = np.flatnonzero(~held_games[data["game"]])
    returns = returns_of(data, gamma)

    held = _split(data, held_rows, returns)
    sample = np.sort(rng.choice(train_rows, size=min(len(train_rows), len(held_rows)),
                                replace=False))
    train_sample = _split(data, sample, returns)
    obs = torch.as_tensor(data["obs"])
    mask = torch.as_tensor(data["mask"])
    types = torch.as_tensor(data["types"].astype(np.int64))
    args = torch.as_tensor(data["args"].astype(np.int64))
    phases = torch.as_tensor(data["phases"].astype(np.int64))
    target = torch.as_tensor(returns)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = actor_critic.make_net(arch, hidden, layers)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    header = {"arch": arch, "hidden": hidden, "layers": layers, "has_value": True,
              "gamma": gamma, "value_coef": value_coef, "seed": seed, "games": games,
              "rows": len(returns), "train_games": int((~held_games).sum()),
              "data_first_seed": int(data["game_seed"].min()), "format_version": FORMAT_VERSION}
    if log:
        log(f"{arch} hidden {hidden} layers {layers}: {sum(p.numel() for p in net.parameters()):,d}"
            f" weights; {len(train_rows):,d} train rows ({header['train_games']} boards), "
            f"{len(held_rows):,d} held-out rows ({int(held_games.sum())} boards)")

    history: list[dict] = []
    best, best_epoch, best_state = math.inf, 0, None
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        order = rng.permutation(train_rows)
        if steps_per_epoch:
            order = order[:steps_per_epoch * batch]
        net.train()
        for s in range(0, len(order), batch):
            idx = torch.as_tensor(np.sort(order[s:s + batch]))
            logits, value = net.logits_and_value(obs[idx])
            lp, _ = actions.log_prob_entropy(logits, mask[idx], phases[idx], types[idx], args[idx])
            loss = -lp.mean() + value_coef * ((value - target[idx]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        net.eval()
        row = {"epoch": epoch, "seconds": time.perf_counter() - start}
        row.update({f"train_{k}": v for k, v in score(net, train_sample).items()})
        row.update({f"heldout_{k}": v for k, v in score(net, held).items()})
        history.append(row)
        if log:
            log(format_epoch(row))
        if row["heldout_policy_loss"] < best:
            best, best_epoch = row["heldout_policy_loss"], epoch
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= patience:
            if log:
                log(f"held-out loss has not improved for {patience} epochs: stopping, "
                    f"best epoch {best_epoch}")
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    header["best_epoch"] = best_epoch
    return FitResult(net, history, best_epoch, header)


def format_epoch(row: dict) -> str:
    """One epoch's line: losses, matches overall and by section, explained variance."""
    sections = " ".join(f"{k[len('heldout_match_'):]} {100 * v:.0f}%" for k, v in row.items()
                        if k.startswith("heldout_match_"))
    return (f"epoch {row['epoch']:>2}  policy loss train {row['train_policy_loss']:.3f} "
            f"held-out {row['heldout_policy_loss']:.3f}  match train "
            f"{100 * row['train_match']:.1f}% held-out {100 * row['heldout_match']:.1f}%  "
            f"[{sections}]  value expl. var. {row['heldout_explained_variance']:.2f}  "
            f"{row['seconds']:.0f} s")


# ---- weights files ----------------------------------------------------------------------------

def save_weights(path: str | Path, net: PolicyNet, header: dict) -> None:
    """Writes {"header", "state_dict"} (the module docstring). The header must name arch, hidden
    and layers; has_value is set from the net."""
    header = {**header, "has_value": hasattr(net, "value_head")}
    for key in ("arch", "hidden", "layers"):
        if key not in header:
            raise ValueError(f"header lacks {key!r}")
    torch.save({"header": header, "state_dict": net.state_dict()}, path)


def read_weights(path: str | Path) -> dict:
    """The {"header", "state_dict"} of a weights file; ValueError if it is missing or not one."""
    try:
        blob = torch.load(path, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        raise ValueError(f"init_from: no weights file at {path}") from None
    except Exception as e:
        raise ValueError(f"init_from: {path} is not a weights file ({e})") from e
    if not (isinstance(blob, dict) and {"header", "state_dict"} <= set(blob)):
        raise ValueError(f"init_from: {path} is not a weights file from imitate.py fit")
    return blob


def load_weights(net: PolicyNet, path: str | Path, arch: str, hidden: int, layers: int) -> dict:
    """Loads a weights file into `net`, which was built for (arch, hidden, layers); returns the
    header. ValueError, naming both sides, if the file's arch, hidden or layers differ. A net
    without a critic ignores the file's value_head.* weights; a net with one needs a file that
    has them."""
    blob = read_weights(path)
    header = blob["header"]
    want = {"arch": arch, "hidden": hidden, "layers": layers}
    bad = [f"{k}: file {header.get(k)!r}, run {v!r}" for k, v in want.items()
           if header.get(k) != v]
    if bad:
        raise ValueError(f"init_from {path} does not match the run ({'; '.join(bad)})")
    state = dict(blob["state_dict"])
    if not hasattr(net, "value_head"):
        state = {k: v for k, v in state.items() if not k.startswith("value_head.")}
    elif not any(k.startswith("value_head.") for k in state):
        raise ValueError(f"init_from {path} has no value head, but this algorithm needs a critic")
    net.load_state_dict(state)  # strict
    return header


def describe(header: dict) -> str:
    return json.dumps(header, sort_keys=True)
