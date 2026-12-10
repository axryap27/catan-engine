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

Online mode (fit_online). The file-based fit reuses a fixed dataset, so a big net overfits it
(held-out loss turns up after a few epochs) and RAM caps the dataset. fit_online instead plays
fresh greedy games while it trains (GameStream: VecGames with all four seats greedy, every
decision recorded exactly as collect does), keeps the newest decisions in a ring-buffer replay
(ReplayBuffer, to decorrelate the rows of a game) and samples minibatches from it, so a row is
seen about `batch * steps_per_cycle / rows_per_cycle` times and then falls out: no dataset, no
reuse overfitting, as many steps as you like. Board seeds, three ranges besides the evaluation
boards (1 ..) and the trainers' (1_000_000 + 64 per update), all disjoint:

    DATA_FIRST_SEED    10_000_000 ..   collect() and the file-based datasets
    ONLINE_FIRST_SEED  20_000_000 ..   fit_online's training stream (stays below 30_000_000)
    HELDOUT_FIRST_SEED 30_000_000 ..   fit_online's fixed held-out boards (300 by default),
                                       collected once, greedy only; early stopping and every
                                       reported score read them. fit_online raises if a
                                       training board ever lands among them.

Optional DAgger mixing (`dagger` = share of seats): each new game's seats are, independently, the
current clone (sampling, on CPU, refreshed every `agent_sync` cycles) with probability `dagger`,
else greedy; every decision is still labeled with greedy's move, so the clone's own mistakes
produce positions with greedy's answer. It starts at step `dagger_start`, once the clone plays
sanely. `device` ("cpu", "mps", "cuda") runs the network's forward and backward there; game
generation stays on the CPU. Scores are read only every `eval_every` steps (no per-step sync).

The value head's target is each row's discounted win return, noisy by nature (one win/lose bit per
game). The online stream gives it millions of games to average over, `value_coef` weights it
against the policy loss, and `value_lr_mult` scales the head's own learning rate; the held-out
explained variance is reported at every evaluation.

Weights files (save_weights): torch.save of {"header": {arch, hidden, layers, has_value,
dataset info, ...}, "state_dict": ...}. Trainer(Config(init_from=path)) loads one (or a trainer checkpoint, or a run
directory) into a fresh run.
"""

import dataclasses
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
ONLINE_FIRST_SEED = 20_000_000
HELDOUT_FIRST_SEED = 30_000_000
FORMAT_VERSION = 1


# ---- collecting -------------------------------------------------------------------------------

class GameStream:
    """Plays games on VecGames(slots, first_seed) and hands out finished games, whole, in the order
    they finish. All four seats are greedy or, with an `agent` (DAgger), each game's seats are
    independently played by the agent (sampling) with probability `dagger` (settable any time);
    either way every row is labeled with greedy's move for the position reached. Deterministic in
    its arguments (the seat draws use `seed`, the agent its own generator)."""

    def __init__(self, first_seed: int, slots: int = 64, standard_board: bool = False,
                 agent: Agent | None = None, dagger: float = 1.0, seed: int = 0):
        if slots < 1:
            raise ValueError(f"slots must be at least 1, got {slots}")
        self.env = ce.VecGames(slots, first_seed, standard_board)
        self.slots, self.agent, self.dagger = slots, agent, dagger
        self.rng = np.random.default_rng(seed)
        self.seeds_now = np.array(self.env.seeds)
        self.rows: list[list[tuple]] = [[] for _ in range(slots)]
        self.clone_seats = np.zeros((slots, ce.NUM_PLAYERS), bool)
        self.pending: list[dict] = []
        self._draw_seats(np.arange(slots))

    def _draw_seats(self, slots: np.ndarray) -> None:
        for i in slots:
            if self.agent is None or self.dagger <= 0:
                self.clone_seats[i] = False
            elif self.dagger >= 1:
                self.clone_seats[i] = True
            else:
                self.clone_seats[i] = self.rng.random(ce.NUM_PLAYERS) < self.dagger

    def _step(self) -> None:
        env = self.env
        obs, mask, decider = env.observe()
        types, args = env.greedy_actions()
        for i in range(self.slots):
            self.rows[i].append((obs[i].copy(), mask[i].copy(), types[i], args[i], decider[i]))
        if self.agent is not None and self.dagger > 0:
            own = np.flatnonzero(self.clone_seats[np.arange(self.slots), decider])
            if len(own):  # the label stays greedy's; the game goes on with the agent's move
                t, a, _ = self.agent.act(obs[own], mask[own])
                types, args = np.array(types), np.array(args)
                types[own], args[own] = t, a
        done, winner, vp, turns = env.step(types, args)
        for i in np.flatnonzero(done):
            self.pending.append({"seed": int(self.seeds_now[i]), "rows": self.rows[i],
                                 "winner": int(winner[i]), "vp": vp[i].copy(),
                                 "turns": int(turns[i])})
            self.rows[i] = []
        if done.any():
            self.seeds_now = np.array(env.seeds)
            self._draw_seats(np.flatnonzero(done))

    def next(self, games: int, progress: Callable[[str], None] | None = None
             ) -> dict[str, np.ndarray]:
        """The next `games` finished games as a dataset dict (the module docstring's format,
        game ids 0 .. games - 1). ValueError if games < 1."""
        if games < 1:
            raise ValueError(f"games must be at least 1, got {games}")
        start = time.perf_counter()
        while len(self.pending) < games:
            self._step()
            if progress and self.pending:
                progress(f"{len(self.pending)}/{games} games, "
                         f"{time.perf_counter() - start:.0f} s")
        out, self.pending = self.pending[:games], self.pending[games:]
        return _assemble(out)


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
    return GameStream(first_seed, slots, standard_board, agent).next(games, progress)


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
def score(net: actor_critic.ActorCriticNet, split: _Split, chunk: int = 4096,
          device: str | torch.device = "cpu") -> dict:
    """Scores the net on a split: policy_loss (mean -log pi(move) over the rows with a real
    choice), match (share of those rows where the net's most likely move IS the bot's) overall
    and match_<section> per argument section, value_loss and explained_variance (all rows).
    `device` is where the net lives."""
    n = len(split.rows)
    nll, hit, value = np.empty(n), np.empty(n, bool), np.empty(n, np.float32)
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        o = split.obs[sl].to(device)
        logits, v = net.logits_and_value(o) if hasattr(net, "value_head") \
            else (net(o), torch.zeros(len(split.types[sl])))
        logits, v = logits.float().cpu(), v.float().cpu()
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


# ---- online fitting ---------------------------------------------------------------------------

_BUFFER_FIELDS = (("obs", ce.OBS_SIZE, np.uint8), ("mask", ce.MASK_SIZE, np.uint8),
                  ("types", None, np.uint8), ("args", None, np.uint8),
                  ("phases", None, np.uint8), ("returns", None, np.float32))


class ReplayBuffer:
    """A ring buffer of the newest `capacity` decisions (obs, mask, the greedy move, phase, return);
    sample() draws rows uniformly with replacement."""

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError(f"capacity must be at least 1, got {capacity}")
        self.capacity, self.size, self.at = capacity, 0, 0
        self.store = {k: np.empty((capacity,) if w is None else (capacity, w), dt)
                      for k, w, dt in _BUFFER_FIELDS}

    def add(self, data: dict[str, np.ndarray], returns: np.ndarray) -> None:
        rows = {**{k: data[k] for k in ("obs", "mask", "types", "args", "phases")},
                "returns": returns}
        n = len(returns)
        if n > self.capacity:  # only the newest rows fit
            rows = {k: v[-self.capacity:] for k, v in rows.items()}
            n = self.capacity
        first = min(n, self.capacity - self.at)
        for k, v in rows.items():
            self.store[k][self.at:self.at + first] = v[:first]
            self.store[k][:n - first] = v[first:]
        self.at = (self.at + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
        idx = rng.integers(0, self.size, n)
        return {k: v[idx] for k, v in self.store.items()}


def _to_device(batch: dict[str, np.ndarray], device) -> dict[str, torch.Tensor]:
    out = {k: torch.as_tensor(v).to(device) for k, v in batch.items()}
    for k in ("types", "args", "phases"):
        out[k] = out[k].long()
    return out


def fit_online(arch: str = "tiles", hidden: int = 256, layers: int = 2, steps: int = 20000,
               batch: int = 2048, lr: float = 1e-3, lr_final: float = 0.05,
               value_coef: float = 0.5, value_lr_mult: float = 1.0, gamma: float = 0.99,
               eval_every: int = 500, patience: int = 10, games_per_cycle: int = 16,
               steps_per_cycle: int = 2, buffer_rows: int = 100_000, dagger: float = 0.0,
               dagger_start: int = 2000, agent_sync: int = 25, heldout_games: int = 300,
               first_seed: int = ONLINE_FIRST_SEED, slots: int = 64, device: str = "cpu",
               seed: int = 0, log: Callable[[str], None] | None = print,
               on_best: Callable[[actor_critic.ActorCriticNet, dict], None] | None = None
               ) -> FitResult:
    """Trains a fresh actor-critic net on greedy games generated while it trains (the module
    docstring's "Online mode"), with the same loss as fit.

    One cycle: GameStream plays `games_per_cycle` more games into the replay buffer
    (`buffer_rows` decisions, filled to half before the first step), then `steps_per_cycle` Adam
    steps on minibatches of `batch` rows from it. The learning rate decays by a cosine from `lr`
    to lr * lr_final over `steps`; the critic head's rate is value_lr_mult times that.

    Every `eval_every` steps the net is scored on the fixed held-out boards (greedy games on
    seeds HELDOUT_FIRST_SEED .., `heldout_games` of them, independent of `seed`), logged and
    appended to the history (rows: step, games, rows, seconds, train_policy_loss: the mean over
    the interval, heldout_* scores). Training stops when the held-out policy loss has not
    improved for `patience` evaluations, or after `steps`; the result's net (on the CPU) holds the
    best evaluation's weights, and its FitResult.best_epoch is that step. `on_best(net, header)`
    is called at every new best (to save it). Deterministic on the CPU for fixed arguments.
    ValueError for bad sizes; RuntimeError if a training board is a held-out one."""
    if min(steps, batch, eval_every, games_per_cycle, steps_per_cycle, slots) < 1:
        raise ValueError("steps, batch, eval_every, games_per_cycle, steps_per_cycle and slots "
                         "must be at least 1")
    if not 0 <= dagger <= 1:
        raise ValueError(f"dagger must be in [0, 1], got {dagger}")
    held_data = collect(heldout_games, HELDOUT_FIRST_SEED, slots)
    held_seeds = set(held_data["game_seed"].tolist())
    held = _split(held_data, np.arange(len(held_data["types"])), returns_of(held_data, gamma))
    dev = torch.device(device)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = actor_critic.make_net(arch, hidden, layers)
    net.to(dev)
    body = [p for n, p in net.named_parameters() if not n.startswith("value_head.")]
    optimizer = torch.optim.Adam([
        {"params": body, "scale": 1.0},
        {"params": list(net.value_head.parameters()), "scale": value_lr_mult}], lr=lr)
    clone = None  # a CPU copy of the net that plays DAgger seats
    stream = GameStream(first_seed, slots, agent=None, dagger=dagger, seed=seed + 1)
    if dagger > 0:
        clone = actor_critic.make_net(arch, hidden, layers)
        stream.agent = Agent(clone, generator=torch.Generator().manual_seed(seed + 2))
        stream.dagger = 0.0  # until dagger_start
    buffer = ReplayBuffer(buffer_rows)
    rng = np.random.default_rng(seed)
    header = {"arch": arch, "hidden": hidden, "layers": layers, "has_value": True,
              "gamma": gamma, "value_coef": value_coef, "value_lr_mult": value_lr_mult,
              "seed": seed, "online": True, "steps": steps, "batch": batch, "lr": lr,
              "lr_final": lr_final, "dagger": dagger, "dagger_start": dagger_start,
              "games_per_cycle": games_per_cycle, "steps_per_cycle": steps_per_cycle,
              "buffer_rows": buffer_rows, "heldout_games": heldout_games,
              "heldout_first_seed": HELDOUT_FIRST_SEED, "data_first_seed": first_seed,
              "format_version": FORMAT_VERSION}
    games = rows_seen = 0

    def generate() -> None:
        nonlocal games, rows_seen
        data = stream.next(games_per_cycle)
        if held_seeds & set(data["game_seed"].tolist()):
            raise RuntimeError("a training board is in the held-out set")
        buffer.add(data, returns_of(data, gamma))
        games += games_per_cycle
        rows_seen += len(data["types"])

    if log:
        log(f"{arch} hidden {hidden} layers {layers}: {sum(p.numel() for p in net.parameters()):,d}"
            f" weights on {device}; {len(held_data['types']):,d} held-out rows "
            f"({heldout_games} boards); batch {batch}, {steps_per_cycle} steps per "
            f"{games_per_cycle} games, buffer {buffer_rows:,d}, dagger {dagger}")
    while buffer.size < max(1, buffer_rows // 2):
        generate()

    history: list[dict] = []
    best, best_step, best_state, stale = math.inf, 0, None, 0
    pl_sum = torch.zeros((), device=dev)
    interval_start, interval_steps = time.perf_counter(), 0
    step, cycle = 0, 0
    while step < steps:
        if cycle:
            if clone is not None and step >= dagger_start:
                if stream.dagger != dagger or cycle % agent_sync == 0:
                    clone.load_state_dict({k: v.cpu() for k, v in net.state_dict().items()})
                stream.dagger = dagger
            generate()
        cycle += 1
        net.train()
        for _ in range(steps_per_cycle):
            frac = step / steps
            scale = lr_final + (1 - lr_final) * 0.5 * (1 + math.cos(math.pi * frac))
            for group in optimizer.param_groups:
                group["lr"] = lr * scale * group["scale"]
            b = _to_device(buffer.sample(rng, batch), dev)
            logits, value = net.logits_and_value(b["obs"])
            lp, _ = actions.log_prob_entropy(logits, b["mask"], b["phases"], b["types"],
                                             b["args"])
            policy = -lp.mean()
            loss = policy + value_coef * ((value - b["returns"]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            pl_sum += policy.detach()
            step += 1
            interval_steps += 1
            if step % eval_every == 0 or step == steps:
                net.eval()
                row = {"step": step, "games": games, "rows": rows_seen,
                       "seconds": time.perf_counter() - interval_start,
                       "train_policy_loss": float(pl_sum) / interval_steps}
                row.update({f"heldout_{k}": v for k, v in score(net, held, device=dev).items()})
                history.append(row)
                if log:
                    log(format_step(row))
                pl_sum.zero_()
                interval_steps = 0
                if dev.type == "mps":  # drop cached buffers (the held-out chunks' sizes differ)
                    torch.mps.empty_cache()
                net.train()
                if row["heldout_policy_loss"] < best:
                    best, best_step, stale = row["heldout_policy_loss"], step, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    if on_best:
                        snap = actor_critic.make_net(arch, hidden, layers)
                        snap.load_state_dict(best_state)
                        on_best(snap, {**header, "best_step": step, "games_played": games})
                else:
                    stale += 1
                interval_start = time.perf_counter()
                if stale >= patience:
                    if log:
                        log(f"held-out loss has not improved for {patience} evaluations: "
                            f"stopping, best step {best_step}")
                    step = steps
                    break
    net.cpu()
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    header.update(best_step=best_step, games_played=games)
    return FitResult(net, history, best_step, header)


def format_step(row: dict) -> str:
    """One online evaluation's line: the step, losses, matches overall and by section, explained
    variance."""
    sections = " ".join(f"{k[len('heldout_match_'):]} {100 * v:.0f}%" for k, v in row.items()
                        if k.startswith("heldout_match_"))
    return (f"step {row['step']:>6}  games {row['games']:>6}  policy loss train "
            f"{row['train_policy_loss']:.3f} held-out {row['heldout_policy_loss']:.3f}  match "
            f"{100 * row['heldout_match']:.1f}%  [{sections}]  value expl. var. "
            f"{row['heldout_explained_variance']:.2f}  {row['seconds']:.0f} s")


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
    """The {"header", "state_dict"} of a weight source: a weights file from imitate.py fit, a
    trainer checkpoint.pt, or a run directory (its checkpoint.pt). From a checkpoint only the
    network is taken (no optimizer, update count, generators or pool); its header is the config's
    arch, hidden and layers plus kind "checkpoint", the algorithm and update, and has_value (False
    for a REINFORCE checkpoint, which has no critic). ValueError if it is none of these."""
    path = Path(path)
    if path.is_dir():
        if not (path / "checkpoint.pt").exists():
            raise ValueError(f"init_from: {path} has no checkpoint.pt")
        path = path / "checkpoint.pt"
    try:
        blob = torch.load(path, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        raise ValueError(f"init_from: no weights file at {path}") from None
    except Exception as e:
        raise ValueError(f"init_from: {path} is not a weights file ({e})") from e
    if isinstance(blob, dict) and {"header", "state_dict"} <= set(blob):
        return blob
    if isinstance(blob, dict) and {"config", "net", "update"} <= set(blob):
        config = blob["config"]
        config = config if isinstance(config, dict) else dataclasses.asdict(config)
        algorithm = blob.get("algorithm", "reinforce")
        header = {"arch": config.get("arch", "mlp"), "hidden": config["hidden"],
                  "layers": config["layers"], "kind": "checkpoint", "algorithm": algorithm,
                  "update": int(blob["update"]),
                  "has_value": any(k.startswith("value_head.") for k in blob["net"])}
        return {"header": header, "state_dict": blob["net"]}
    raise ValueError(f"init_from: {path} is not a weights file from imitate.py fit, a trainer "
                     "checkpoint or a run directory")


def load_weights(net: PolicyNet, path: str | Path, arch: str, hidden: int, layers: int) -> dict:
    """Loads a weights file into `net`, which was built for (arch, hidden, layers); returns the
    header. ValueError, naming both sides, if the file's arch, hidden or layers differ. A net
    without a critic ignores the file's value_head.* weights; a net with one needs a file that
    has them (so a REINFORCE checkpoint can start REINFORCE runs, and actor-critic runs of any
    kind can start REINFORCE ones, but a REINFORCE checkpoint cannot start a critic run: it is
    refused, not given a fresh value head)."""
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
