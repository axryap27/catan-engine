"""Expert iteration: distilling search into the network (AlphaZero-style).

Search (search/, ISMCTS with the network's priors and value head) beats the network that guides
it by about 5-8 points against 3 greedy bots. Expert iteration tries to move that gain into the
network itself, so the raw net plays like search and the next search starts from a better net:

    repeat:
        generate   search guided by the current net plays games against 3 greedy bots, in C++
                   (ce.expert_games, selfplay/expert.h); every searched decision of the
                   searcher records its observation, legal mask, and the search's root visit
                   distribution in the network's move space; each game records the outcome
        train      the policy by cross-entropy to the visit distributions, the value head by
                   squared error to the outcome, over a replay buffer of the last few
                   iterations' data
        (evaluate  the raw net and search with it, apart from this module)

The policy target. The network's move distribution has two parts (actions.py): a type, then
that type's argument. The visit distribution is stored in the same shape (ce.expert_games'
"target", one MASK_SIZE row per decision): pi(t) in the type columns, pi(a | t) in t's argument
section. The cross-entropy of the joint move distribution splits along the same lines,

    -sum_(t,a) pi(t, a) log P(t, a) = -sum_t pi(t) log P(t) - sum_t pi(t) sum_a pi(a|t) log P(a|t)

which is policy_loss. Its minimum over P is the target's entropy, so policy_loss minus that
entropy is KL(pi || P) >= 0, the number reported.

The value target is the outcome the PPO critic was trained toward, with its discount: gamma^k
for the winner (k = the searcher's moves after this one, forced moves counted, as the trainer's
returns count them) and 0 otherwise. Keeping the same scale matters: search's exploration
constant (c = 0.05) is tuned to the value head's numbers. Config.value_mix > 0 mixes in the
search's root value (training_value_targets); held-out scores always compare with the outcome.

Boards. Iteration k generates on board seeds data_seed(k) = DATA_FIRST_SEED + k * SEED_BLOCK
onward; every one is at least 1,000,000, so generation never meets the evaluation boards (1 ..)
or catan_match's. generate() refuses lower seeds.

Run directory (run()):

    config.json                 the Config
    iter01/data.npz             iteration 1's games, generated with the starting net
    iter01/checkpoint.pt        the net after iteration 1's training (a trainer-style checkpoint:
                                evaluate.py and --init-from read it), with the optimizer
    iter01/weights.bin          that net exported for C++ (catan_match net: / search:)
    iter01/metrics.json         generation and training statistics
    checkpoint.pt               a copy of the latest iteration's checkpoint
    weights0.bin                the starting net, exported

Resuming: run() continues after the last iteration with a checkpoint; an iteration whose data is
already on disk is not generated again. Generation is deterministic (the same net, config and
iteration give the same data for any thread count), and training draws its minibatches from a
generator seeded by (seed, iteration), so a resumed run on the CPU repeats the uninterrupted one.
"""

import dataclasses
import json
import math
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from catan_rl import actions, actor_critic, export, imitation, trainer
from catan_rl.engine import ce

DATA_FIRST_SEED = 40_000_000  # iteration k's boards: DATA_FIRST_SEED + k * SEED_BLOCK ..
SEED_BLOCK = 1_000_000
MIN_TRAIN_SEED = 1_000_000    # every board below is an evaluation board
ALGORITHM = "expert"
OPPONENTS = ("net", "policy", "greedy")


def data_seed(iteration: int) -> int:
    """First board seed of iteration `iteration`'s games."""
    return DATA_FIRST_SEED + iteration * SEED_BLOCK


# ---- data -------------------------------------------------------------------------------------


def value_targets(data: dict[str, np.ndarray], gamma: float) -> np.ndarray:
    """(M,) float32: gamma^(decisions - 1 - index) if the row's searcher won its game, else 0
    (a game the turn cap ended has no winner)."""
    g = data["game"]
    won = data["winner"][g].astype(np.int64) == data["seat"][g]
    remaining = data["decisions"][g] - 1 - data["index"]
    return np.where(won, np.power(gamma, remaining, dtype=np.float64), 0.0).astype(np.float32)


def training_value_targets(data: dict[str, np.ndarray], config: "Config") -> np.ndarray:
    """(M,) float32: what the value head is trained toward, (1 - value_mix) * the outcome target
    (value_targets) + value_mix * the search's root value for the searcher (the mean value its
    simulations backed up: less noisy than one game's result, but only as right as the value
    head and search behind it)."""
    out = value_targets(data, config.gamma)
    if config.value_mix > 0:
        out = ((1 - config.value_mix) * out + config.value_mix * data["root_value"])
    return out.astype(np.float32)


def generate(net: torch.nn.Module, games: int, first_seed: int, seed: int = 0, threads: int = 1,
             simulations: int = 32, determinizations: int = 8, c_puct: float = 0.05,
             temperature: float = 0.0, opponents: str = "net") -> dict[str, np.ndarray]:
    """Plays `games` expert games (ce.expert_games) with a C++ copy of `net`, searcher in seat
    i % 4 of game i on board first_seed + i. Returns ce.expert_games' arrays plus "phases" (M,)
    (read from obs), "first_seed" and "seconds". ValueError if any board would be an evaluation
    board (first_seed < MIN_TRAIN_SEED)."""
    if first_seed < MIN_TRAIN_SEED:
        raise ValueError(f"first_seed {first_seed} is below {MIN_TRAIN_SEED}: those are the "
                         "evaluation boards")
    start = time.perf_counter()
    out = ce.expert_games(export.to_cpp(net), games, first_seed=first_seed, seed=seed,
                          threads=threads, simulations=simulations,
                          determinizations=determinizations, c_puct=c_puct,
                          temperature=temperature, opponents=opponents)
    out = dict(out)
    out["phases"] = actions.phase_of_np(out["obs"]).astype(np.uint8)
    out["first_seed"] = np.int64(first_seed)
    out["seconds"] = np.float64(time.perf_counter() - start)
    return out


def save_data(path: str | Path, data: dict[str, np.ndarray]) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **data)
    os.replace(tmp, path)


def load_data(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


# ---- the loss ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Losses:
    total: torch.Tensor   # policy + value_coef * value: backward() this
    policy: torch.Tensor  # mean cross-entropy to the visit targets
    kl: torch.Tensor      # mean KL(target || net): policy minus the targets' entropy
    value: torch.Tensor   # mean squared error of the value head


def _section_rows(x: torch.Tensor, pad: float) -> torch.Tensor:
    """(B, MASK_SIZE) -> (B, 7, MAX_SECTION): each argument section's columns (section ids 1..7,
    actions.SECTIONS), padded with `pad`."""
    columns = actions._tables(x.device)[1][1:]  # (7, 72), padding -> column MASK_SIZE
    padded = torch.cat([x, x.new_full((x.shape[0], 1), pad)], dim=1)
    return padded[:, columns]


def policy_cross_entropy(logits: torch.Tensor, mask: torch.Tensor, phases: torch.Tensor,
                         target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(cross-entropy, target entropy), both (B,): the two-part cross-entropy of the module
    docstring, with gradient to `logits`. target (B, MASK_SIZE) is ce.expert_games' layout: pi(t)
    in the type columns, pi(a | t) in t's argument section (phase-dependent, as
    actions.arg_sections). Entries where the target is 0 contribute nothing, so illegal moves
    (which a target never holds) never make it infinite."""
    target = target.float()
    masked = actions.masked_logits(logits, mask)
    type_logp = F.log_softmax(masked[:, :actions.NUM_TYPES], dim=-1)
    type_t = target[:, :actions.NUM_TYPES]
    type_ce = -torch.where(type_t > 0, type_t * type_logp, 0.0).sum(dim=-1)

    section_logp = F.log_softmax(_section_rows(masked, actions.NEG), dim=-1)  # (B, 7, 72)
    section_t = _section_rows(target, 0.0)
    section_ce = -torch.where(section_t > 0, section_t * section_logp, 0.0).sum(dim=-1)  # (B,7)
    section_ce = F.pad(section_ce, (1, 0))  # section 0 ("none"): no argument, 0
    all_types = torch.arange(actions.NUM_TYPES, device=logits.device).expand(len(logits), -1)
    type_sections = actions.arg_sections(all_types, phases[:, None])  # (B, 13)
    arg_ce = (type_t * section_ce.gather(1, type_sections)).sum(dim=-1)

    def plogp(p: torch.Tensor) -> torch.Tensor:
        return torch.where(p > 0, p * torch.log(p.clamp_min(1e-30)), 0.0)

    section_h = F.pad(-plogp(section_t).sum(dim=-1), (1, 0))
    entropy = -plogp(type_t).sum(dim=-1) + (type_t * section_h.gather(1, type_sections)).sum(-1)
    return type_ce + arg_ce, entropy


def expert_loss(logits: torch.Tensor, value: torch.Tensor, mask: torch.Tensor,
                phases: torch.Tensor, target: torch.Tensor, value_target: torch.Tensor,
                value_coef: float) -> Losses:
    """The training loss on a batch: mean policy cross-entropy + value_coef * mean squared value
    error."""
    ce_, entropy = policy_cross_entropy(logits, mask, phases, target)
    policy = ce_.mean()
    value_loss = ((value - value_target) ** 2).mean()
    return Losses(total=policy + value_coef * value_loss, policy=policy,
                  kl=(ce_ - entropy).mean(), value=value_loss)


# ---- training ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    init_from: str = ""            # run dir, checkpoint.pt or weights file: the starting net
    iterations: int = 3
    games: int = 3000              # generated per iteration
    simulations: int = 128
    determinizations: int = 8
    c_puct: float = 0.05
    temperature: float = 0.0       # the searcher's play; the target is the visits regardless
    opponents: str = "net"         # search's opponent model (search.h)
    gen_threads: int = 8
    buffer: int = 3                # iterations of data trained on (the newest)
    epochs: float = 2.0            # passes over the buffer per iteration
    batch: int = 1024
    lr: float = 1e-4
    max_grad_norm: float = 1.0
    value_coef: float = 0.5
    gamma: float = 0.99            # the PPO critic's discount (keeps search's c calibrated)
    value_mix: float = 0.0         # value trained toward (1 - mix) * outcome + mix * root value
    heldout_games: int = 100       # the newest iteration's last games: scored, not trained on
    seed: int = 0

    def check(self) -> None:
        def need(ok: bool, what: str) -> None:
            if not ok:
                raise ValueError(f"config: {what}")
        need(bool(self.init_from), "init_from is required")
        need(self.iterations >= 1, "iterations must be at least 1")
        need(self.games >= 2, "games must be at least 2")
        need(self.simulations >= 2, "simulations must be at least 2")
        need(self.determinizations >= 1, "determinizations must be at least 1")
        need(self.c_puct >= 0 and self.temperature >= 0, "c_puct and temperature must be >= 0")
        need(self.opponents in OPPONENTS, f"opponents must be one of {OPPONENTS}")
        need(self.gen_threads >= 1, "gen_threads must be at least 1")
        need(self.buffer >= 1, "buffer must be at least 1")
        need(self.epochs > 0 and self.batch >= 1 and self.lr > 0, "epochs, batch, lr > 0")
        need(0 < self.gamma <= 1, "gamma must be in (0, 1]")
        need(0 <= self.value_mix <= 1, "value_mix must be in [0, 1]")
        need(0 <= self.heldout_games < self.games, "heldout_games must be in [0, games)")


def _split(data: dict[str, np.ndarray], heldout_games: int) -> tuple[np.ndarray, np.ndarray]:
    """(train rows, held-out rows): the held-out rows are those of the last heldout_games
    games (whole games, so the held-out positions come from boards never trained on)."""
    games = len(data["winner"])
    held = data["game"] >= games - heldout_games
    rows = np.arange(len(data["game"]))
    return rows[~held], rows[held]


def _batch(data: dict[str, np.ndarray], rows: np.ndarray, values: np.ndarray,
           device: torch.device) -> dict[str, torch.Tensor]:
    return {"obs": torch.as_tensor(data["obs"][rows]).to(device),
            "mask": torch.as_tensor(data["mask"][rows]).to(device),
            "phases": torch.as_tensor(data["phases"][rows].astype(np.int64)).to(device),
            "target": torch.as_tensor(data["target"][rows]).to(device),
            "value": torch.as_tensor(values[rows]).to(device),
            "types": torch.as_tensor(data["types"][rows]).to(device),
            "args": torch.as_tensor(data["args"][rows]).to(device)}


def score(net: torch.nn.Module, data: dict[str, np.ndarray], rows: np.ndarray,
          values: np.ndarray, value_coef: float, device: torch.device,
          chunk: int = 4096) -> dict[str, float]:
    """Means over `rows`, without gradient: policy (cross-entropy), kl, value (MSE), and
    "agree": how often the net's top move (actions.mode) is the move search played."""
    sums = dict.fromkeys(("policy", "kl", "value", "agree"), 0.0)
    if len(rows) == 0:
        return {k: float("nan") for k in sums}
    was_training = net.training
    net.eval()
    with torch.no_grad():
        for at in range(0, len(rows), chunk):
            b = _batch(data, rows[at:at + chunk], values, device)
            logits, value = net.logits_and_value(b["obs"])
            losses = expert_loss(logits, value, b["mask"], b["phases"], b["target"], b["value"],
                                 value_coef)
            types, args = actions.mode(logits, b["mask"], b["phases"])
            n = len(b["obs"])
            sums["policy"] += losses.policy.item() * n
            sums["kl"] += losses.kl.item() * n
            sums["value"] += losses.value.item() * n
            sums["agree"] += ((types == b["types"]) & (args == b["args"])).sum().item()
    net.train(was_training)
    return {k: v / len(rows) for k, v in sums.items()}


def train_on(net: torch.nn.Module, optimizer: torch.optim.Optimizer,
             datasets: list[dict[str, np.ndarray]], config: Config, device: torch.device,
             generator: np.random.Generator,
             log: Callable[[str], None] | None = None) -> dict[str, float]:
    """config.epochs passes over the training rows of `datasets` (each a generate() result with
    "value_target" and "train_rows"), in shuffled minibatches of config.batch. Returns the mean
    training losses of the last pass."""
    parts = [(d, d["train_rows"]) for d in datasets]
    index = np.concatenate([np.stack([np.full(len(r), i), r], axis=1)
                            for i, (_, r) in enumerate(parts)])
    steps = max(1, math.ceil(config.epochs * len(index) / config.batch))
    order = np.concatenate([generator.permutation(len(index))
                            for _ in range(math.ceil(steps * config.batch / len(index)) + 1)])
    net.train()
    window = dict.fromkeys(("policy", "kl", "value"), 0.0)
    window_n = 0
    last_pass = max(1, steps - math.ceil(len(index) / config.batch))
    t0 = time.perf_counter()
    for step in range(steps):
        pick = index[order[step * config.batch:(step + 1) * config.batch]]
        chunks = []
        for i, (d, _) in enumerate(parts):
            rows = pick[pick[:, 0] == i, 1]
            if len(rows):
                chunks.append(_batch(d, rows, d.get("train_value_target", d["value_target"]),
                                     device))
        b = {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}
        logits, value = net.logits_and_value(b["obs"])
        losses = expert_loss(logits, value, b["mask"], b["phases"], b["target"], b["value"],
                             config.value_coef)
        optimizer.zero_grad(set_to_none=True)
        losses.total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), config.max_grad_norm)
        optimizer.step()
        if step >= last_pass:
            window["policy"] += losses.policy.item()
            window["kl"] += losses.kl.item()
            window["value"] += losses.value.item()
            window_n += 1
        if log and (step + 1) % 200 == 0:
            log(f"  step {step + 1}/{steps}  policy {losses.policy.item():.4f}  "
                f"kl {losses.kl.item():.4f}  value {losses.value.item():.4f}  "
                f"{time.perf_counter() - t0:.0f} s")
    return {**{f"train_{k}": v / max(window_n, 1) for k, v in window.items()}, "steps": steps,
            "rows": int(len(index)), "train_seconds": time.perf_counter() - t0}


def _iter_dir(run_dir: Path, k: int) -> Path:
    return run_dir / f"iter{k:02d}"


def _save_checkpoint(path: Path, net: torch.nn.Module, optimizer: torch.optim.Optimizer,
                     config: Config, header: dict, iteration: int) -> None:
    state = {"algorithm": ALGORITHM,
             "config": {**dataclasses.asdict(config), "arch": header["arch"],
                        "hidden": header["hidden"], "layers": header["layers"]},
             "net": {k: v.detach().cpu() for k, v in net.state_dict().items()},
             "optimizer": trainer.on_cpu(optimizer.state_dict()), "update": iteration}
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _optimizer_to(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for st in optimizer.state.values():
        for k, v in st.items():
            if isinstance(v, torch.Tensor) and k != "step":
                st[k] = v.to(device)


def _load_for_iteration(run_dir: Path, k: int, config: Config) -> dict:
    d = load_data(_iter_dir(run_dir, k) / "data.npz")
    d["value_target"] = value_targets(d, config.gamma)  # what held-out scores compare with
    d["train_value_target"] = training_value_targets(d, config)
    d["train_rows"], d["heldout_rows"] = _split(d, config.heldout_games)
    return d


def run(run_dir: str | Path, config: Config, device: str = "cpu",
        log: Callable[[str], None] | None = print) -> list[dict]:
    """Runs (or resumes) expert iteration in `run_dir` through config.iterations iterations.
    Returns every iteration's metrics. ValueError if run_dir holds another config's run (only
    `iterations` and `gen_threads` may change on resume)."""
    config.check()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    saved = run_dir / "config.json"
    if saved.exists():
        old = json.loads(saved.read_text())
        # iterations may grow; gen_threads changes no result (generation is the same for any
        # thread count).
        free = {"iterations", "gen_threads"}
        diff = {k for k in old if k not in free and old[k] != getattr(config, k, None)}
        if diff:
            raise ValueError(f"{run_dir} holds a run with other settings: {sorted(diff)}")
    saved.write_text(json.dumps(dataclasses.asdict(config), indent=1))
    say = log or (lambda s: None)
    dev = torch.device(device)

    blob = imitation.read_weights(config.init_from)
    header = blob["header"]
    net = actor_critic.make_net(header["arch"], header["hidden"], header["layers"])
    net.load_state_dict(blob["state_dict"])
    net.to(dev)
    optimizer = torch.optim.Adam(net.parameters(), lr=config.lr)
    if not (run_dir / "weights0.bin").exists():
        export.write(net, run_dir / "weights0.bin")

    done = 0
    while (_iter_dir(run_dir, done + 1) / "checkpoint.pt").exists():
        done += 1
    if done:
        ckpt = torch.load(_iter_dir(run_dir, done) / "checkpoint.pt", map_location="cpu",
                          weights_only=True)
        net.load_state_dict(ckpt["net"])
        optimizer.load_state_dict(ckpt["optimizer"])
        _optimizer_to(optimizer, dev)
        say(f"resuming after iteration {done}")

    history = []
    for k in range(1, done + 1):
        m = _iter_dir(run_dir, k) / "metrics.json"
        if m.exists():
            history.append(json.loads(m.read_text()))

    for k in range(done + 1, config.iterations + 1):
        it = _iter_dir(run_dir, k)
        it.mkdir(exist_ok=True)
        metrics: dict = {"iteration": k}
        if not (it / "data.npz").exists():
            say(f"iteration {k}: generating {config.games} games, {config.simulations} "
                f"simulations, boards {data_seed(k)}..")
            net.eval()
            data = generate(net, config.games, data_seed(k),
                            seed=config.seed * 1_000_003 + k, threads=config.gen_threads,
                            simulations=config.simulations,
                            determinizations=config.determinizations, c_puct=config.c_puct,
                            temperature=config.temperature, opponents=config.opponents)
            save_data(it / "data.npz", data)
        data = _load_for_iteration(run_dir, k, config)
        won = data["winner"].astype(np.int64) == data["seat"]
        metrics.update(gen_seconds=float(data["seconds"]), games=int(len(data["winner"])),
                       rows=int(len(data["game"])), search_win_rate=float(won.mean()),
                       sims_per_row=float(data["simulations"].sum() / max(len(data["game"]), 1)))
        say(f"iteration {k}: {metrics['games']} games, {metrics['rows']} searched decisions, "
            f"search won {100 * metrics['search_win_rate']:.1f}%, "
            f"{metrics['gen_seconds']:.0f} s")

        datasets = [data] + [_load_for_iteration(run_dir, j, config)
                             for j in range(k - 1, max(0, k - config.buffer), -1)]
        held = data["heldout_rows"]
        before = score(net, data, held, data["value_target"], config.value_coef, dev)
        say("  held-out before: " + "  ".join(f"{a} {b:.4f}" for a, b in before.items()))
        generator = np.random.default_rng([config.seed, k])
        torch.manual_seed(config.seed * 1_000_003 + k)
        stats = train_on(net, optimizer, datasets, config, dev, generator, log)
        after = score(net, data, held, data["value_target"], config.value_coef, dev)
        say("  held-out after:  " + "  ".join(f"{a} {b:.4f}" for a, b in after.items()))
        metrics.update(stats)
        metrics.update({f"heldout_before_{a}": b for a, b in before.items()})
        metrics.update({f"heldout_after_{a}": b for a, b in after.items()})
        del datasets, data

        export.write(net, it / "weights.bin")
        (it / "metrics.json").write_text(json.dumps(metrics, indent=1))
        _save_checkpoint(it / "checkpoint.pt", net, optimizer, config, header, k)
        shutil.copyfile(it / "checkpoint.pt", run_dir / "checkpoint.pt.tmp")
        os.replace(run_dir / "checkpoint.pt.tmp", run_dir / "checkpoint.pt")
        history.append(metrics)
    return history
