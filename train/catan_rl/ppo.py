"""Stage 5: PPO against bots.

Stages 2 to 4 take one gradient step per batch of games and throw the batch away. The moves were
sampled from the policy as it was, and after one step it is a different policy: the same
moves would no longer give its gradient. Playing the games is most of the cost of an update,
so most of that work buys a single step.

PPO (proximal policy optimization) reuses each batch for `epochs` passes over its moves, each
pass in a new random order split into `sgd_minibatches` minibatches, with one optimizer step
per minibatch. What makes reuse possible is the ratio of each move's probability under the
policy being trained to its probability when it was played (episodes.log_prob):

    ratio[m] = pi(move m) / pi_old(move m) = exp(log pi(m) - log pi_old(m))

Weighting a move's advantage by its ratio corrects for the policy having moved since: at
ratio 1 the gradient of ratio * A is A * gradient of log pi, stage 4's gradient exactly, and
away from 1 ratio * A still estimates how the new policy would do, as long as the two policies
are close. Nothing in mean(ratio * A) keeps them close: step after step on the same moves, the
optimizer would push the ratio of every good move up without limit, trusting an estimate that
gets worse the further it goes. PPO clips it:

    loss    = policy + value_coef * value - entropy_coef * entropy
    policy  = -mean over moves of min(ratio * A, clamp(ratio, 1 - clip, 1 + clip) * A)
    value   = mean over moves of (value(s) - target)^2     target = A + V: the lambda-return
    entropy = mean over moves of the move distribution's entropy

For a move with A > 0 (better than expected) the loss falls as the move gets more likely, but
once its ratio passes 1 + clip the min picks the clamped term, a constant: its gradient is 0
and the move stops pulling. For A < 0 the same happens below 1 - clip. A ratio that has moved
the wrong way (a good move made less likely) is never clipped: the min keeps the unclipped
term, which is the smaller one there, so the loss still pulls it back. So no move pulls the
policy much more than clip away from the one that played it, however many steps reuse the
batch; that is what makes reusing it safe. (The weights are shared, so the steps taken for
some moves can still carry others' ratios past the band: clip_fraction counts them.) target_kl
(when on) is a second guard: the epochs stop early once the policy has moved too far from the
one that played, by the approximate KL divergence mean((ratio - 1) - log ratio), an estimate
of KL(pi_old || pi) from the moves pi_old played that is never negative.

The advantages A are stage 4's GAE advantages, and V the critic's values. By default
(recompute_advantages) both, and so the targets, are recomputed at the start of every epoch
from the critic as it is then, which has already learned from this batch. normalize_advantages
rescales each minibatch's advantages to mean 0 and standard deviation 1, so the step size does
not depend on the scale of the rewards. The advantages and targets are constants in the loss:
no gradient flows through them.

With epochs 1, sgd_minibatches 1, no normalization and a clip too wide to matter, an update is
stage 4's: one step, at ratio 1.

policy_loss and ppo_loss are stage 5's loss; Trainer.optimize is its loop over epochs and
minibatches. The rest is stage 4's (gae.py) and the shared loop (trainer.Trainer), including
grouping moves by trajectory for the returns and advantages (a league's learner seats).
"""

from dataclasses import dataclass

import numpy as np
import torch

from catan_rl import actions, actor_critic, gae, trainer
from catan_rl.rollout import Episodes
from catan_rl.trainer import game_rewards

# epochs is at most this, so each (update, epoch) gets its own shuffle seed (epoch_order).
MAX_EPOCHS = 1000
# Shuffle seeds start here: far from the training generators' (seed and seed + 1) and the
# evaluation generators' (trainer._EVAL_AGENT_OFFSET and _EVAL_BOT_OFFSET plus at most a few
# billion for any seed), for every seed.
_SHUFFLE_OFFSET = 3_000_000_019
# Keeps a minibatch's normalized advantages finite when its advantages are all equal.
_NORMALIZE_EPS = 1e-8


@dataclass(frozen=True)
class Config(gae.Config):
    # Stage 4's experiments: gamma 0.99 with lambda 0.95 learned clearly better than gamma 1.
    gamma: float = 0.99
    # Common PPO settings: many small steps per batch rather than one big one. In pilot runs
    # (64 games per update) lr 3e-4 kept the approximate KL near 0.01 and clipped 5-9% of the
    # moves; 1e-3 doubled both and plateaued lower against greedy. Gradient norms ran about 0.25,
    # so 0.5 clips only the outliers. entropy_coef stays 0: 0.01 kept the entropy higher but
    # learned no faster.
    lr: float = 3e-4
    max_grad_norm: float = 0.5
    clip: float = 0.2              # how far a move's ratio may move before it stops pulling
    epochs: int = 4                # passes over each batch (at most MAX_EPOCHS)
    sgd_minibatches: int = 4       # minibatches (optimizer steps) per pass; `minibatch` still
                                   # caps the moves per forward/backward chunk within one
    normalize_advantages: bool = True  # each minibatch's advantages to mean 0, std 1
    target_kl: float = 0.0         # stop the epochs once one's approximate KL exceeds it; 0: off
    recompute_advantages: bool = True  # fresh values, advantages and targets every epoch;
                                       # False: once per batch

    def check(self) -> None:
        super().check()
        trainer.check_number(self, "clip", low=0, low_ok=False)
        trainer.check_int(self, "epochs", low=1, high=MAX_EPOCHS)
        trainer.check_int(self, "sgd_minibatches", low=1)
        trainer.check_bool(self, "normalize_advantages")
        trainer.check_number(self, "target_kl", low=0)
        trainer.check_bool(self, "recompute_advantages")


@dataclass(frozen=True)
class Losses(actor_critic.Losses):
    """ppo_loss's result: actor_critic.Losses' four scalars (policy is the clipped surrogate),
    and each move's ratio."""

    ratio: torch.Tensor    # (B,) pi(move) / pi_old(move), detached: for the statistics


def policy_loss(log_prob: torch.Tensor, old_log_prob: torch.Tensor, advantages: torch.Tensor,
                clip: float) -> torch.Tensor:
    """The clipped surrogate on B moves (module docstring), a scalar:

        -mean(min(ratio * A, clamp(ratio, 1 - clip, 1 + clip) * A))
        ratio = exp(log_prob - old_log_prob)

    log_prob (B,) is the net's, with gradient; old_log_prob and advantages (B,) are constants
    (any gradient they carry is ignored)."""
    # detach(): the old policy and the advantages are numbers the new policy is scored by.
    ratio = torch.exp(log_prob - old_log_prob.detach())
    advantages = advantages.detach()
    unclipped = ratio * advantages
    clipped = ratio.clamp(1 - clip, 1 + clip) * advantages
    # The smaller of the two: a pessimistic bound. Where clipping would make the objective
    # bigger (the ratio is past the band on the side the advantage favours) the clipped,
    # constant term is smaller and wins; anywhere else the unclipped one does.
    return -torch.min(unclipped, clipped).mean()


def ppo_loss(log_prob: torch.Tensor, old_log_prob: torch.Tensor, entropy: torch.Tensor,
             value: torch.Tensor, advantages: torch.Tensor, targets: torch.Tensor, clip: float,
             value_coef: float, entropy_coef: float) -> Losses:
    """The stage 5 loss (module docstring) on B moves: log_prob, entropy and value (B,) are the
    net's outputs, with gradient; old_log_prob (the moves' log-probabilities when they were
    played), advantages and targets (B,) are constants."""
    policy = policy_loss(log_prob, old_log_prob, advantages, clip)
    value_loss = ((value - targets.detach()) ** 2).mean()
    mean_entropy = entropy.mean()
    return Losses(total=policy + value_coef * value_loss - entropy_coef * mean_entropy,
                  policy=policy, value=value_loss, entropy=mean_entropy,
                  ratio=torch.exp(log_prob - old_log_prob).detach())


def epoch_order(seed: int, update: int, epoch: int, moves: int) -> np.ndarray:
    """(moves,) int64: the order in which epoch `epoch` (0-based, < MAX_EPOCHS) of update
    `update` (the updates completed before it) visits a batch's moves, a random permutation of
    0 .. moves - 1. It is drawn from a generator of its own, seeded by plain arithmetic from
    (seed, update, epoch): shuffling draws nothing from the training generators, and the same
    update of the same run always shuffles the same way, so a resumed run needs no saved state
    to shuffle as one that never stopped."""
    shuffle_seed = (seed * 1_000_003 + update) * MAX_EPOCHS + epoch + _SHUFFLE_OFFSET
    generator = torch.Generator().manual_seed(shuffle_seed)
    return torch.randperm(moves, generator=generator).numpy()


@dataclass(frozen=True)
class _Moves:
    """All of a batch's moves as tensors on one device, made once per update and indexed for
    each chunk."""

    obs: torch.Tensor           # (M, OBS_SIZE) uint8
    mask: torch.Tensor          # (M, MASK_SIZE) uint8
    types: torch.Tensor         # (M,) int64
    args: torch.Tensor          # (M,) int64
    phases: torch.Tensor        # (M,) int64
    old_log_prob: torch.Tensor  # (M,) float32: when the move was played

    @classmethod
    def of(cls, episodes: Episodes, device: torch.device) -> "_Moves":
        obs = torch.as_tensor(episodes.obs, device=device)
        return cls(obs=obs, mask=torch.as_tensor(episodes.mask, device=device),
                   types=torch.as_tensor(episodes.types, device=device),
                   args=torch.as_tensor(episodes.args, device=device),
                   phases=actions.phase_of(obs),
                   old_log_prob=torch.as_tensor(episodes.log_prob, dtype=torch.float32,
                                                device=device))


class Trainer(gae.Trainer):
    """PPO (see the module docstring) on the shared loop: optimize() takes epochs *
    sgd_minibatches steps per batch. (learn() is still stage 4's one full-batch gradient;
    optimize() does not call it.) optimize() runs on self.learn_device: the batch goes there
    once per update, each epoch's order and advantages once per epoch, and the statistics come
    back once per step, since on a GPU every copy waits for the work queued before it."""

    algorithm = "ppo"
    config_type = Config
    config: Config

    def optimize(self, episodes: Episodes) -> dict[str, float]:
        """config.epochs passes over the moves (fewer if target_kl stops them), each in the order
        epoch_order gives, split into config.sgd_minibatches minibatches of (nearly) equal size;
        per minibatch: zero the gradients, accumulate ppo_loss's gradient over chunks of at most
        config.minibatch moves (the chunks add up to the whole minibatch's mean), clip the
        gradient's norm to max_grad_norm, take one optimizer step.

        Statistics: reward (mean over trajectories), return (mean G over moves), target and
        advantage_std (the lambda-returns' mean and the advantages' standard deviation, from the
        critic before the update, before normalization), loss, policy_loss, value_loss, entropy
        and log_prob (means over every move of every epoch that ran, each measured in its
        minibatch before that minibatch's step), value (the critic's mean before the update),
        explained_variance (of G by the critic before the update), approx_kl and clip_fraction
        (over the last epoch that ran: the mean of (ratio - 1) - log(ratio), and the share of
        moves whose ratio was outside [1 - clip, 1 + clip]), epochs_run, optimizer_steps and
        grad_norm (the mean over the steps, before clipping). ValueError if the episodes hold
        no moves."""
        config = self.config
        total = episodes.moves
        if total == 0:
            raise ValueError("the episodes hold no moves: play with record=True")
        game_reward = game_rewards(episodes, config.reward)
        rewards = actor_critic.final_move_rewards(episodes, game_reward)
        returns = actor_critic.discounted_returns(rewards, episodes.trajectory,
                                                  episodes.trajectories, config.gamma)
        moves = _Moves.of(episodes, self.learn_device)

        sums = dict.fromkeys(("loss", "policy_loss", "value_loss", "entropy", "log_prob"), 0.0)
        grad_norms: list[float] = []
        epochs_run = 0
        approx_kl = clip_fraction = 0.0
        for epoch in range(config.epochs):
            if epoch == 0 or config.recompute_advantages:
                # The critic as it is now: before the update in epoch 0, and after the steps
                # taken so far in later epochs (it has learned from this batch already).
                values = gae.critic_values(self.net, moves.obs, config.minibatch)
                advantages = gae.gae_advantages(rewards, values, episodes.trajectory,
                                                episodes.trajectories, config.gamma,
                                                config.gae_lambda)
                targets = advantages + values
                targets_t = torch.as_tensor(targets, device=self.learn_device)
                if epoch == 0:
                    first_values, first_advantages, first_targets = values, advantages, targets

            kl_sum = 0.0
            clipped = 0
            order = epoch_order(config.seed, self.update, epoch, total)
            # Skipping the empty ones (more minibatches than moves), they still cover `order`.
            parts = [rows for rows in np.array_split(order, config.sgd_minibatches) if len(rows)]
            # The epoch's moves and advantages go to the device in one copy each: on a GPU
            # every copy waits for the work queued before it.
            order_t = torch.as_tensor(order, device=self.learn_device)
            adv_t = torch.as_tensor(
                np.concatenate([self._minibatch_advantages(advantages[rows]) for rows in parts]),
                dtype=torch.float32, device=self.learn_device)
            start = 0
            for rows in parts:
                part = slice(start, start + len(rows))
                start += len(rows)
                kl, n_clipped = self._sgd_step(moves, order_t[part], adv_t[part], targets_t,
                                               sums, grad_norms)
                kl_sum += kl
                clipped += n_clipped
            epochs_run += 1
            approx_kl = kl_sum / total
            clip_fraction = clipped / total
            if config.target_kl and approx_kl > config.target_kl:
                break

        seen = total * epochs_run  # every epoch visits every move once
        return {
            "reward": float(game_reward.mean()),
            "return": float(returns.mean()),
            "target": float(first_targets.mean()),
            "advantage_std": float(first_advantages.std()),
            **{k: v / seen for k, v in sums.items()},
            "value": float(first_values.mean()),
            # Against what happened (G), as in stages 3 and 4.
            "explained_variance": actor_critic.explained_variance(returns, first_values),
            "approx_kl": approx_kl,
            "clip_fraction": clip_fraction,
            "epochs_run": epochs_run,
            "optimizer_steps": len(grad_norms),
            "grad_norm": float(np.mean(grad_norms)),
        }

    def _minibatch_advantages(self, advantages: np.ndarray) -> np.ndarray:
        """One minibatch's advantages as its step uses them, float64: normalized to mean 0
        and standard deviation 1 if config.normalize_advantages."""
        adv = advantages.astype(np.float64)
        if self.config.normalize_advantages:
            # Population std: a one-move minibatch gets advantage 0 rather than NaN.
            adv = (adv - adv.mean()) / (adv.std() + _NORMALIZE_EPS)
        return adv

    def _sgd_step(self, moves: _Moves, rows: torch.Tensor, adv_t: torch.Tensor,
                  targets: torch.Tensor, sums: dict[str, float],
                  grad_norms: list[float]) -> tuple[float, int]:
        """One optimizer step on the moves `rows` (one minibatch, int64 indices on the learn
        device), whose advantages are adv_t (_minibatch_advantages', float32, on the device):
        adds each statistic's sum over these moves to `sums` and the gradient's norm to
        `grad_norms`; returns the sum of (ratio - 1) - log(ratio) and the number of moves whose
        ratio left the clip band."""
        config = self.config
        size = len(rows)

        self.optimizer.zero_grad()
        # Each chunk's moves and statistics, the latter tensors read after the step.
        sizes: list[int] = []
        floats: list[torch.Tensor] = []
        counts: list[torch.Tensor] = []
        for start in range(0, size, config.minibatch):
            chunk = slice(start, start + config.minibatch)
            idx = rows[chunk]
            logits, value = self.net.logits_and_value(moves.obs[idx])
            log_prob, entropy = actions.log_prob_entropy(
                logits, moves.mask[idx], moves.phases[idx], moves.types[idx], moves.args[idx])
            old = moves.old_log_prob[idx]
            losses = ppo_loss(log_prob, old, entropy, value, adv_t[chunk], targets[idx],
                              config.clip, config.value_coef, config.entropy_coef)
            # As in stages 2 to 4: each chunk's mean weighted by its share of the minibatch, so
            # the chunks' gradients add up to the gradient of the whole minibatch's mean.
            n = len(idx)
            (n / size * losses.total).backward()

            log_ratio = log_prob.detach() - old
            sizes.append(n)
            floats.append(torch.stack([
                losses.total.detach(), losses.policy.detach(), losses.value.detach(),
                losses.entropy.detach(), log_prob.detach().sum(),
                ((losses.ratio - 1) - log_ratio).sum()]))
            counts.append(((losses.ratio - 1).abs() > config.clip).sum())
        grad_norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), config.max_grad_norm)
        self.optimizer.step()

        # Reading a number off a GPU waits for all the work queued before it, so the statistics
        # are read here, once the step is queued, in one copy each, not number by number in the
        # loop (each read there would leave the GPU idle until the next chunk's work arrived).
        grad_norms.append(float(grad_norm))
        kl_sum = 0.0
        for n, (total, policy, value_loss, entropy, log_prob_sum, kl) in zip(
                sizes, torch.stack(floats).tolist()):
            sums["loss"] += n * total
            sums["policy_loss"] += n * policy
            sums["value_loss"] += n * value_loss
            sums["entropy"] += n * entropy
            sums["log_prob"] += log_prob_sum
            kl_sum += kl
        return kl_sum, sum(torch.stack(counts).tolist())

    def log_line(self, metrics: dict) -> str:
        line = (f"{super().log_line(metrics)}  kl {metrics['approx_kl']:.4f}  "
                f"clipped {100 * metrics['clip_fraction']:.0f}%")
        if metrics["epochs_run"] < self.config.epochs:  # target_kl stopped the epochs early
            line += f"  epochs {metrics['epochs_run']}/{self.config.epochs}"
        return line
