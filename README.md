# catan-engine

A C++20 engine for Settlers of Catan, with the pieces needed to train and evaluate a neural-network player on it: hidden-card tracking, network input encoders, C++ inference, look-ahead search, self-play, and trainers in PyTorch and MLX.

Two games are supported:

| Rules variant | Players | Game |
|---|---|---|
| `standard` (default) | 4 | The base game, first to 10 victory points (VP) |
| `dcog1v1` | 2 | The ranked 1v1 game of catan.dcog.com: first to 15 VP, friendly robber, balanced dice |

Trading between players is not implemented: its action types are declared but always illegal. Bank and port trades work normally.

**Contents:** [Quick start](#quick-start) · [Repository layout](#repository-layout) · [Architecture](#architecture) · [Engine performance](#engine-performance) · [Modules in detail](#modules-in-detail) · [Training: 4-player](#training-the-4-player-game-pytorch) · [Training: 1v1](#training-the-1v1-game-mlx) · [Evaluation tools](#evaluation-tools) · [Results](#results) · [Tests and CI](#tests-and-ci) · [Status](#status) · [More documentation](#more-documentation)

## Quick start

### Requirements

| For | You need |
|---|---|
| Engine and command-line tools | CMake 3.25+ (the presets use schema version 6), Ninja, a C++20 compiler (CI uses GCC 14, Clang 18 and Apple Clang), and network access on the first configure (Catch2 is fetched) |
| Python module | Also Python 3.10+; pybind11 is fetched |
| PyTorch trainer | `train/requirements.txt` |
| MLX trainer (1v1) | An Apple silicon Mac and `train/requirements-mlx.txt` |

On Apple Silicon with an Intel Homebrew CMake (`/usr/local/bin/cmake`), add `-DCMAKE_OSX_ARCHITECTURES=arm64` to the configure step. Otherwise the binaries run under Rosetta at about two-thirds speed. The `python` preset does this itself, by asking the interpreter for its architecture.

### Build and run the tools

```bash
cmake --preset release && cmake --build --preset release

build/release/tools/catan_sim 42 --board                             # one random game: events + final board
build/release/tools/catan_match greedy random 250                    # win rates over 250 boards, with 95% CIs
build/release/tools/catan_match greedy random 250 --variant dcog1v1  # the 1v1 game, both seats per board
build/release/tools/catan_bench 50000 --sweep                        # throughput and scaling across threads
build/release/tools/catan_bench 20000 --policy greedy --latency      # per-decision latency percentiles
build/release/tools/catan_bench 20000 --encode --latency             # adds belief tracking + encoding
```

### Python module

The `python` preset uses the interpreter in `.venv`.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
cmake --preset python && cmake --build --preset python
PYTHONPATH=build/python/bind .venv/bin/python bind/python/play.py --seed 7   # you vs 3 greedy bots
```

```python
import catan_engine as ce

g = ce.Game(seed=1)          # variant="dcog1v1" for the 1v1 game
g.legal_actions()            # [(type, arg), ...]
g.step(*g.greedy_action())   # events
g.observation(), g.mask()    # uint8 network input for the player to move
print(g.render(observer=0))  # ASCII board + what seat 0 can see

envs = ce.VecGames(256)      # batched games: observe() / step(types, args)
```

`bind/python/catan_engine.pyi` documents the whole API.

## Repository layout

| Directory | Contents | Main entry points |
|---|---|---|
| `core/` | Rules, game state, legal moves, rules variants, invariant checks | `rules.h`, `state.h`, `variant.h` |
| `belief/` | What each player can know about hidden cards; redealing them consistently | `belief.h` |
| `encode/` | State to network input: the flat observation and the 1v1 graph features | `encode.h`, `graph_encode.h`, `mask_layout.h` |
| `eval/` | Random and greedy bots, matches on paired boards | `policy.h`, `match.h` |
| `infer/` | C++ forward passes of the three networks, move sampling | `mlp.h`, `tilenet.h`, `graphnet.h`, `sample.h` |
| `evaluator/` | One interface over every network and its encoder | `evaluator.h` |
| `search/` | Look-ahead search, the 1v1 opening planner, and the network and search players | `search.h`, `opening.h`, `players.h` |
| `selfplay/` | Multithreaded game generation for training | `rollout.h`, `batch_rollout.h`, `expert.h`, `az.h`, `playout.h` |
| `bind/` | The `catan_engine` Python module, text rendering, terminal play | `catan_engine.pyi`, `play.py` |
| `tools/` | C++ command-line tools; Python tools for 1v1 matches, comparisons and data | see [Evaluation tools](#evaluation-tools) |
| `train/` | Trainers (`catan_rl/`, and `catan_rl/mlx_net/` for MLX), scripts, sweep specs | `train.py`, `train_mlx.py` |

Headers are in each module's `include/catan/`, and their comments are the reference documentation for layouts, formats and guarantees. `runs/`, `data/` and `checkpoints/` are ignored by git: no trained weights are in the repository, and run names below refer to local outputs.

## Architecture

```
core ─► belief ─► encode ─► infer ─► evaluator ─► search ─► selfplay ─► bind ─► train
           └──► eval (bots, matches) ────────────────┘
```

Arrows point from a library to the ones built on it (only the main ones are drawn).

### The decision loop

The engine never plays a turn by itself. It reports who must decide what next, and applies the answer:

```cpp
for (Decision d = next_decision(b, s); d.kind != DecisionKind::TERMINAL; d = next_decision(b, s)) {
    if (d.kind == DecisionKind::CHANCE) apply_chance(b, s, sample_chance(d.chance, s, seed));
    else                                apply(b, s, policy(s, d));
}
```

Simulation, matches, self-play, search and terminal play all drive this interface.

- **Actions are `(type, arg)` pairs.** There are 13 types, and at most one argument each (a vertex, edge, tile, card, player or resource). Moves with several dependent parts, such as a bank trade, Year of Plenty or a discard, are sequences of single decisions.
- **Chance is explicit.** Dice, development-card draws and steals are decisions with exact integer weights, resolved by the driver.
- **States are plain data.** `GameState` is 280 bytes, trivially copyable, and split into public and hidden parts. The board layout and the rules live in a separate immutable `Board`.

### Guarantees

| Property | How it holds |
|---|---|
| Replays are deterministic | The state holds no random generator. Every random outcome is a function of `(seed, stream, index)` (`rng.h`). Results do not depend on the thread count or on the CPU architecture (arm64 and x86-64 give identical games) |
| Hidden information does not leak | Encoders read only public state, the observer's own cards and the observer's belief. Redealing the cards an observer cannot see leaves its encoding unchanged, byte for byte |
| Search does not cheat | The searcher first copies out the public state, its own cards and its own belief row, and reads nothing else afterwards. A test redeals the hidden cards and requires the same search, bit for bit |
| States stay consistent | `invariant_violation` checks card totals, pieces, awards, phases and more. The `checked` and `asan` builds call it after every move |

One qualification: with Apple's BLAS, `GraphNet` outputs can differ by about 1e-7 between batch compositions, which can flip a near-tie. Its portable backend is bit-exact in any batch.

## Engine performance

Measured on an Apple M3 Pro (6 performance + 6 efficiency cores), native arm64 Release build, standard 4-player game. They were taken before the rules variants, which added 32 bytes to the state.

| Metric | Random play | Greedy bot play |
|---|---|---|
| Throughput, 1 thread | 8.3M decisions/s | 1.8M decisions/s |
| Throughput, 12 threads | 72M decisions/s, 43k games/s | 15M decisions/s, 33k games/s |
| Scaling, 4 / 8 threads | 3.87x / 6.80x | 3.88x / 6.82x |
| Decision latency p50 / p99 / p99.9 | ≤42 ns / 2.3 µs / 5.2 µs | 458 ns / 2.2 µs / 2.8 µs |
| Encoding an observation + mask, p50 / p99 | 250 ns / 375 ns | 250 ns / 417 ns |

- A *decision* is one call to find the legal moves, choose one and apply it. Dice rolls, card draws and steals count too.
- Random play gives long games (about 340 turns). Greedy play gives realistic ones (about 78 turns, p99 372 µs per game).
- The clock on this machine ticks every 41 ns, which limits the precision of the latency figures.

## Modules in detail

### Rules variants

A variant is chosen per game and carried by the `Board` as a table of settings (`Rules` in `core/include/catan/variant.h`). The engine reads only the table, never the variant's name.

| Rule | `standard` | `dcog1v1` |
|---|---|---|
| Players; setup order | 4; 0 1 2 3 3 2 1 0 | 2; 0 1 1 0 |
| VP to win | 10 | 15 |
| Discard half on a 7 when holding | more than 7 cards | more than 9 cards |
| Friendly robber | no | players below 3 public VP cannot be blocked or robbed (if that excludes every hex, any other hex is allowed) |
| Dice | two independent dice | *balanced dice*, below |
| Trading back to the bank | allowed | not a resource received in a bank trade this turn |
| Harbors | printed positions | the whole frame rotated randomly along the coast |
| Game ends with no winner after | 1000 turns | 3000 actions |

**Balanced dice** draw totals from a 36-card deck that holds each total as often as two dice roll it. The deck is reshuffled when fewer than 13 cards are left. Totals drawn in the last 5 rolls are damped, and 7s are pushed toward the player who has rolled fewer of them and away from a player on a streak. The weights are exact integers, available from `dice_distribution`.

State arrays always have 4 seats. In the 1v1 game, seats 2 and 3 stay empty.

### Belief tracking

`belief/` follows the public event stream and keeps, for each observer and target, the cards of known type plus a count of unknown ones. Updates never exclude the truth, but may forget information. For example, when a third player sees a steal, every known count in the victim's hand drops by one.

`resample_hidden` deals the cards an observer cannot see into a full state that the observer could not tell apart from the real one. Search calls each such deal a *determinization*.

In the 1v1 game every resource transfer is seen by both players, so resource hands are known exactly. Only development cards and the deck order are hidden.

### Encoders

| | Flat observation (`encode.h`) | Graph features (`graph_encode.h`) |
|---|---|---|
| Games | Any variant | 2-player games only |
| Format | 2355 `uint8` values | 3414 `float32` values |
| Layout | 19 tiles × 102, self 56, 4 players × 79, global 45 | 54 corners × 38, 72 edges × 8, 19 tiles × 28, global 254 |
| Version | `ENCODE_VERSION` 1 | `GRAPH_FEATURE_VERSION` 2 |
| Read by | MLP, tiles network | GraphNet |

Both are written from the deciding player's point of view. The flat observation does not include the variant's rules. A separate 64-byte block (`encode_rules`) does.

The legal-move mask has 225 entries, in sections for the type and for each kind of argument. The 1v1 GraphNet can use a 223-entry layout without the two player entries a 2-player game never needs. `MaskLayout` converts between them.

Version 2 of the graph features changed only the global row (242 to 254 columns): a full 8-step setup indicator, a corrected "I roll next" flag during setup, the VP each player could gain now, and the non-knight development cards each player has played. See [Converting version 1 networks and data](#converting-version-1-networks-and-data).

### Networks

Every network outputs logits for a *two-part move distribution* (first the type, then that type's argument, with illegal entries masked) and optionally one value for the player to move.

| Network | Reads | Parameters | Python | C++ |
|---|---|---|---|---|
| MLP | Flat observation | 728k | `policy.py`, `actor_critic.py` | `mlp.h` |
| Tiles: attention over the 19 tiles | Flat observation | 270k | `tiles.py` | `tilenet.h` |
| GraphNet: message passing over corners, edges and tiles | Graph features | 487k | `graphnet.py` (PyTorch), `mlx_net/model.py` (MLX) | `graphnet.h` |

Counts are for the default sizes with a value head, without GraphNet's optional auxiliary heads (494k with them).

GraphNet has 6 residual message-passing blocks of width 64, a global stream, and separate output heads for corners, edges and tiles. Its architecture follows the HexNet of [jvstokes/catan](https://github.com/jvstokes/catan). The MLX version adds fused Metal kernels adapted from that project (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). PyTorch and MLX weights convert both ways by name.

Weights reach C++ as a small binary file per architecture, written by `train/catan_rl/export.py` and `graphnet_export.py`. The readers check the format version, the sizes and the file length, and reject a file that does not match. The C++ forward passes match PyTorch to float rounding (about 1e-6). On Apple platforms GraphNet can use Accelerate's BLAS. Elsewhere it uses portable SIMD kernels.

`evaluator/` puts these behind one interface, `PositionEvaluator`: a position in, move logits and the chance of winning out. `ObsEvaluator` serves the MLP and tiles networks, and `GraphEvaluator` serves GraphNet.

### Look-ahead search

`search/` implements single-observer information-set Monte Carlo tree search (SO-ISMCTS). One tree covers everything the searcher can tell apart, and its simulations are spread over 8 determinizations by default. `search.h` explains the design and why one tree is used rather than one per determinization.

- **Selection** uses PUCT, with the network's move probabilities as priors and an exploration constant `c_puct` of 0.05.
- **Leaves** are scored by the network's value head, or optionally by playing the game out with the greedy bot or the network.
- **Opponents** are searched with their own values by default, each maximizing its own (max^n). They can instead be drawn from the network's policy, or played by the greedy bot.
- **The move played** is the most visited one.

Two defaults depend on the number of players:

| | 4 players | 2 players |
|---|---|---|
| Leaf values | One forward pass per seat | *Zero-sum*: one pass for the player to move, `w`; the other seat gets `1 - w` |
| Observed chance events | One sampled outcome per simulation | *Exact*: outcomes visited in proportion to their probability and averaged with those weights |

Two options are off by default:

- **Adaptive budgets** (`stop`, `cap`, `close`). `stop=1` ends a search once the runner-up can no longer catch the most visited move, which never changes the move. `cap=N` lets a search whose top two moves are close run on, to at most N simulations.
- **The opening planner** (`plan=1`, 1v1 only, `opening.h`). It plays candidate setup placements on through the setup and `pt` more turns, and replaces the search's placement only when the gain on fresh samples clearly exceeds its noise.

Searches can also run in steps (`start`, `requests`, `answer`), so that a caller can batch the network evaluations of many games.

### Self-play

| API (Python name) | Game | What plays | What is recorded | Used by |
|---|---|---|---|---|
| `rollout.h` (`ce.rollout`) | 4-player | MLP and tiles networks, bots | Every learner move | `train.py --rollout cpp` |
| `expert.h` (`ce.expert_games`) | 4-player | Search in one seat, 3 greedy bots | Observation, mask, root visit distribution, outcome | `expert.py` |
| `batch_rollout.h` (`ce.graph_rollout`) | 1v1 | GraphNets against themselves or snapshots, bots | Learner decisions with more than one legal move | `train_mlx.py train` |
| `az.h` (`ce.graph_az_selfplay`) | 1v1 | Search in both seats | Input, mask, root visit distribution, root value, outcome | `train_mlx.py az` |

`playout.h` (`ce.graph_playouts`) is not a generator of games but of values: many playouts of given 1v1 positions, the moves of one decision under common random numbers.

The generators play whole games on several threads and return the data in memory. The two 1v1 generators also step several games per thread together, so one forward pass evaluates many positions.

## Training the 4-player game (PyTorch)

```bash
.venv/bin/pip install -r train/requirements.txt      # after building the Python module
```

`train/train.py` has one training loop with resumable checkpoints and four algorithms: `reinforce`, `actor-critic`, `gae` (actor-critic with generalized advantage estimation) and `ppo`. Opponents are 3 random bots, 3 greedy bots, or a *league*: past snapshots of the network mixed with bots.

```bash
.venv/bin/python train/train.py reinforce --run runs/reinforce --updates 100         # vs random bots
.venv/bin/python train/train.py ppo --run runs/ppo --threads 1                       # PPO vs random bots
.venv/bin/python train/train.py ppo --run runs/ppo-cpp --rollout cpp --threads 1     # games played in C++
.venv/bin/python train/train.py ppo --run runs/ppo-mps --threads 1 --learn-device mps  # play on CPU, learn on an Apple GPU
.venv/bin/python train/train.py ppo --run runs/league --opponent league --threads 1  # self-play league
```

Running the same `--run` again resumes it with its own settings. A changed setting other than `--updates` is an error. `train/train.py ppo --help` lists every setting.

**C++ rollouts.** With `--rollout cpp` the engine, belief tracking, encoding, forward pass, sampling and bots all run in C++, on `--rollout-threads` threads (default 6). Boards, bots and the move distribution are the same as in the Python loop, but the random draws differ. The games do not depend on the thread count, so resuming stays exact on the CPU. The recorded probabilities match PyTorch to about 1e-6, so PPO's first probability ratio is 1.

### Starting from a clone of the greedy bot

`train/imitate.py` trains a network to predict the greedy bot's moves (behavior cloning), so that reinforcement learning can start from a policy that already wins games.

```bash
# From a recorded dataset, held out by board:
.venv/bin/python train/imitate.py collect --games 2000 --out d.npz
.venv/bin/python train/imitate.py fit --data d.npz --out clone.pt

# Or online: fresh greedy games while training on the GPU, no dataset:
.venv/bin/python train/imitate.py fit --online --arch tiles --device mps --steps 40000 --out clone-tiles.pt

# PPO from the clone:
.venv/bin/python train/train.py ppo --run runs/tiles --arch tiles --rollout cpp \
    --init-from clone-tiles.pt --opponent greedy --learn-device mps
```

`--init-from` also accepts a run directory or a `checkpoint.pt`. It loads weights only and starts a fresh run. The architecture and sizes must match, and a REINFORCE checkpoint cannot start a run that needs a value head.

### Sweeps and expert iteration

```bash
.venv/bin/python train/sweep.py run train/sweeps/algos-vs-random.json   # up to 6 runs at a time, 1 thread each
.venv/bin/python train/sweep.py summary runs/algos-vs-random

.venv/bin/python train/expert.py --run runs/expert --init-from runs/ppo \
    --simulations 128 --gen-threads 12 --learn-device mps
```

`train/sweep.py` runs a JSON spec of configurations and seeds, resumes unfinished runs and summarizes the results. The specs behind the results below are in `train/sweeps/`. Some start from clones in `runs/clones/`, which you must train first.

`train/expert.py` is *expert iteration*: search guided by the current network plays games, the network is trained toward the search's conclusions, and the cycle repeats. It is resumable. See [the results](#expert-iteration-4-player).

## Training the 1v1 game (MLX)

This pipeline trains GraphNet on `dcog1v1`. Games are played in C++ on the CPU, and learning runs in MLX on the GPU.

```bash
.venv/bin/pip install -r train/requirements.txt -r train/requirements-mlx.txt
```

`train/train_mlx.py` has these subcommands. The three trainers resume an existing `--run-dir`, and every field of their configuration is a flag.

| Subcommand | What it does |
|---|---|
| `train` | PPO on self-play |
| `az` | Search-guided training, in the style of AlphaZero |
| `distill` | Trains on positions labelled by another network |
| `bench` | Measures update throughput on synthetic data |

### PPO

```bash
.venv/bin/python train/train_mlx.py train --run-dir runs/1v1/ppo
```

- **Games:** 2048 per update by default. A quarter are against past snapshots, chosen with more weight on those the network beats less often. The rest are against itself.
- **Loss:** clipped policy loss on the two-part distribution, binary cross-entropy for the value head on lambda-returns, and an entropy bonus.
- **Reward:** win or loss, plus a VP-margin shaping term that decays to zero over the first 600 updates.
- **Run directory:** `checkpoint.safetensors` (network, optimizer, generator state, snapshot pool), `metrics.jsonl`, and `export/` and `pool/` with weights C++ can read.

### Search-guided training

```bash
.venv/bin/python train/train_mlx.py az --run-dir runs/1v1/az --init runs/1v1/ppo/checkpoint.safetensors --sims 200
```

Each iteration plays games with search in both seats, adds the positions to a replay buffer, trains on samples from it and exports the network for the next iteration.

- **Playout-cap randomization:** a quarter of the decisions get a full search (200 simulations, with Dirichlet noise at the root). The rest get a fast one (32). Only full searches give policy targets. By default both train the value head.
- **Targets:** the policy is trained by cross-entropy to the root visit distribution, and the value toward the game's outcome. `--value-mix` blends in the search's root value.

### Distillation from the jvstokes/catan network

[jvstokes/catan](https://github.com/jvstokes/catan) is an MIT-licensed project with its own engine, network and search for the same 1v1 game. Its published network can act as a teacher. The tools that use it need a local clone with its engine library (`engine/libcatan.so`) built and its weights present. Set `CATAN_THEIRS` to that clone.

```bash
export CATAN_THEIRS=/path/to/jvstokes-catan
.venv/bin/python tools/distill_label.py label --out data/distill/d1 --chunks 16 --games 256 --workers 2
.venv/bin/python train/train_mlx.py distill --run-dir runs/1v1/distill --data data/distill/d1 \
    --init runs/1v1/ppo/checkpoint.safetensors
```

**Labelling.** `distill_label.py` plays games in both engines in lockstep and labels each decision that has a choice with the teacher's move probabilities and chance of winning. The teacher sees only what the deciding player may know. Its 249 single actions are mapped onto this engine's `(type, arg)` steps. By default the teacher also picks the moves. Options add random moves, let a student network pick them (`--dagger` with `--student`), or label with the teacher's search.

**Training.** The loss is the KL divergence from the teacher's policy plus binary cross-entropy for the value, whose target is by default an equal mix of the outcome and the teacher's estimate. One game in 50 is held out whole for validation.

**Shards.** Each shard stores the replay log of its games, so positions can be re-encoded later without the teacher.

### Converting version 1 networks and data

Networks and shards made with version 1 graph features do not load directly in version 2 code.

```bash
.venv/bin/python tools/convert_graph_v1.py old.safetensors new.safetensors     # or old.bin new.bin
PYTHONPATH=build/python/bind .venv/bin/python tools/reencode_shards.py data/distill/d1 data/distill/d1_v2 --workers 4
```

- `convert_graph_v1.py` produces a network that computes what the old one did on every position. The added features start with zero weights. Optimizer state is not carried over, so the result starts new runs (`--init`) and cannot resume old ones.
- `reencode_shards.py` replays each shard's games. It checks every row against the stored one, including that the new features map back to the old ones bit for bit.
- `h2h.py` plays version 1 networks without conversion.

## Evaluation tools

| Tool | Purpose |
|---|---|
| `build/release/tools/catan_match` | Bots, MLP and tiles networks, and search with them, on paired boards |
| `train/evaluate.py` | PyTorch runs, checkpoints and clones, compared on the same boards |
| `train/paired_match.py` | Paired difference between two `catan_match --csv` files |
| `tools/h2h.py` | GraphNet players against jvstokes/catan players, or any two of them |
| `tools/web.py` | Play the 1v1 game against the bot in a browser, watch it, replay games |
| `tools/eval_server.py` | One GPU process that batches all `h2h.py` workers' evaluations of a jvstokes/catan network |
| `tools/dcog_diff.py` | Checks the `dcog1v1` rules against the jvstokes/catan engine |
| `tools/feature_diff.py` | Compares the graph features with the jvstokes/catan encoder |
| `infer/tools/graphnet_bench.cpp` | GraphNet throughput by batch size, thread count and backend |

### Matches: `catan_match`

`catan_match` reads weights exported from a PyTorch run. To export one, run this from `train/` with `../.venv/bin/python`:

```python
from evaluate import load_source
from catan_rl import export

_, net, _ = load_source("../runs/ppo")   # a run directory, checkpoint.pt or clone
export.write(net, "../w.tiles")
```

```bash
build/release/tools/catan_match net:w.tiles greedy 1000 --threads 4 --1v3         # the network's top move
build/release/tools/catan_match search:w.tiles:128 greedy 250 --threads 4 --1v3   # 128 simulations per move
```

Player names are `random`, `greedy`, `net:<weights>`, `net-sample:<weights>` and `search:<weights>:<simulations>[:key=value,...]`. Search options are `dets`, `c`, `temp`, `opp`, `leaf`, `share`, `values`, `chance`, `root`, `m`, `gscale`, the adaptive `stop`, `cap` and `close`, and the opening planner's `plan`, `pk`, `pn`, `pc`, `pt`, `pz` and `pmin`. GraphNet files are not supported here; use `h2h.py`.

Each board is played once per seat rotation (4 games, or 2 in 1v1) with the same dice. The result does not depend on `--threads`.

### Comparing PyTorch runs: `evaluate.py`

```bash
.venv/bin/python train/evaluate.py runs/ppo clone.pt --games 2000
```

This plays each source against 3 greedy bots, both sampling its moves and playing its top move, and reports paired differences from the first source. 2000 games give an interval of about ±2 points.

### Head-to-head 1v1 matches: `h2h.py`

```bash
.venv/bin/python tools/h2h.py run 'ours:runs/1v1/ppo/export/ckpt_001000.bin?sims=64&backend=blas' \
    theirs:checkpoint:weights/catan.safetensors --boards 200 --out runs/h2h/ppo.jsonl
.venv/bin/python tools/h2h.py summary runs/h2h/ppo.jsonl
```

With several workers, a match against their search evaluates their network in one shared process that batches the positions of all games. It plays the same games as separate workers (`--no-server`) and works best with about three workers per core; 1,000 games at 256 simulations take about 12 minutes on an M3 Pro instead of 44. Matches against their opening player do not use it.

This needs MLX and `CATAN_THEIRS`, as for distillation. Without `sims` the raw network plays. `theirs:full` is the other project's strongest player.

- **Pairing:** each board is played twice with the seats swapped and a shared random stream for chance.
- **Hidden cards:** neither player is shown the opponent's. The other project's players receive a copy of the game with the hidden cards redealt.
- **Luck-adjusted score:** at every chance event, a reference value network (by default the other project's published one) scores each possible outcome. The difference between the drawn outcome and the average is subtracted from the result. This is unbiased whatever the reference network, and usually has less variance than the raw score.
- **Intervals:** Wilson for win rates, and a bootstrap over board pairs for scores.

### Playing on catan.dcog.com: `ladder.py`

A client that lets a 1v1 player play on catan.dcog.com, as a guest or for your own account. **It is offline by default.** The site's terms ask for permission before an automated client connects, so `play` refuses to open a connection unless it gets both `--live` and a permission file, which you write by hand after the site has said yes. It has never been run against the real site.

```bash
# Offline: whole games against a stand-in site inside the process.
.venv/bin/python tools/ladder.py rehearse --games 2 --player 'ours:<net>.bin?sims=2048&stop=1&cap=4096&setup=8192&backend=blas&check=1&threads=4'
.venv/bin/python tools/ladder.py summary --rehearsal

# Online, only after the site's approval (caffeinate keeps a Mac awake):
caffeinate -i .venv/bin/python tools/ladder.py play --live --games 1
.venv/bin/python tools/ladder.py summary
```

The permission file is `runs/ladder/permission.json`. All these keys are required, unknown keys are refused, and the limits are enforced:

```json
{"site": "catan.dcog.com", "approved_by": "<who said yes>", "approved_on": "YYYY-MM-DD",
 "how": "<where the approval can be found>", "max_games": 20, "max_games_per_day": 5,
 "min_seconds_between_requests": 1}
```

It needs `CATAN_THEIRS` (it imports the other project's site client, `catan/dcog.py`) and a `catan_engine` with `Game.from_position`.

- **Hidden cards:** at every decision the client rebuilds our `Game` from what the site has shown: the board, our cards and the public moves. The opponent's development cards and the deck in it are placeholders that no player reads. If the site hides what the opponent discards, the opponent's hand becomes an estimate, and those decisions are counted as `guessed_hands`.
- **Manners:** a User-Agent that says it is a bot (your address only with `--contact`), one game at a time, at least 1 s between requests, `Retry-After` honoured, growing pauses after errors. It stops at once on a 401 or 403.
- **Stopping:** Ctrl-C once, or `touch runs/ladder/STOP`, stops after the current game. A second Ctrl-C leaves at once.
- **Resuming:** after a crash or a sleep, run the same command. The site names the running game, and the saved responses restore its history. The client never resigns. If it cannot go on, it says so, with the time left before the site's idle timeout.
- **Records:** `runs/ladder/live/games/<id>/` holds every response, each decision with the search's evaluation, and the result. `summary` prints games, wins and a Wilson interval.

#### Ranked games for your own account

`--account NAME` plays for the account you are signed in to. It is a separate choice with a separate permission: the site must have agreed to a bot playing **ranked games on that account**, and the permission file must say so with one more key, `"ranked_account": "NAME"`. A file without it still allows guest games, and only those. The account's name or profile should also say that a bot plays on it; the client reminds you.

You sign in yourself, in your own browser. The client never asks for a password, opens a sign-in page, creates an account or reads a browser's cookies. It uses only the session you put in a private file:

1. Ask the site, together with the permission, how a bot should authenticate. If it gives out tokens, use one instead of the browser's session.
2. Sign in on the site in your browser. Copy the value of its session cookie from the browser's developer tools (Application or Storage, then Cookies). The cookie's name is not known here.
3. Create the file, then type or paste into it in an editor, so that the session never appears in a command:
   ```bash
   mkdir -p -m 700 ~/.catan-ladder && (umask 077; touch ~/.catan-ladder/session.json)
   nano ~/.catan-ladder/session.json
   ```
   ```json
   {"site": "catan.dcog.com", "account": "NAME", "method": "cookie", "cookies": {"<cookie name>": "<value>"}}
   ```
   For a token in a request header: `"method": "header", "header": "<name>", "value": "<the whole value>"` instead of `"cookies"`.
4. Check the sign-in without starting a game, then play one:
   ```bash
   .venv/bin/python tools/ladder.py play --live --account NAME --games 0
   caffeinate -i .venv/bin/python tools/ladder.py play --live --account NAME --games 1
   .venv/bin/python tools/ladder.py summary
   ```

**The session file is as sensitive as your password:** whoever has it is signed in as you. Do not share, sync or commit it. To revoke it, sign out on the site (everywhere, if it offers that), then delete the file. Deleting the file alone does not end the session.

- **The file:** refused unless it is yours, has mode 600, is not a link and, inside a git repository, is ignored. `--session FILE` names another place. If the site renews the cookie, the client updates the file.
- **Where the session goes:** only to `https://catan.dcog.com`. No redirect is followed. It is removed from everything the site answers before that is logged or saved, as are e-mail addresses and every field of the user except the username and rating.
- **Who is signed in:** the site must name exactly `NAME` before every game and again right after its start. If the session ends in mid-game, the client stops and says how long the game can still be resumed. It never goes on as a guest and never starts a second game. A game you started yourself on the account is left alone, so do not play on the account by hand while the bot does.
- **Ranking:** `result.json` keeps what the site says about it (`rankedEligible`, `ratingDelta`, and any similar field). After a game the site does not mark as ranked, the client stops.
- **Every game counts:** `summary` prints for each account the games started, won, lost and without a result, a Wilson interval over all games started, and the rating changes. The permission's limits count guest and account games together.

`tools/ladder_sim.py` is the stand-in site, built from the other project's client and its tests. What the real site does beyond those is unknown.

### Playing in the browser: `web.py`

```bash
.venv/bin/python tools/web.py            # then open the address it prints; Ctrl-C stops it
```

This is the 1v1 game against a GraphNet player (`--net`, by default `runs/h2h/distill2_v2.bin`). It needs a current build of the Python module and runs offline, on this computer only.

| Strength | Player options (`h2h.py`) |
|---|---|
| Quick | `sims=64&stop=1` |
| Strong | `sims=256&check=1` |
| Full | `sims=2048&stop=1&cap=4096&setup=8192&check=1` |

On an M3 Pro a searched move takes about 0.01 s at quick, 0.14 s at strong and 0.4 s at full (0.7 s, at most 1.1 s, for an opening placement). The page shows the bot's moves at least half a second apart (`--pace`). The move check splits its positions over CPU threads (`--threads`, default 6); running them on the GPU through `eval_server.py` was no faster.

- **Insight** (off at first) shows the bot's chance to win over the game, the moves its last search considered, whether the move check changed its move, and hints for your own move.
- **Watch** plays the bot against itself or the greedy bot, with pause, single moves and three speeds.
- **Saved games:** a finished game is saved in `runs/web/games` as its seed, moves and the bot's thoughts, and can be stepped through. An unfinished game lasts as long as the server.
- **Hidden cards:** the bot does not see your development cards, and the page is not sent the bot's until the game is over. During a game the win chance is therefore the network's estimate from what you can see, and the bot's considered moves leave out unplayed development cards. "Count cards" shows the bot's resources, which both players can work out from what they have seen.

### Checks against the jvstokes/catan engine

```bash
PYTHONPATH=build/python/bind .venv/bin/python tools/dcog_diff.py --src "$CATAN_THEIRS/engine/catan.cpp" --games 2000
PYTHONPATH=build/python/bind .venv/bin/python tools/feature_diff.py --positions 2000
```

`dcog_diff.py` plays random games in both engines and compares the legal moves, the chance distributions and the full state after every move. When the variant was added, it found no mismatch in 23,000 games (41.5M steps).

`feature_diff.py` compares every feature the two encoders share. On 30,000 positions all corner, edge and tile features matched. Two global features differ by design: `last_roll` (the other encoder keeps the previous turn's roll until the next one) and `free_roads` (its count goes stale when Road Building ends early). A few belief-based features can differ on rare positions, because this encoder uses one extra public fact about the opponent's possible VP cards.

## Results

In a 4-player game a player no better than its opponents wins 25%. In 1v1 it wins 50%. Intervals are 95%. The networks named here are local outputs and are not in the repository.

### Learning the 4-player game

**Against 3 random bots.** The untrained network wins about 26%. After 100 updates, over 3 seeds (`algos-vs-random.json`, 200-game evaluations):

| Algorithm | Win rate |
|---|---|
| REINFORCE | 76.0% ± 4.0 |
| Actor-critic: a learned estimate of each position's chance of winning | 77.5% ± 1.0 |
| GAE: scores each move by how that estimate changed after it | 79.7% ± 2.4 |
| PPO: reuses each batch for several clipped gradient steps | 95.7% ± 0.8, past 80% by update 20-30 |

A single 200-game evaluation has an interval of about ±6 points at 75%, and ±1.5 at 2%.

**Against 3 greedy bots, from scratch**, PPO makes little progress:

- Rewarded only for winning, it never wins and so learns nothing.
- Rewarded by victory points, it climbs from 2.4 to 4.8 VP but wins only 1-2% (best of a 2-seed sweep over learning rate and batch size). An entropy bonus did not help.
- In a self-play league it learns from wins alone. In 300 updates it reaches 80-91% against random bots and about 3 times the greedy wins of training against greedy bots, which is still only 1-4%.

**Tiles network or MLP.** The tiles network learns as fast per update and generalizes better to unseen boards. It costs about 2.4 times the CPU per update, and about 1.8 times per decision when games are played in C++.

**From a clone of the greedy bot**, PPO rewarded only for winning passes the bot. All rows use the tiles network against 3 greedy bots:

| Player | Sampled move | Top move | Games |
|---|---|---|---|
| Clone from a dataset (84.6% of held-out moves match) | 9.2% | 14.3% | 2000 each |
| PPO from it, 128 games per update, 1000 updates, 2 seeds (`clone-tiles-ppo.json`) | 26.9%, 25.2% | 28.6%, 27.1%; pooled 27.9% [26.5, 29.3] | 2000 per seed |
| Clone trained online (89.6% match) | 14.1% | 20.2% | not recorded |
| PPO from it, 128 games per update, 2 seeds (`online-clone-ppo.json`) | | 29.4-29.5% | 2000 per seed |
| The same with an entropy bonus | | 29.6-30.6% | 2000 per seed |
| PPO from it, **512 games per update**, 300 updates, 2 seeds | 35.4%, 34.4% | **37.8%, 38.3%** | 2000 per seed |

- The first PPO run reached about 24% by update 350 in its own evaluations and stayed there through update 1000.
- The runs with 512 games per update gained 9 to 10 points over the previous best on the same boards, and left each greedy bot at about 21%. Rewarding only wins gives a noisy signal, and averaging 4 times the games per step finds edges that 128 games cannot.
- A league started from that network (`league-from-ppo.json`: 25% or 50% greedy seats, the rest past snapshots, 300 updates, 2 seeds) did not improve it. It scored 35.6-38.0% top move against greedy bots, 0 to 3.5 points below its start, and about 25% against its own snapshot from 50 updates earlier.

### Search

These are 4-player results, with a network from the 512-game setting above, trained on to update 600 (local run `ppo512_s1_u600`), against 3 greedy bots on boards from 1 upward, in every seat. "Paired" is the difference from the network's top move on the same boards and seats, with its interval clustered by board. Times are per move with a choice, on 4 threads of an M3 Pro unless noted.

| Player | Games | Win % | vs top move, paired | ms / move | Forward passes / move |
|---|---|---|---|---|---|
| Network, sampled move | 4000 | 37.2 [35.7, 38.7] | -0.7 ± 1.7 | 0.03 | 1 |
| Network, top move | 4000 | 37.9 [36.4, 39.4] | | 0.03 | 1 |
| Search, 32 simulations | 4000 | 42.6 [41.1, 44.1] | +4.7 ± 1.7 | 4.7 | 125 |
| Search, 128 | 2000 | 44.8 [42.6, 46.9] | +6.5 ± 2.5 | 17.0 | 496 |
| Search, 512 (time on 8 threads; 54.5 ms on 2) | 1000 | 45.5 [42.4, 48.6] | +8.0 ± 3.7 | 66.5 | 1972 |
| Search, 128, opponents drawn from the network's policy | 1000 | 45.5 [42.4, 48.6] | +8.0 ± 3.4 | 37.1 | 994 |
| Search, 128, opponents played by the greedy bot (exploits the opponent) | 1000 | 47.0 [43.9, 50.1] | +9.5 ± 3.6 | 5.9 | 121 |

**Choosing the settings.** The next table uses 32 simulations and 1000 games per row on boards 100001-100250, so that the table above is not tuned on its own boards. The network is an earlier one (`clone-tiles-ppo`, seed 0, top move 30.5%).

| Change | Win % | vs top move, paired |
|---|---|---|
| c_puct 2 / 1 / 0.5 / 0.25 | 31.8 / 31.7 / 32.9 / 33.2 | +1.3 / +1.2 / +2.4 / +2.7 |
| c_puct 0.1 / **0.05** / 0.02 / 0.01 | 34.5 / **36.0** / 32.6 / 27.4 | +4.0 / **+5.5** / +2.1 / -3.1 (± 3.5) |
| Determinizations 1 / 8 / 32 (c 0.05) | 36.5 / 36.0 / 35.3 | +6.0 / +5.5 / +4.8 |
| Greedy-rollout leaves instead of the value head, c 0.5 / 0.05 | 34.6 / 22.6 | +4.1 / -7.9 |
| Leaf values divided by their sum, c 0.5 | 32.7 | +2.2 (value head alone: +2.4) |
| Opponents drawn from the policy, c 0.1 / 0.05; at 128 simulations | 35.0 / 34.9; 36.8 | +4.5 / +4.4; +6.3 (max^n at 128: +5.3) |
| Opponents played by the greedy bot (exploitation), c 0.05 | 36.5 | +6.0, at 1.2 ms a move |

What these show:

- **The exploration constant must be small.** The value head predicts a discounted chance of winning, mostly 0.05 to 0.5, so good and bad moves differ by hundredths. At the usual 1-2, search barely leaves the network's priors. Below 0.02 it trusts single noisy evaluations. On the stronger network, c = 0.05, 0.1 and 0.25 give +2.6, +1.8 and +2.7.
- **Rollout leaves need a larger constant**, because they score 0 or 1.
- **The number of determinizations does not matter at these budgets.** The searcher's own observation, priors and value are the same in every deal. Only the opponents' cards change.
- **More simulations add little beyond 32-128.** 512 is within noise of 128, at 3-4 times the time.
- **Modelling opponents exactly as the greedy bot adds at most a few points, within noise.** It measures exploitation rather than strength. It is faster because greedy moves need no forward pass.
- **Drawing opponents' moves from the policy is as good as max^n, at twice the cost.** It reads the value head only where the searcher is to move, as in training.

### Expert iteration (4-player)

`train/expert.py` tried to move search's gain into the network itself. **It did not work: the raw network did not absorb search's roughly 5 points.**

**Method.** Each iteration, search guided by the current network plays games against 3 greedy bots on training boards (seeds from 40,000,000, never the evaluation boards). At every searched decision it records the observation, the mask and the root visit distribution. The network then trains on the newest 3 iterations: the policy by cross-entropy to the visits, the value head toward the discounted outcome (gamma 0.99, the PPO critic's scale, so that c = 0.05 stays calibrated). Settings: Adam at 1e-4, 2 passes, batches of 1024, on an Apple GPU, starting from `ppo512_s1_u600`.

**Measurement.** The raw network plays its top move on 2000 paired boards (`evaluate.py`). Search uses 32 simulations on 1000 boards × 4 seats (`catan_match --1v3`, paired by `paired_match.py`). Differences are from the starting network. "Agree" is how often the network's top move is the move search played, on 100 held-out games of that iteration, before and after training.

| Iteration | Targets | Games | Raw, top move | vs start, paired | Search, 32 | vs start, paired | Agree, before → after | Time (games + training) |
|---|---|---|---|---|---|---|---|---|
| Start | | | 39.1% | | 42.6% | | | |
| 1 | 128 sims | 4000 | 38.0% | -1.1 [-3.2, +1.0] | 43.4% | +0.8 ± 1.7 | 88.9 → 88.9 | 855 s (11 threads, shared) + 7 s |
| 2 | 128 sims | 4000 | 37.6% | -1.5 [-3.8, +0.8] | 42.0% | -0.6 ± 1.7 | 84.5 → 85.2 | 523 s + 14 s |
| 3 | 128 sims | 4000 | 37.4% | -1.8 [-4.0, +0.5] | 41.0% | -1.6 ± 1.7 | 80.6 → 81.2 | 519 s + 23 s |
| 1 (fresh run) | 512 sims | 3000 | 37.8% | -1.4 [-3.6, +0.8] | 44.0% | +1.4 ± 1.7 | 85.3 → 86.1 | 1332 s + 7 s |
| 2 | 512 sims | 3000 | 37.5% | -1.7 [-4.0, +0.6] | 42.8% | +0.1 ± 1.9 | 78.6 → 80.1 | 1210 s + 10 s |

Repeated iterations drift slightly down, though no single step is outside noise.

- **Training sharpens the policy but does not change its decisions.** The KL divergence to the search targets falls by about 40% on held-out games (0.28 to 0.17 in iteration 1), yet the top move matches search's no more often (89%).
- **Only about half of the disagreement is learnable, and the network does not learn it.** At 128 simulations, search agrees with itself on another seed 95% of the time, so only about 6 of the 11 points of disagreement could be learned. On 230k decisions, 4-10 passes at learning rates from 1e-4 to 1e-3 give 88.3-89.3% held-out agreement.
- **Each iteration's search disagrees more with the network guiding it:** agreement before training goes from 89% to 85% to 81%.
- **The two heads interfere through the shared trunk.** Training only the value head raises the policy's KL from 0.28 to 0.51 and drops agreement to 84%. Training only the policy raises the value error from 0.079 to 0.122. Neither moves search at 32 simulations beyond noise (-0.7 and -1.2 ± 1.7).
- **The PPO critic was already about as good as these outcomes allow.** Its held-out squared error is 0.079 before training and 0.077-0.078 after, and the same with the search's root value mixed in (`--value-mix`).
- **Targets from 512 simulations did not change the picture.**

The likely cause is a weak signal: a 1-in-10 change of decision over about 200k positions per iteration, against the 300k PPO games behind the network. A version that works probably needs far more searched data per iteration, or training only on the decisions where search disagrees.

### 1v1 against jvstokes/catan

These matches use `h2h.py` on `dcog1v1`, and scores are for this project's player. "Their network" is the published checkpoint playing its raw policy, not the project's full player. The distilled networks learned from that same checkpoint.

| This project's player | Opponent | Games | Raw win rate | Luck-adjusted score |
|---|---|---|---|---|
| PPO network, update 2000 | Their network | 400 | 35.0% | 36.5% [33.1, 39.9] |
| Distilled network | Their network | 400 | 51.5% | 48.0% [45.0, 50.9] |
| The same, 4.5M more labelled positions | Their network | 400 | 52.0% | 47.6% [44.7, 50.5] |
| Distilled network + search, 64 simulations | Their network | 200 | 57.0% | 61.7% [56.5, 67.1] |
| Distilled network + search, 256 simulations | Their network + their search, 256 simulations | 100 | 50.0% | 56.7% [50.8, 62.6] |
| The same, version 2 features | Their network + their search, 256 simulations | 3500 | 52.6% | 53.0% [51.9, 54.0] |
| The same + move check (`check=1`) | Their network + their search, 256 simulations | 2500 | 59.0% | 59.5% [58.3, 60.7] |
| Strongest search, no move check | Their full player | 200 | 49.0% | 49.2% [44.8, 53.6] |
| **Strongest search + move check** | **Their full player** | **400** | **55.8%** | **54.8% [51.6, 58.1]** |

- The distilled network started from the PPO run (update 2010) and trained for 2 epochs on 8.9M labelled positions, to a held-out KL divergence of 0.055.
- The raw distilled network is about level with its teacher, and more labels did not help.
- With search it beats the teacher's raw policy. That is not a like-for-like comparison.
- At equal simulations the 100-game match was too short to show an advantage; the 3500-game match shows a small one.
- **With the move check, this project's player beats the other project's full player:** 223 games to 177. The player, the boards, the number of games and the criterion were fixed beforehand, and the score was read once.
- "Strongest search" is `sims=2048&stop=1&cap=4096&setup=8192`. With six games running at once, a decision took 0.9 s, against 4.8 s for their full player.
- The move check evaluates about 17 times as many positions per decision as the 256-simulation search it was added to. Whether it beats a plain search of equal cost has not been tested in games.

The first five rows used version 1 graph features, the others version 2.

**The search options**, measured with the distilled network (converted to version 2 features) against the same network at a fixed 64 simulations:

| Setting | Evaluations | Measured on | Score |
|---|---|---|---|
| `stop=1&cap=128&close=0.3` | 63 per decision, as the fixed search | 1000 games | 51.8% luck-adjusted [50.0, 53.5] |
| Opening planner (`plan=1`), 11,100 evaluations per setup | 43 times the plain setup's | 474 boards | 52.4% ± 0.8 |
| Plain search, 2770 simulations in the setup only | the same as the planner | the same boards | 52.3% ± 0.8 |
| Plain search, 1072 simulations in the setup only | 4,300 per setup | 149 boards | 52.0% ± 1.2 |

- The setup rows play each board's opening twice with the seats swapped, then score both finished setups with 32 playouts by their network's raw policy, from which ours was distilled.
- **The planner is no better than a plain search given the same evaluations** (difference +0.1 ± 0.9 points). Both beat 64 simulations in the setup.
- `stop=1` alone plays the same moves with 38% fewer evaluations.

## Tests and CI

```bash
cmake --preset debug  && cmake --build --preset debug  && ctest --preset debug
cmake --preset asan   && cmake --build --preset asan   && ctest --preset asan    # sanitizers + invariant checks
cmake --preset python && cmake --build --preset python && ctest --preset python  # adds the Python module's tests
.venv/bin/python -m pytest train/tests -q                                        # trainers
```

| Kind of test | What it checks |
|---|---|
| Fuzz (`test_fuzz`) | Invariants after every step, legal moves against an independent reference implementation, replay determinism. `CATAN_FUZZ_GAMES` sets the number of games (default 30) |
| Golden replays | Whole games and encodings are pinned by hash, so any change in play or layout shows up |
| Leak tests | Redealing hidden cards changes neither the encodings nor the search |
| Site client (`test_ladder`) | Rebuilt games equal the stand-in site's true game at every decision; every failure, stop and permission rule. Fails if a socket is opened |
| Account play (`test_ladder_account`) | Every refusal of a session, file or permission, and a session that ends in mid-game. A planted session never appears in any output, file or request to another host |
| Parity | C++ and MLX networks against PyTorch; fused Metal kernels against plain MLX |
| Thread independence | The same matches, rollouts and self-play for any thread count |

Tests skip when something they need is missing: MLX, an Apple GPU, the `graphnet_eval` tool or a jvstokes/catan clone. The two engine comparisons run under `ctest --preset python` if `CATAN_DCOG_LIB` points to a built reference library.

CI (`.github/workflows/ci.yml`) runs:

- the C++ tests in debug and under ASan/UBSan, with GCC 14 and Clang 18 on Ubuntu and Apple Clang on macOS;
- a 10,000-game fuzz in the `checked` build;
- the Python module's tests and the trainer tests on Ubuntu and macOS. MLX and the reference clone are not installed there, so those tests are skipped.

## Status

| Area | State |
|---|---|
| Rules, belief, encoders, bots, matches, Python module | Done for both variants |
| 4-player training | The best raw network wins 39% against 3 greedy bots, and about 45% with search. Expert iteration did not raise the raw network |
| 1v1 training | PPO, distillation and search-guided training are implemented. The best raw network is about level with the jvstokes/catan network |

Not done:

- Trading between players.
- GPU inference from C++. Self-play runs its networks on the CPU.
- The separate C++ self-play process that exchanges files with the trainer, planned in `DESIGN.MD`. Games are generated in the trainer's own process.
- GraphNet weights in `catan_match`.

## More documentation

- [DESIGN.MD](DESIGN.MD): system design and diagrams, with what is built and what is planned
- [OVERVIEW.MD](OVERVIEW.MD): prior work (Settlers-RL), and what this project borrows or changes
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md): code adapted from jvstokes/catan, and its licence
