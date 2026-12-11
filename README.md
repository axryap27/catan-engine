# catan-engine

A fast C++20 engine for 4-player Settlers of Catan, built to train a game-playing AI through self-play with PPO (reinforcement learning) and (maybe?!) MCTS.

Player-to-player trading is turned off for now; bank and port trades work normally.

## Performance

Apple M3 Pro (6 performance + 6 efficiency cores), native arm64 Release build:

| Metric | Random play | Greedy bot play |
|---|---|---|
| Throughput, 1 thread | 8.3M decisions/s | 1.8M decisions/s |
| Throughput, 12 threads | **72M decisions/s, 43k games/s** | 15M decisions/s, 33k games/s |
| Scaling, 4 / 8 threads | 3.87x / 6.80x | 3.88x / 6.82x |
| Decision latency p50 / p99 / p99.9 | ≤42 ns / 2.3 µs / 5.2 µs | 458 ns / 2.2 µs / 2.8 µs |
| Encoding an observation + mask, p50 / p99 | 250 ns / 375 ns | 250 ns / 417 ns |

A decision is one call to find the legal moves, choose one, and apply it. Dice rolls, card draws, and steals count as decisions too. Random play gives long games (about 340 turns); greedy play gives realistic ones (about 78 turns, p99 372 µs per game). Replays are deterministic and do not depend on the number of threads or the CPU architecture (arm64 and x86-64 give identical games). My Mac clock ticks every 41 ns, which _limits latency precision_.

## Getting started

Requires CMake 3.24+, Ninja, and a C++20 compiler (Clang or GCC 14). On Apple Silicon with an Intel Homebrew CMake (`/usr/local/bin/cmake`), add `-DCMAKE_OSX_ARCHITECTURES=arm64` to the configure step, or the binaries run under Rosetta at about two-thirds speed.

```bash
cmake --preset release && cmake --build --preset release

build/release/tools/catan_sim 42 --board                # play one random game, print events + final board
build/release/tools/catan_match greedy random 250       # match over 250 seeds, win rates with 95% CIs
build/release/tools/catan_bench 50000 --sweep           # throughput and scaling across threads
build/release/tools/catan_bench 20000 --policy greedy --latency   # per-decision latency percentiles
build/release/tools/catan_bench 20000 --encode --latency          # adds belief tracking + encoding
```

Tests:

```bash
cmake --preset debug && cmake --build --preset debug && ctest --preset debug
cmake --preset asan && cmake --build --preset asan && ctest --preset asan   # sanitizers + invariant checks
```

Python bindings and playing in the terminal (numpy + pytest in a local venv; the `python` preset uses `.venv`):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
cmake --preset python && cmake --build --preset python && ctest --preset python
PYTHONPATH=build/python/bind .venv/bin/python bind/python/play.py --seed 7   # you vs 3 greedy bots
```

```python
import catan_engine as ce
g = ce.Game(seed=1)
g.legal_actions()            # [(type, arg), ...]
g.step(*g.greedy_action())   # events
g.observation(), g.mask()    # uint8 network input for the player to move
print(g.render(observer=0))  # ASCII board + what seat 0 can see
envs = ce.VecGames(256)      # batched games for training: observe() / step(types, args)
```

The API is documented in `bind/python/catan_engine.pyi`.

The trainer (`train/catan_rl/`, PyTorch): the policy network, its masked move distribution, win-rate matches, and one training loop with resumable checkpoints that runs each algorithm: REINFORCE, actor-critic, actor-critic with GAE, and PPO, against bots or in a self-play league (past snapshots of the network mixed with bots). `train/imitate.py` clones the greedy bot by behavior cloning (supervised on its recorded decisions, held out by board, or `fit --online` on games generated while training) so RL can start from a policy that already wins games (`--init-from`, which also takes a run directory or `checkpoint.pt`: weights only, a fresh run; a REINFORCE checkpoint can't start a critic run). `train/evaluate.py` evaluates run directories, checkpoints or clones on the same fresh boards (sampling and top move, with a paired comparison); `--eval-deterministic true` makes training evaluate the top move too. `train/sweep.py` runs many training runs in parallel from a JSON spec and summarizes them.

With `--rollout cpp` the games are played in C++ instead of the Python loop: the engine, belief tracking, encoding, the network's forward pass (the MLP's or, with `--arch tiles`, the attention-over-tiles network's), sampling and the bots all run in `ce.rollout`, which plays whole games on `--rollout-threads` threads (default 6) and hands back the same training data. The games are the same kind (same boards, bots and move distribution) with other random draws, and do not depend on the thread count, so resuming stays exact. The C++ networks compute torch's logits to float rounding (about 1e-6), so PPO's first ratio is 1.

```bash
.venv/bin/pip install -r train/requirements.txt
.venv/bin/python -m pytest train/tests -q
.venv/bin/python train/train.py reinforce --run runs/reinforce --updates 100   # REINFORCE vs random bots
.venv/bin/python train/train.py ppo --run runs/ppo --threads 1                 # PPO vs random bots
.venv/bin/python train/train.py ppo --run runs/league --opponent league --threads 1  # self-play league
.venv/bin/python train/train.py ppo --run runs/ppo --threads 1 --learn-device mps  # play on the CPU, learn on an Apple GPU
.venv/bin/python train/train.py ppo --run runs/ppo-cpp --rollout cpp --threads 1  # games played in C++
.venv/bin/python train/train.py ppo --run runs/tiles --arch tiles --rollout cpp --init-from clone.pt --opponent greedy --learn-device mps
.venv/bin/python train/imitate.py collect --games 2000 --out d.npz             # greedy bots' decisions
.venv/bin/python train/imitate.py fit --data d.npz --out clone.pt              # clone them; then train.py ... --init-from clone.pt
.venv/bin/python train/imitate.py fit --online --arch tiles --device mps --steps 40000 --out clone.pt   # no dataset: fresh greedy games while training, on the GPU
.venv/bin/python train/evaluate.py runs/ppo__seed0 clone.pt --games 2000     # sampling and top-move play vs 3 greedy bots, paired across sources
.venv/bin/python train/sweep.py run SPEC.json                                  # 6 runs at a time, 1 thread each
```

**RL progress.** Every training number below comes from a spec in `train/sweeps/` (200-game evaluations unless noted; a 95% interval is about ±6 points at 75%, ±1.5 at 2%). Against 3 random bots, the untrained network wins about 26% (chance is 25%). After 100 updates, over 3 seeds: REINFORCE 76.0% ± 4.0, actor-critic (a learned estimate of each position's chance of winning) 77.5% ± 1.0, GAE (scoring each move by how that estimate changed right after it) 79.7% ± 2.4, and PPO, which reuses each batch for several clipped gradient steps, 95.7% ± 0.8, past 80% by update 20-30. Against 3 greedy bots, PPO rewarded only for winning never wins, so it learns nothing; rewarded by victory points it climbs from 2.4 to 4.8 VP but wins only 1-2% (best of a 2-seed sweep over learning rate and batch size; an entropy bonus didn't help). In a self-play league, where each opponent seat is a greedy bot or a past snapshot of the network, PPO learns from wins alone: in 300 updates it reaches 80-91% against random bots and about 3x the greedy wins of training against greedy bots alone, still only 1-4%. An attention-over-tiles network (`--arch tiles`, 270k weights against the MLP's 728k) learns as fast per update and generalizes better to unseen boards, at about 2.4x the CPU cost per update (in C++ its games cost about 1.8x the MLP's per decision). Starting from a clone of the greedy bot gets past it. Behavior cloning (`train/imitate.py`) gives a tiles network that picks greedy's move on 84.6% of held-out decisions and wins 9.2% against 3 greedy bots (14.3% playing its top move; 2000 games each). PPO from that clone, rewarded only for winning, rises to about 24% by update 350 and holds there through update 1000, over 2 seeds (`clone-tiles-ppo.json`; 25% is parity, since the network plays every seat equally often). On 2000 fresh boards per seed, the final networks win 26.9% and 25.2% sampling their moves, and 28.6% and 27.1% playing their top move: 27.9% [26.5, 29.3] pooled, a small but clear edge over greedy. Online cloning (`fit --online`: fresh greedy games streamed while training on the GPU) raises the clone itself to 89.6% match and 14.1% / 20.2% wins; PPO from it (`online-clone-ppo.json`, 2 seeds per setting, scored by `train/evaluate.py` on 2000 paired boards): with 128 games per update it ends at 29.4-29.5% playing its top move (an entropy bonus: 29.6-30.6%, no clear gain), but with 512 games per update it reaches **37.8% and 38.3% top move** (35.4% and 34.4% sampling) in 300 updates: +9 to +10 points over the previous best on the same boards, with each greedy bot down to about 21%. Bigger batches matter once the start is competent: the win-only signal is noisy, and averaging 4x the games per step finds edges 128 games can't. A self-play league started from that net (`league-from-ppo.json`: 25% or 50% greedy seats, the rest past snapshots, 300 updates, 2 seeds) did not improve it: 35.6-38.0% top move against greedy, 0 to 3.5 points below its start, and about 25% against its own snapshot from 50 updates earlier.

CI runs the tests with GCC and Clang on Linux and macOS, under ASan/UBSan, plus a 10,000-game fuzz that cross-checks every legal move against an independent reference implementation.

## Architecture

```
core      rules, game state, legal moves                       done
belief    what each player knows about hidden cards             done
eval      baselines (random, greedy) and paired-seed matches    done
encode    game state -> neural network input                    done
bind      Python bindings and a text view of the board           done
train     RL trainer (REINFORCE ... PPO), sweeps (Python)        in progress
infer     runs the trained model from C++                       MLP, tiles net, sampling done
selfplay  plays many games in parallel, writes training data    batched rollout done (in memory)
search    look-ahead search (evaluation only)
```

## What's left

The game engine, hidden-card tracking, baselines, the network's input encoding, the Python bindings, and the policy network are done. REINFORCE, actor-critic, GAE and PPO train against random and greedy bots, or by self-play in a league, with games played from Python or in C++ (`--rollout cpp`, either network). The network now beats the greedy bot (38% against 25% parity). TODO: widen that margin; then the rest of the C++ pipeline (batched inference, self-play writing training data to files).

## Docs

- `DESIGN.MD`: system design and diagrams
- `OVERVIEW.MD`: prior work (Settlers-RL) and what we borrow or change
