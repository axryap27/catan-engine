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
build/release/tools/catan_match net:w.tiles greedy 1000 --threads 4 --1v3      # a network's top move
build/release/tools/catan_match search:w.tiles:128 greedy 250 --threads 4 --1v3   # look-ahead search
build/release/tools/catan_bench 50000 --sweep           # throughput and scaling across threads
build/release/tools/catan_bench 20000 --policy greedy --latency   # per-decision latency percentiles
build/release/tools/catan_bench 20000 --encode --latency          # adds belief tracking + encoding
build/release/tools/catan_match greedy random 250 --variant dcog1v1 # 1v1 dcog rules, both seats per seed
```

Rules variants (`core/include/catan/variant.h`): `standard` (the default, 4 players) and `dcog1v1`, the catan.dcog.com ranked 1v1 game (15 VP, friendly robber, balanced dice, 3000-action cap; `notes/dcog-rules.md` lists every difference and its source). `tools/dcog_diff.py` checks the variant move by move against the jvstokes/catan engine. `tools/h2h.py` plays our players (GraphNet raw or with search, greedy) against the jvstokes/catan players through the same bridge (`tools/dcog_bridge.py`): paired boards with seats swapped, shared dice, luck-adjusted scores, opponents' hidden cards never visible (see its docstring; needs `ce.GraphPlayer`). The GraphNet's input layout is `encode/include/catan/graph_encode.h`, now at version 2: `tools/convert_graph_v1.py` converts version 1 networks, `tools/reencode_shards.py` re-encodes distillation shards, and `h2h.py` plays version 1 networks unconverted.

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
.venv/bin/python train/expert.py --run runs/expert --init-from runs/clones/ppo512_s1_u600 --simulations 128 --gen-threads 12 --learn-device mps   # expert iteration (resumable)
```

**RL progress.** Every training number below comes from a spec in `train/sweeps/` (200-game evaluations unless noted; a 95% interval is about ±6 points at 75%, ±1.5 at 2%). Against 3 random bots, the untrained network wins about 26% (chance is 25%). After 100 updates, over 3 seeds: REINFORCE 76.0% ± 4.0, actor-critic (a learned estimate of each position's chance of winning) 77.5% ± 1.0, GAE (scoring each move by how that estimate changed right after it) 79.7% ± 2.4, and PPO, which reuses each batch for several clipped gradient steps, 95.7% ± 0.8, past 80% by update 20-30. Against 3 greedy bots, PPO rewarded only for winning never wins, so it learns nothing; rewarded by victory points it climbs from 2.4 to 4.8 VP but wins only 1-2% (best of a 2-seed sweep over learning rate and batch size; an entropy bonus didn't help). In a self-play league, where each opponent seat is a greedy bot or a past snapshot of the network, PPO learns from wins alone: in 300 updates it reaches 80-91% against random bots and about 3x the greedy wins of training against greedy bots alone, still only 1-4%. An attention-over-tiles network (`--arch tiles`, 270k weights against the MLP's 728k) learns as fast per update and generalizes better to unseen boards, at about 2.4x the CPU cost per update (in C++ its games cost about 1.8x the MLP's per decision). Starting from a clone of the greedy bot gets past it. Behavior cloning (`train/imitate.py`) gives a tiles network that picks greedy's move on 84.6% of held-out decisions and wins 9.2% against 3 greedy bots (14.3% playing its top move; 2000 games each). PPO from that clone, rewarded only for winning, rises to about 24% by update 350 and holds there through update 1000, over 2 seeds (`clone-tiles-ppo.json`; 25% is parity, since the network plays every seat equally often). On 2000 fresh boards per seed, the final networks win 26.9% and 25.2% sampling their moves, and 28.6% and 27.1% playing their top move: 27.9% [26.5, 29.3] pooled, a small but clear edge over greedy. Online cloning (`fit --online`: fresh greedy games streamed while training on the GPU) raises the clone itself to 89.6% match and 14.1% / 20.2% wins; PPO from it (`online-clone-ppo.json`, 2 seeds per setting, scored by `train/evaluate.py` on 2000 paired boards): with 128 games per update it ends at 29.4-29.5% playing its top move (an entropy bonus: 29.6-30.6%, no clear gain), but with 512 games per update it reaches **37.8% and 38.3% top move** (35.4% and 34.4% sampling) in 300 updates: +9 to +10 points over the previous best on the same boards, with each greedy bot down to about 21%. Bigger batches matter once the start is competent: the win-only signal is noisy, and averaging 4x the games per step finds edges 128 games can't. A self-play league started from that net (`league-from-ppo.json`: 25% or 50% greedy seats, the rest past snapshots, 300 updates, 2 seeds) did not improve it: 35.6-38.0% top move against greedy, 0 to 3.5 points below its start, and about 25% against its own snapshot from 50 updates earlier.

**Search.** `search/` adds look-ahead at evaluation time: information-set MCTS (one tree over what the searcher can tell apart, its simulations spread over deals of the hidden cards drawn from its belief), PUCT with the network's move probabilities as priors and its value head at the leaves, opponents searched with their own values (max^n). `search/include/catan/search.h` explains the design and why one tree beats one tree per deal here. The searcher copies out only the public state, its own cards and its own belief row before doing anything else; a test redeals every hidden card consistently with its observations and requires the same search, bit for bit. `catan_match` plays `net:<weights>` and `search:<weights>:<sims>` players. Against 3 greedy bots, with the network of `runs/clones/ppo512_s1_u600` exported by `export.py`, on boards 1.. in every seat (Wilson 95% intervals; "paired" is the difference from the top move on the same boards and seats, its interval clustered by board; time per move with a choice on 4 threads of an M3 Pro):

| player | games | win % | vs top move, paired | ms / move | forward passes / move |
|---|---|---|---|---|---|
| network, sampled move | 4000 | 37.2 [35.7, 38.7] | -0.7 ± 1.7 | 0.03 | 1 |
| network, top move | 4000 | 37.9 [36.4, 39.4] | | 0.03 | 1 |
| search, 32 simulations | 4000 | 42.6 [41.1, 44.1] | +4.7 ± 1.7 | 4.7 | 125 |
| search, 128 | 2000 | 44.8 [42.6, 46.9] | +6.5 ± 2.5 | 17.0 | 496 |
| search, 512 (time on 8 threads; 54.5 ms on 2) | 1000 | 45.5 [42.4, 48.6] | +8.0 ± 3.7 | 66.5 | 1972 |
| search, 128, opponents drawn from the network's policy | 1000 | 45.5 [42.4, 48.6] | +8.0 ± 3.4 | 37.1 | 994 |
| search, 128, opponents played by the greedy bot (exploits the opponent) | 1000 | 47.0 [43.9, 50.1] | +9.5 ± 3.6 | 5.9 | 121 |

What helped, at 32 simulations on boards 100001-100250 (1000 games each, chosen there so the table above is not tuned on its own boards), with the earlier `clone-tiles-ppo` seed-0 network (top move 30.5%; on the stronger network c = 0.05, 0.1 and 0.25 give +2.6, +1.8, +2.7):

| change | win % | vs top move, paired |
|---|---|---|
| c_puct 2 / 1 / 0.5 / 0.25 | 31.8 / 31.7 / 32.9 / 33.2 | +1.3 / +1.2 / +2.4 / +2.7 |
| c_puct 0.1 / **0.05** / 0.02 / 0.01 | 34.5 / **36.0** / 32.6 / 27.4 | +4.0 / **+5.5** / +2.1 / -3.1 (± 3.5) |
| determinizations 1 / 8 / 32 (c 0.05) | 36.5 / 36.0 / 35.3 | +6.0 / +5.5 / +4.8 |
| greedy-rollout leaves instead of the value head, c 0.5 / 0.05 | 34.6 / 22.6 | +4.1 / -7.9 |
| leaf values shared out (divided by their sum), c 0.5 | 32.7 | +2.2 (value head alone +2.4) |
| opponents drawn from the policy, c 0.1 / 0.05; at 128 simulations | 35.0 / 34.9; 36.8 | +4.5 / +4.4; +6.3 (max^n at 128: +5.3) |
| opponents played by the greedy bot (exploitation), c 0.05 | 36.5 | +6.0, at 1.2 ms a move |

The value head is what search adds: the exploration constant must be small (0.05), because the head's numbers are a discounted chance of winning, mostly 0.05 to 0.5, so good and bad moves differ by hundredths; at the usual 1-2 search barely leaves the network's priors, and below 0.02 it trusts single noisy evaluations. Playouts to the end of the game by the greedy bot score 0 or 1 and need the larger constant. Determinizations do not matter at these budgets: the searcher's own observation, priors and value are the same in every deal, which only changes what opponents hold. Searching more than about 32-128 simulations adds little (512 wins 45.5%, within noise of 128 at 3-4x the time), modelling the opponents exactly (they are the greedy bot; exploitation, not strength) adds at most a few points, within noise, and is faster since greedy moves cost no forward pass, and drawing opponents' moves from the policy (which reads the value head only where the searcher is the one to move, the positions it was trained on) is as good as max^n at twice the cost. Search turns a network that wins 37.9% into one that wins about 43-45% against the same bots.

**Expert iteration.** `train/expert.py` tries to move search's edge into the network itself (AlphaZero-style). Each iteration, search guided by the current net plays N games against 3 greedy bots on training boards (40,000,000+, never the evaluation boards), in C++ on 12 threads (`ce.expert_games`, `selfplay/expert.h`). At every searched decision of the searcher (forced moves skipped), it records the observation, the mask and the root visit distribution in the network's two-part move space (type, then argument). The net is then trained on the newest 3 iterations' data: the policy by cross-entropy to the visit distributions, the value head toward the discounted outcome (the PPO critic's scale, gamma 0.99, so search's c = 0.05 stays calibrated). Settings: Adam at lr 1e-4, 2 passes, batches of 1024, on mps. The run starts from `runs/clones/ppo512_s1_u600`. Raw net: top move, 2000 paired boards with `train/evaluate.py`. Search: 32 simulations, 1000 boards x 4 seats with `catan_match --1v3`, paired by `train/paired_match.py` (interval clustered by board). Paired differences are against the starting net; "agree" is how often the net's top move is the move search played, on 100 held-out games of that iteration, before -> after training.

| iteration | targets | games | raw net, top move | vs start, paired | search-32 | vs start, paired | agree before -> after | time (gen + train) |
|---|---|---|---|---|---|---|---|---|
| start | | | 39.1% | | 42.6% | | | |
| 1 | 128 sims | 4000 | 38.0% | -1.1 [-3.2, +1.0] | 43.4% | +0.8 ± 1.7 | 88.9 -> 88.9 | 855 s (11 threads, shared) + 7 s |
| 2 | 128 sims | 4000 | 37.6% | -1.5 [-3.8, +0.8] | 42.0% | -0.6 ± 1.7 | 84.5 -> 85.2 | 523 s + 14 s |
| 3 | 128 sims | 4000 | 37.4% | -1.8 [-4.0, +0.5] | 41.0% | -1.6 ± 1.7 | 80.6 -> 81.2 | 519 s + 23 s |
| 1 (fresh run) | 512 sims | 3000 | 37.8% | -1.4 [-3.6, +0.8] | 44.0% | +1.4 ± 1.7 | 85.3 -> 86.1 | 1332 s + 7 s |
| 2 | 512 sims | 3000 | 37.5% | -1.7 [-4.0, +0.6] | 42.8% | +0.1 ± 1.9 | 78.6 -> 80.1 | 1210 s + 10 s |

**The raw net did not absorb search's ~5 points**, and repeated iterations drift slightly down, though no single step is outside noise. Training lowers the KL to the search targets on held-out games by about 40% (0.28 -> 0.17 in iteration 1), but almost all of that is sharpening. The net's top move matches search's no more often than before (89%). Search at 128 simulations agrees with itself on another seed 95% of the time, so only about 6 points of the 11-point disagreement could be learned, and on 230k decisions the net doesn't learn them: 4-10 passes at lr 1e-4-1e-3 give 88.3-89.3% held-out agreement. Each iteration's search then disagrees more with the net that guides it (89 -> 85 -> 81% before training). The two heads also interfere through the shared trunk. Training the value head alone raises the policy's KL from 0.28 to 0.51 and drops agreement to 84%; training the policy alone raises the value error from 0.079 to 0.122. Neither variant moves search-32 beyond noise (-0.7 and -1.2 ± 1.7). The PPO critic is already about as good as these outcomes can make it: held-out MSE 0.079 before training, 0.077-0.078 after, the same with the search's root value mixed into the target (`--value-mix`). Targets from 512 simulations didn't change the picture. Distilling a 1-in-10 decision change from about 200k positions per iteration is too weak a signal next to the 300k PPO games behind the net. A version of this that works probably needs far more searched data per iteration, or training that changes only the decisions where search disagrees.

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
selfplay  plays many games in parallel, writes training data    batched rollout, expert-iteration games (in memory)
search    look-ahead search (evaluation only)                   ISMCTS, network and search players done
```

## What's left

The game engine, hidden-card tracking, baselines, the network's input encoding, the Python bindings, and the policy network are done. REINFORCE, actor-critic, GAE and PPO train against random and greedy bots, or by self-play in a league, with games played from Python or in C++ (`--rollout cpp`, either network). The network now beats the greedy bot (39% against 25% parity), and look-ahead search (ISMCTS guided by the network) lifts it to about 45%. Distilling search back into the network by expert iteration did not raise the raw network (see Expert iteration). TODO: widen that margin; then the rest of the C++ pipeline (batched inference, self-play writing training data to files).

## Docs

- `DESIGN.MD`: system design and diagrams
- `OVERVIEW.MD`: prior work (Settlers-RL) and what we borrow or change
