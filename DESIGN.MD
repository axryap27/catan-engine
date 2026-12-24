# Catan Engine: System Design

A C++ engine for Settlers of Catan (the 4-player base game and a 2-player ranked variant), plus self-play pipelines that train a neural-network agent. Python is used for the training loops and tools.

This document describes the structure of the system and marks what is planned rather than built. `OVERVIEW.MD` explains why the design looks like this, and `README.md` covers usage, layouts and results.

## Principles

1. **C++ everywhere except gradients.** Game logic, search and high-volume game generation, including its inference, are C++. Python trains the models and drives the experiments.
2. **One loop for everything.** Self-play, search, evaluation, and human play all drive the engine through the same decision loop.
3. **State is plain data.** A game state is a small fixed-size struct (280 bytes) that is trivially copyable, which search relies on.
4. **Public and hidden information are separate.** What everyone can see is kept apart from what only some players know, so hidden cards can be resampled.
5. **Randomness lives outside the state.** Dice and card draws are explicit chance events, so games replay exactly and search never sees the future.
   The rules in play and the board layout are not in the state either: they belong to the immutable `Board`.
6. **The action space never shrinks or reshapes.** Player trading is declared but disabled; enabling it later only adds outputs.

## System overview

### Built: training in one process

```
 ┌──────────────── Python trainer process ─────────────────┐
 │                                                         │
 │  trainer (PyTorch or MLX)                               │
 │     │ exported weights                 ▲ training data  │
 │     ▼                                  │ (in memory)    │
 │  ┌───────────── catan_engine (C++) ────┴─────────────┐  │
 │  │ worker threads: engine + belief + encoder +       │  │
 │  │ network on the CPU, optionally with search        │  │
 │  └───────────────────────────────────────────────────┘  │
 └────────────┬────────────────────────────────────────────┘
              │ checkpoints, exported weights
              ▼
   evaluation: catan_match (C++), evaluate.py, h2h.py
```

The trainer calls C++ through the `bind` module. C++ plays a whole batch of games on several threads and returns the training data in memory. The PyTorch trainer can also step its games from Python.

### Planned: separate processes

```
 ┌──────────────────────────── C++ self-play process ────────────────────────────┐
 │                                                                               │
 │   stepping threads                          inference thread                  │
 │  ┌──────────────────┐   observations    ┌──────────────────────┐              │
 │  │ game slots       │ ────────────────► │ batch across games,  │              │
 │  │ (engine + belief │                   │ seats and opponent   │◄── weights   │
 │  │  + encoder)      │ ◄──────────────── │ versions; GPU model  │    (hot-swap)│
 │  └────────┬─────────┘   actions, values └──────────────────────┘      ▲       │
 │           │                                                           │       │
 └───────────┼───────────────────────────────────────────────────────────┼───────┘
             │ trajectory shards (files)                                 │
             ▼                                                           │
 ┌──────────────────────┐        new checkpoint + opponent pool          │
 │ Python PPO trainer   │ ───────────────────────────────────────────────┘
 └──────────┬───────────┘
            │ checkpoints
            ▼
 ┌──────────────────────┐
 │ eval harness (C++)   │  current model vs. past models and baselines
 └──────────────────────┘
```

In this design the only link between C++ and Python is files: game data flows one way, model checkpoints flow back. The self-play process, the GPU inference thread and the trajectory files do not exist yet.

## Modules

```
   core            rules, state, legal moves
    └─ belief      what each player knows about hidden cards
        ├─ encode      state -> network input
        │   └─ infer       networks' forward passes, move sampling
        │       └─ evaluator   one interface over networks + encoders
        └─ eval        bots, paired matches

   search    built on evaluator and eval
   selfplay  built on search, evaluator and eval
   bind      Python module over encode, eval and selfplay
```

| Module | Responsibility |
| --- | --- |
| `core` | Board, rules variants, game state, legal-move masks. Knows nothing about networks or players' knowledge |
| `belief` | Tracks, per observer, which of the other players' cards are known; deals plausible hidden cards |
| `encode` | Turns a state, from one player's point of view, into a network input: the flat observation (`encode.h`) or, for 2-player games, graph features (`graph_encode.h`) |
| `infer` | CPU forward passes of the MLP (`mlp.h`), the attention-over-tiles network (`tilenet.h`) and the board-graph network (`graphnet.h`), and the two-part move distribution (`sample.h`). Weights come from `train/catan_rl/export.py` and `graphnet_export.py` |
| `evaluator` | `PositionEvaluator`: a position in, move logits and the chance of winning out, whatever the network and encoder. Supports batches |
| `eval` | The random and greedy bots, and paired-seed matches with seat rotation. Tracks every seat's belief for players that need it. Results do not depend on the thread count |
| `search` | Look-ahead search, described below, and the network and search players for matches (`players.h`) |
| `selfplay` | Plays many games in parallel and returns training data in memory, described below |
| `bind` | Python bindings and text rendering, for the trainers, tools, debugging and terminal play |

### Search

`search.h` implements single-observer information-set Monte Carlo tree search (ISMCTS). It uses one tree for all determinizations (deals of the hidden cards drawn from the searcher's belief), PUCT on the network's move probabilities, and the network's value head or a rollout at the leaves.

- **Opponents** are searched with their own values (max^n, the default), drawn from the network's policy, or played by the greedy bot. The last exploits a known opponent and is reported separately.
- **In 2-player games** the defaults change: a leaf is evaluated once, for the player to move, and the other seat gets the complement; observed chance outcomes are visited in proportion to their probability instead of being sampled.
- **Hidden state is never read.** The search copies out the public state, its own cards and its own belief row before anything else.
- **Adaptive budgets (optional):** a search can stop once its choice is settled, and run on while its top two moves are close.
- **Opening planner (optional, 1v1):** `opening.h` reviews the search's setup placements with playouts to the end of the setup or a few turns beyond, behind a significance gate.
- **Batching:** a search can run in steps, handing its pending evaluations to the caller.

The README's Search section has the measured gains.

### Self-play

| Header | Games | Data |
| --- | --- | --- |
| `rollout.h` | 4-player, with networks and bots | The learner's moves, for policy-gradient training |
| `expert.h` | 4-player, search in one seat against 3 greedy bots | At each searched decision, the observation, the mask and the root visit distribution; each game's outcome |
| `batch_rollout.h` | 1v1, GraphNets and bots; several games per thread in lockstep | The learner's decisions with a choice, for PPO |
| `az.h` | 1v1, search in both seats; evaluations batched across a thread's games | At each searched decision, the input, the mask, the root visit distribution and the root value; each game's outcome |

## The decision loop

The engine never "plays a turn." It reports who must decide what next, and applies the answer.

```
          ┌──────────────────────┐
     ┌───►│  next_decision(state)│
     │    └──────────┬───────────┘
     │               │
     │     ┌─────────┼──────────────┐
     │     ▼         ▼              ▼
     │  PLAYER     CHANCE        TERMINAL
     │  who, legal  dice, card    game over
     │  moves       draw, steal
     │     │         │
     │     ▼         ▼
     │  policy or   driver's
     │  search      seeded RNG
     │     │         │
     │     ▼         ▼
     │  ┌──────────────────────┐
     └──┤  apply(state, choice)│──► events (for beliefs and replays)
        └──────────────────────┘
```

- The deciding player is not always the player whose turn it is; after a 7, other players discard.
- `Decision::n_legal == 1` marks a forced move. Search and the 1v1 self-play apply it without asking the network. The engine itself still reports it as a decision.
- Multi-part actions (Road Building, Year of Plenty, bank trades, discards) are broken into a sequence of single decisions.

## Game state

```
 GameState (280 bytes, copied freely)
 ┌───────────────────────────────────┬──────────────────────────────┐
 │ PublicState                       │ HiddenState                  │
 │ board, buildings, roads, bank,    │ each player's resource cards │
 │ hand sizes, VP, robber, phase,    │ each player's dev cards      │
 │ turn counters, balanced dice      │ dev card deck                │
 └───────────────────────────────────┴──────────────────────────────┘
               kept as-is                 resampled from beliefs
                                          when searching
```

`PublicState` is 224 bytes and `HiddenState` 56. The fixed topology (which hexes touch which corners and edges) is built once and shared. Each game's `Board` (resources, dice numbers, harbors, rules) is also shared by all of its states.

State arrays always have 4 seats. In a 2-player game the last two stay empty.

## Choosing an action

The network picks an action in parts: first a type, then its details.

```
 observation ──► shared trunk ──┬──► type head (13)       "build a settlement"
                                ├──► vertex heads (2x54)  "on corner 31": settlement, city
                                ├──► edge head (72)
                                ├──► tile head (19)
                                ├──► devcard head (5)
                                ├──► player head (3)
                                ├──► resource head (5)
                                └──► value head (1)       outcome for the player to move
```

Legal-move masks come from `core` with every decision, so the network can never choose an illegal move. All heads come out of one forward pass. The mask has 225 entries; a 1v1 GraphNet can drop the two player entries a 2-player game never uses.

The original plan was a value per seat from one pass (see `OVERVIEW.MD`). The networks built so far predict one value, for the observer. Search gets the other seats' values by evaluating their observations, or as the complement in 2-player games.

## Training cycle

```
  play games ──► write data ──► train PPO ──► publish checkpoint ──┐
      ▲                                                           │
      └──────────── opponents drawn from past checkpoints ◄───────┘
```

- One or more seats play the current model. In a league, the rest play recent past versions, mixed with bots in the 4-player trainer.
- Checkpoints save everything needed to resume exactly, not just the weights.
- Games are played whole. Cutting them into fixed-length chunks, so that a batch of fixed size is not skewed toward short games, belongs to the planned pipeline.

The 1v1 trainer has two more modes: search-guided training (self-play with search, a replay buffer, then training toward the search's visit distributions) and distillation from positions labelled by another network.

## Evaluation

- The current model plays fixed sets of boards and dice against past versions and simple baselines, with every seat played equally often.
- Win rate is the headline number. Break-even is 25% in a 4-player game and 50% in 1v1.
- Routine tracking during training uses the raw network. Look-ahead search is too slow for that, and is measured in separate matches.
- 1v1 matches against the jvstokes/catan players run both engines in lockstep (`tools/h2h.py`).

## Testing

- Rule invariants are checked after every move in the checked builds: card totals conserved, hand sizes match hands, legal-move lists never empty.
- Legal-move masks are cross-checked against an independent, slow legality check.
- The `dcog1v1` rules are compared with the jvstokes/catan engine, move by move, when a build of it is available.
- Beliefs are checked against the true hidden state. Resampled hands must look identical to the observer.
- Recorded games replay to the exact same final state.
