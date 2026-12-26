# Third-party notices

## jvstokes/catan

- **Source:** https://github.com/jvstokes/catan
- **Licence:** MIT, Copyright (c) 2026 Jackson Stokes. The full text is [below](#licence-text).

Six files in this repository copy or adapt its code.

### `train/catan_rl/mlx_net/kernels.py`

From `catan/kernels.py`:

- the Metal kernel sources: LayerNorm forward and backward; the fused node and tile updates and their backward kernels; the readout and edge-readout kernels and their backward kernels; the erf/GELU helpers;
- the `mx.custom_function` wrappers: `Fused` and the norm VJP.

We changed the dispatch grid of the block and backward kernels, and rewrote the LayerNorm pair (4-wide loads, RMSNorm as a second case, gradient sums inside the kernel). Those changes, the float16 training path and the table builder that uses our topology are ours.

### `train/catan_rl/mlx_net/model.py`

`HexBlock.fused` and the fused head path in `GraphNet._board_heads`, adapted from `HexBlock.fused` and `HexNet.__call__` in `catan/model.py`: merged input multiplies, residual bias carried as a norm shift, `mx.addmm` residual, readout kernels.

### `encode/src/graph_encode.cpp`

From `engine/catan.cpp`:

- `vp_gain` (the `vp_gain_me` and `vp_gain_op` features), adapted from `vp_gain`;
- `op_knight` (the probability that the opponent holds a knight), adapted from `belief`.

### `search/src/search.cpp`

`halving_schedule`, `complete_q`, `gumbel_sigma` and the Gumbel root's selection and final choice, adapted from `halving_schedule`, `gumbel_sigma`, `gumbel_select` and `choose_action` in `engine/catan.cpp`.

### `train/catan_rl/mlx_net/az.py`

`lambda_returns` and `improved_policy`, adapted from `td_targets` and `policy_targets` in `catan/azero.py`.

### `tools/ladder_sim.py`

The stand-in site's view and event format, its relabelled and turned boards, and its answers follow `Synth` and `FakeServer` in `tests/test_dcog.py`, rewritten over our engine.

`tools/ladder.py` imports `catan/dcog.py` from a separate clone. It contains none of their code except in `account_client`, whose `session` is `DcogClient.session` rewritten for a signed-in account.

### Methods, reimplemented

These follow the method of their code but were written for this engine:

- `search/src/search.cpp`: exact chance nodes, after `select_outcome` and `node_value0` in `engine/catan.cpp`;
- `search/src/opening.cpp`: the opening planner, after `catan/opening_solver.py`, `catan/setup_rollout.py` and `catan/rollout.py` (candidates from the search, continuations by the network's own play, a cut-off value);
- `selfplay/src/move_check.cpp`: the move check, after `_check` in `catan/opening_player.py` (paired policy rollouts of the searched move and alternatives, a screening, then a gate on fresh ones);
- `tools/h2h.py`: the luck-adjusted score, after `catan/luck.py`.

### Architecture only

The PyTorch network in `train/catan_rl/graphnet.py` follows the architecture of their HexNet. It is rewritten: no code or weights were copied.

### Licence text

```
MIT License

Copyright (c) 2026 Jackson Stokes

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
