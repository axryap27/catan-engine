# Third-party notices

## jvstokes/catan

https://github.com/jvstokes/catan, used under the MIT License below.

Files in this repository that copy or adapt its code:

| file | what derives from jvstokes/catan |
|---|---|
| `train/catan_rl/mlx_net/kernels.py` | the Metal kernel sources (LayerNorm forward/backward, fused node and tile update, their backward kernels, readout and edge-readout kernels and their backward kernels, the erf/GELU helpers) and the `mx.custom_function` wrappers (`Fused`, the norm VJP), from `catan/kernels.py`. The RMSNorm kernel pair and the table builder from our topology are ours. |
| `train/catan_rl/mlx_net/model.py` | `HexBlock.fused` and the fused head path in `GraphNet._board_heads`, adapted from `HexBlock.fused` and `HexNet.__call__` in `catan/model.py` (merged input multiplies, residual bias carried as a norm shift, `mx.addmm` residual, readout kernels). |
| `encode/src/graph_encode.cpp` | `vp_gain` (the `vp_gain_me` / `vp_gain_op` features), adapted from `vp_gain`, and `op_knight` (P(the opponent holds a knight)) from `belief`, both in `engine/catan.cpp`. |

The PyTorch `train/catan_rl/graphnet.py` follows the architecture of their HexNet (rewritten, no
code or weights copied).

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
