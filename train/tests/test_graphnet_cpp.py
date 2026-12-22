"""The C++ GraphNet (infer/include/catan/graphnet.h) against torch's graphnet.GraphNet.

The Python module does not expose catan::GraphNet, so the weights go through
graphnet_export.to_bytes into a file, the inputs into another, and infer/'s graphnet_eval tool
writes the C++ outputs back. The tool is looked for in $CATAN_GRAPHNET_EVAL, then in
build/*/infer/ (the most recently built); the tests skip if there is none (build it with
`cmake --build --preset python --target graphnet_eval`, or any preset).
"""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from catan_rl import graphnet as G
from catan_rl import graphnet_export as GX

ROOT = Path(__file__).resolve().parents[2]
SIZES = dict(corner_features=7, edge_features=3, tile_features=5, global_features=11)
SMALL = dict(width=32, hidden=24, global_width=48, head=40, depth=4)
TOL = 1e-4  # max |C++ - torch| / (1 + |torch|) over every logit and value logit


def _find_tool() -> Path | None:
    env = os.environ.get("CATAN_GRAPHNET_EVAL")
    if env:
        return Path(env)
    found = [p for p in (ROOT / "build").glob("*/infer/graphnet_eval") if p.is_file()]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


TOOL = _find_tool()
pytestmark = pytest.mark.skipif(TOOL is None, reason="infer/graphnet_eval is not built")


def make(seed=0, **kw) -> G.GraphNet:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return G.GraphNet(G.GraphConfig(**{**SIZES, **SMALL, **kw}))


def inputs(cfg: G.GraphConfig, batch: int, seed: int = 1) -> torch.Tensor:
    """(batch, flat_size) float32: uniform [0, 1), or small counts for log1p nets."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(batch, cfg.flat_size, generator=g)
    return torch.floor(x * 6) if cfg.input_transform == "log1p" else x


def randomize(net: G.GraphNet, seed: int = 3) -> G.GraphNet:
    """Every parameter random (the heads start near 0, which would hide errors there): matrices
    N(0, 1 / fan_in), norm gains 1 + N(0, 0.1^2), biases N(0, 0.1^2)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            r = torch.randn(p.shape, generator=g)
            if p.dim() >= 2:
                p.copy_(r / p.shape[-1] ** 0.5)
            elif name.endswith("weight"):
                p.copy_(1 + 0.1 * r)
            else:
                p.copy_(0.1 * r)
    return net


def train_lightly(net: G.GraphNet, steps: int = 40, seed: int = 5) -> G.GraphNet:
    """A few Adam steps on random policy, value and aux targets: weights moved off their init
    in every head, as a checkpoint's are."""
    cfg = net.cfg
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(steps):
        x = inputs(cfg, 32, seed=int(torch.randint(1 << 30, (1,), generator=g)))
        out = net.outputs(x)
        target = torch.randint(cfg.mask_size, (32,), generator=g)
        win = torch.randint(2, (32,), generator=g).float()
        loss = torch.nn.functional.cross_entropy(out["logits"], target) + G.value_loss(
            out["value_logit"], win)
        if cfg.aux_heads:
            aux, _ = G.aux_loss(out, {
                "vp_margin": torch.randint(2 * cfg.vp_margin_max + 1, (32,), generator=g),
                "turns_left": torch.randint(len(cfg.turn_bins), (32,), generator=g),
                "own_corner": torch.randint(G.OWN_CORNER_CLASSES, (32, 54), generator=g),
                "own_edge": torch.randint(G.OWN_EDGE_CLASSES, (32, 72), generator=g)},
                torch.ones(32))
            loss = loss + aux
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def run_cpp(net: G.GraphNet, x: torch.Tensor, tmp: Path, mask: np.ndarray | None = None,
            **flags) -> tuple[np.ndarray, np.ndarray]:
    weights, xin, out = tmp / "w.bin", tmp / "x.bin", tmp / "out.bin"
    GX.write(net, weights)
    x.numpy().astype("<f4").tofile(xin)
    cmd = [str(TOOL), str(weights), str(xin), str(out)]
    if mask is not None:
        mask.astype(np.uint8).tofile(tmp / "mask.bin")
        cmd += ["--mask", str(tmp / "mask.bin")]
    for k, v in flags.items():
        cmd += [f"--{k}", str(v)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        if "no BLAS backend" in res.stderr:
            pytest.skip("this build has no BLAS backend")
        raise AssertionError(res.stderr)
    b, m = x.shape[0], net.cfg.mask_size
    assert res.stdout.split() == [str(b), str(net.cfg.flat_size), str(m)]
    raw = np.fromfile(out, "<f4")
    return raw[:b * m].reshape(b, m), raw[b * m:]


def reference(net: G.GraphNet, x: torch.Tensor, dtype=torch.float32):
    ref = net.to(dtype)
    with torch.no_grad():
        out = ref.outputs(x.to(dtype), aux=False)
    net.float()
    return out["logits"].double().numpy(), out["value_logit"].double().numpy()


def rel_err(got, want) -> float:
    return float(np.max(np.abs(got - want) / (1 + np.abs(want))))


def check(net: G.GraphNet, tmp: Path, batch: int = 24, **flags) -> dict[str, float]:
    net.eval()
    x = inputs(net.cfg, batch)
    logits, value = run_cpp(net, x, tmp, **flags)
    want_l, want_v = reference(net, x)
    exact_l, exact_v = reference(net, x, torch.float64)
    errs = {"vs_torch32": max(rel_err(logits, want_l), rel_err(value, want_v)),
            "vs_float64": max(rel_err(logits, exact_l), rel_err(value, exact_v)),
            "torch32_vs_float64": max(rel_err(want_l, exact_l), rel_err(want_v, exact_v))}
    print(f"\n{flags or 'default'}: {errs}")
    assert errs["vs_torch32"] < TOL, errs
    assert errs["vs_float64"] < TOL, errs
    return errs


CONFIGS = {
    "layer": {},
    "rms": dict(norm="rms"),
    "attention": dict(attention_layers=2),
    "attention_rms_1head": dict(attention_layers=1, attention_heads=1, norm="rms"),
    "global_every_1": dict(global_every=1),
    "log1p": dict(input_transform="log1p"),
    "no_aux": dict(aux_heads=False),
    "odd_widths": dict(width=30, hidden=13, global_width=21, head=17, attention_layers=1,
                       attention_heads=3),
    "mask_1v1": dict(mask_sections=(("type", 0, 13), ("settlement", 13, 54), ("city", 67, 54),
                                    ("edge", 121, 72), ("tile", 193, 19), ("devcard", 212, 5),
                                    ("player", 217, 1), ("resource", 218, 5))),
}


@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize("state", ["init", "random", "trained"])
def test_matches_torch(name, state, tmp_path):
    net = make(**CONFIGS[name])
    if state == "random":
        randomize(net)
    elif state == "trained":
        train_lightly(net)
    check(net, tmp_path)


@pytest.mark.parametrize("flags", [dict(backend="blas"), dict(mixing="dense"), dict(chunk=1),
                                   dict(chunk=7, backend="blas", mixing="dense")])
def test_backends_match_torch(flags, tmp_path):
    check(train_lightly(make(attention_layers=1)), tmp_path, **flags)


def test_proposed_sizes(tmp_path):
    """The default architecture at the proposed 1v1 feature sizes, with and without attention."""
    for kw in ({}, dict(attention_layers=2)):
        net = train_lightly(G.GraphNet(G.GraphConfig(**G.PROPOSED_SIZES, **kw)), steps=10)
        check(net, tmp_path, batch=16)
        check(net, tmp_path, batch=16, backend="blas")


def test_mask(tmp_path):
    net = train_lightly(make())
    x = inputs(net.cfg, 8)
    m = net.cfg.mask_size
    rng = np.random.default_rng(0)
    mask = (rng.random((8, m)) < 0.2).astype(np.uint8)
    mask[0] = 0
    mask[0, :13] = 1  # no board entry legal: the board heads are skipped
    logits, value = run_cpp(net, x, tmp_path, mask=mask)
    want_l, want_v = reference(net, x)
    legal = mask.astype(bool)
    assert np.isneginf(logits[~legal]).all()
    assert rel_err(logits[legal], want_l[legal]) < TOL
    assert rel_err(value, want_v) < TOL


def test_header_and_refusals():
    net = make(attention_layers=1, norm="rms")
    data = GX.to_bytes(net, feature_version=3)
    h = GX.header(data)
    assert h["magic"] == GX.MAGIC and h["version"] == GX.VERSION and h["feature_version"] == 3
    assert h["norm"] == 1 and h["norm_eps"] == pytest.approx(torch.finfo(torch.float32).eps)
    assert h["mask_sections"] == [(n, k) for n, _, k in net.cfg.mask_sections]
    eps, ts = GX.tensors(net)
    assert len(data) == GX.HEADER.size + GX.SECTION.size * h["sections"] + 4 * sum(
        t.numel() for t in ts)
    # The aux heads are not exported: fewer floats than the net has parameters.
    assert sum(t.numel() for t in ts) < G.num_params(net)
    bad = make()
    bad.trunk[2] = torch.nn.GELU(approximate="tanh")
    with pytest.raises(ValueError, match="trunk.2"):
        GX.to_bytes(bad)
    bad = make()
    bad.blocks[1].norm_c = torch.nn.LayerNorm(SMALL["width"], eps=1e-6)
    with pytest.raises(ValueError, match="eps"):
        GX.to_bytes(bad)


def test_export_module_dispatches_graphnet():
    export = pytest.importorskip("catan_rl.export")
    net = make()
    data = export.to_bytes(net)
    assert data == GX.to_bytes(net)
    assert export.header(data)["magic"] == GX.MAGIC
    with pytest.raises(ValueError, match="GraphNet"):
        export.from_bytes(data)
