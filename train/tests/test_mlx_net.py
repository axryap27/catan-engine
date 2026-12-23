"""Tests for catan_rl.mlx_net: the MLX GraphNet (plain and Metal-kernel paths), torch <-> MLX
weight conversion, and the MLX train step.

Tolerances (float32):
  kernel vs plain MLX, forward        atol 2e-5 (the kernels' erf approximation is < 1.5e-7 and
                                      sums run in a different order)
  kernel vs plain MLX, gradients      rtol 1e-3, atol 1e-4 * max|grad| per tensor
  MLX vs PyTorch (CPU), forward       atol 1e-4, rtol 1e-4
  MLX vs PyTorch, gradients           rtol 1e-3, atol 1e-4 * max|grad|
"""

import numpy as np
import pytest
import torch

mx = pytest.importorskip("mlx.core")
import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402
from mlx.utils import tree_flatten, tree_map  # noqa: E402

from catan_rl import actions  # noqa: E402
from catan_rl import graphnet as G  # noqa: E402
from catan_rl.mlx_net import convert as CV  # noqa: E402
from catan_rl.mlx_net import kernels as K  # noqa: E402
from catan_rl.mlx_net import model as M  # noqa: E402
from catan_rl.mlx_net import train as TR  # noqa: E402

SIZES = dict(corner_features=7, edge_features=3, tile_features=5, global_features=11)
VARIANTS = [{}, {"norm": "rms"}, {"attention_layers": 1}, {"norm": "rms", "attention_layers": 2},
            {"aux_heads": False}]
needs_gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


def cfg(**kw):
    return G.GraphConfig(**{**SIZES, "width": 32, "hidden": 32, "global_width": 48, "head": 48,
                            "depth": 4, **kw})


def torch_net(seed=0, randomize=True, **kw) -> G.GraphNet:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = G.GraphNet(cfg(**kw))
    if randomize:  # the heads start near 0; random weights make every comparison meaningful
        g = torch.Generator().manual_seed(seed + 3)
        with torch.no_grad():
            for p in net.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    return net


def torch_inputs(c, batch=6, seed=1) -> G.GraphInputs:
    return G.random_inputs(c, batch, generator=torch.Generator().manual_seed(seed))


def to_mx(x: G.GraphInputs) -> M.GraphInputs:
    return M.GraphInputs(*(mx.array(t.numpy()) for t in x))


def pair(**kw):
    tn = torch_net(**kw)
    return tn, CV.torch_to_mlx(tn)


def outputs_np(net, x, use_kernels):
    net.use_kernels = bool(use_kernels)
    return {k: np.array(v) for k, v in net.outputs(x).items()}


def all_heads_loss(out, w):
    """A loss touching every output with non-trivial gradients (w: fixed random logit weights)."""
    loss = (out["logits"] * w).mean() + (out["value_logit"] ** 2).mean()
    for k in ("vp_margin", "turns_left", "own_corner", "own_edge"):
        if k in out:
            loss = loss + mx.logsumexp(out[k], axis=-1).mean()
    return loss


# ---- kernels vs plain MLX ------------------------------------------------------------------------

@needs_gpu
@pytest.mark.parametrize("norm_kernels", [False, True])
@pytest.mark.parametrize("kw", VARIANTS)
def test_kernel_forward_matches_plain(kw, norm_kernels):
    _, net = pair(**kw)
    net.norm_kernels = norm_kernels
    x = to_mx(torch_inputs(net.cfg, 9))
    assert net.kernels_active(net._inputs(x))
    a, b = outputs_np(net, x, False), outputs_np(net, x, True)
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_allclose(b[k], a[k], atol=2e-5, rtol=1e-5, err_msg=k)


@needs_gpu
@pytest.mark.parametrize("norm_kernels", [False, True])
@pytest.mark.parametrize("kw", VARIANTS)
def test_kernel_gradients_match_plain(kw, norm_kernels):
    _, net = pair(**kw)
    net.norm_kernels = norm_kernels
    x = to_mx(torch_inputs(net.cfg, 7))
    w = mx.array(np.random.default_rng(0).normal(size=(7, net.cfg.mask_size)).astype(np.float32))
    grads = {}
    for uk in (False, True):
        net.use_kernels = uk
        _, g = nn.value_and_grad(net, lambda m: all_heads_loss(m.outputs(x), w))(net)
        grads[uk] = dict(tree_flatten(g))
    assert grads[False].keys() == grads[True].keys()
    for k, ref in grads[False].items():
        ref, got = np.array(ref), np.array(grads[True][k])
        assert np.abs(ref).max() > 0, f"{k} has no gradient"
        np.testing.assert_allclose(got, ref, rtol=1e-3, atol=1e-4 * np.abs(ref).max(), err_msg=k)


@needs_gpu
@pytest.mark.parametrize("kind", ["layer", "rms"])
def test_norm_kernel_with_shift(kind):
    rng = np.random.default_rng(0)
    x = mx.array(rng.normal(size=(5, 3, 40)).astype(np.float32))
    s = mx.array(rng.normal(size=(40,)).astype(np.float32))
    norm = M.Norm(kind, 40)
    norm.weight = mx.array(rng.normal(size=(40,)).astype(np.float32))
    if kind == "layer":
        norm.bias = mx.array(rng.normal(size=(40,)).astype(np.float32))
    np.testing.assert_allclose(np.array(norm(x, s, True)), np.array(norm(x, s, False)), atol=1e-5)
    cot = mx.array(rng.normal(size=x.shape).astype(np.float32))

    def f(fused):
        def loss(p, x, s):
            norm.update(p)
            return (norm(x, s, fused) * cot).sum()
        return mx.grad(loss, argnums=(0, 1, 2))(norm.parameters(), x, s)
    a, b = f(False), f(True)
    for ga, gb in zip(tree_flatten(a), tree_flatten(b)):
        np.testing.assert_allclose(np.array(gb[1]), np.array(ga[1]), rtol=1e-4, atol=1e-4)


def test_kernels_off_cpu_and_empty_batch():
    _, net = pair()
    x = to_mx(torch_inputs(net.cfg, 0))
    assert not net.kernels_active(net._inputs(x))
    assert net(x).shape == (0, net.cfg.mask_size)
    assert not K.available(mx.zeros((2, 2)), False)
    assert not K.available(mx.zeros((2, 2), mx.bfloat16), True)
    x = to_mx(torch_inputs(net.cfg, 3))
    gpu = np.array(net(x))
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        assert not net.kernels_active(net._inputs(x))  # off the GPU: plain formulas
        np.testing.assert_allclose(np.array(net(x)), gpu, atol=2e-5)
    finally:
        mx.set_default_device(old)


# ---- MLX vs PyTorch --------------------------------------------------------------------------------

@pytest.mark.parametrize("use_kernels", [False, True, "norm"])
@pytest.mark.parametrize("kw", VARIANTS)
def test_forward_matches_torch(kw, use_kernels):
    tn, net = pair(**kw)
    net.norm_kernels = use_kernels == "norm"
    x = torch_inputs(tn.cfg, 8)
    with torch.no_grad():
        ref = {k: v.numpy() for k, v in tn.outputs(x).items()}
    got = outputs_np(net, to_mx(x), use_kernels)
    assert got.keys() == ref.keys()
    for k in ref:
        assert got[k].shape == ref[k].shape, k
        np.testing.assert_allclose(got[k], ref[k], atol=1e-4, rtol=1e-4, err_msg=k)


@pytest.mark.parametrize("use_kernels", [False, True, "norm"])
@pytest.mark.parametrize("kw", [{}, {"norm": "rms", "attention_layers": 1}])
def test_gradients_match_torch(kw, use_kernels):
    tn, net = pair(**kw)
    net.norm_kernels = use_kernels == "norm"
    x = torch_inputs(tn.cfg, 5)
    w = np.random.default_rng(0).normal(size=(5, tn.cfg.mask_size)).astype(np.float32)
    out = tn.outputs(x)
    loss = (out["logits"] * torch.from_numpy(w)).mean() + (out["value_logit"] ** 2).mean()
    for k in ("vp_margin", "turns_left", "own_corner", "own_edge"):
        loss = loss + out[k].logsumexp(-1).mean()
    loss.backward()
    net.use_kernels = bool(use_kernels)
    _, g = nn.value_and_grad(net, lambda m: all_heads_loss(m.outputs(to_mx(x)), mx.array(w)))(net)
    g = dict(tree_flatten(g))
    for name, p in tn.named_parameters():
        ref = p.grad.numpy()
        np.testing.assert_allclose(np.array(g[name]), ref, rtol=1e-3,
                                   atol=1e-4 * max(np.abs(ref).max(), 1e-3), err_msg=name)


def test_conversion_round_trip_and_mismatch():
    tn, net = pair(norm="rms", attention_layers=1)
    back = CV.mlx_to_torch(net)
    for k, v in tn.state_dict().items():
        assert torch.equal(back.state_dict()[k], v), k
    assert set(M.state_dict(net)) == set(tn.state_dict())
    # A different architecture on one side fails loudly.
    other = M.GraphNet(cfg(norm="rms", attention_layers=2))
    with pytest.raises(KeyError):
        M.load_state_dict(other, M.state_dict(net))
    with pytest.raises(KeyError):
        CV._check(M.state_dict(other), CV.torch_state_to_mlx(tn.state_dict()), "test")
    wider = M.GraphNet(cfg(norm="rms", attention_layers=1, head=64))
    with pytest.raises(ValueError):
        CV._check(M.state_dict(wider), CV.torch_state_to_mlx(tn.state_dict()), "test")


def test_torch_checkpoint_both_ways(tmp_path):
    tn = torch_net(norm="rms")
    G.save(tn, tmp_path / "t.pt", meta={"update": 3})
    net, meta = CV.load_torch_checkpoint(tmp_path / "t.pt")
    assert meta == {"update": 3} and net.cfg == tn.cfg
    CV.save_torch_checkpoint(net, tmp_path / "back.pt", meta={"update": 4})
    tn2, meta2 = G.load(tmp_path / "back.pt")
    assert meta2 == {"update": 4}
    x = torch_inputs(tn.cfg)
    with torch.no_grad():
        torch.testing.assert_close(tn2(x), tn(x), rtol=0, atol=0)


def test_param_count_matches_torch():
    for kw in ({}, {"attention_layers": 2}):
        tn = G.GraphNet(G.GraphConfig(**G.PROPOSED_SIZES, **kw))
        net = M.GraphNet(tn.cfg)
        assert M.num_params(net) == G.num_params(tn)


# ---- outputs, masking, value ---------------------------------------------------------------------

def test_shapes_flat_input_and_value_range():
    _, net = pair()
    x = to_mx(torch_inputs(net.cfg, 6))
    out = net.outputs(x)
    c = net.cfg
    assert out["logits"].shape == (6, c.mask_size)
    assert out["vp_margin"].shape == (6, 2 * c.vp_margin_max + 1)
    assert out["own_corner"].shape == (6, 54, G.OWN_CORNER_CLASSES)
    assert out["own_edge"].shape == (6, 72, G.OWN_EDGE_CLASSES)
    flat = mx.concatenate([x.corners.reshape(6, -1), x.edges.reshape(6, -1), x.tiles.reshape(6, -1),
                           x.glob], 1)
    np.testing.assert_allclose(np.array(net(flat)), np.array(net(x)), atol=1e-6)
    np.testing.assert_allclose(np.array(net(np.array(flat))), np.array(net(x)), atol=1e-6)
    logits, value = net.logits_and_value(x)
    v = np.array(value)
    assert ((v > 0) & (v < 1)).all()
    np.testing.assert_allclose(v, 1 / (1 + np.exp(-np.array(out["value_logit"]))), rtol=1e-6)
    with pytest.raises(ValueError):
        net.split_flat(mx.zeros((2, 3)))


def test_untrained_net_is_near_uniform():
    net = M.GraphNet(cfg())
    out = net.outputs(to_mx(torch_inputs(net.cfg, 32)))
    assert float(mx.abs(out["logits"]).max()) < 0.2
    assert float(mx.abs(out["value"] - 0.5).max()) < 0.05


def test_custom_mask_layout():
    layout = (("type", 0, 13), ("settlement", 13, 54), ("city", 67, 54), ("edge", 121, 72),
              ("tile", 193, 19), ("devcard", 212, 5), ("player", 217, 1), ("resource", 218, 5))
    tn, net = pair(mask_sections=layout)
    x = torch_inputs(tn.cfg)
    assert net(to_mx(x)).shape == (6, 223)
    with torch.no_grad():
        np.testing.assert_allclose(np.array(net(to_mx(x))), tn(x).numpy(), atol=1e-4)


def test_masked_distribution_on_real_masks(positions):
    """MLX logits feed actions.py's distribution: only legal moves are drawn."""
    _, net = pair()
    n = len(positions)
    logits = torch.from_numpy(np.array(net(to_mx(torch_inputs(net.cfg, n, seed=5)))))
    mask = torch.from_numpy(positions.mask)
    phases = torch.from_numpy(positions.phases)
    g = torch.Generator().manual_seed(0)
    for _ in range(3):
        types, args, _ = actions.sample(logits, mask, phases, g)
        for i in range(n):
            assert (int(types[i]), int(args[i])) in {tuple(m) for m in positions.legal[i]}


def test_policy_loss_matches_torch(positions):
    """The MLX two-part cross-entropy / entropy equal expert.policy_cross_entropy's, on real masks
    with random targets supported on legal moves, and illegal logits get no gradient."""
    from catan_rl import expert
    _, net = pair()
    n = len(positions)
    tables = TR.PolicyTables.from_engine(net.cfg)
    rng = np.random.default_rng(0)
    logits = rng.normal(size=positions.mask.shape).astype(np.float32) * 2
    target = rng.random(positions.mask.shape).astype(np.float32) * positions.mask
    nt = actions.NUM_TYPES
    target[:, :nt] /= target[:, :nt].sum(1, keepdims=True)
    for s in range(1, len(actions.SECTIONS)):
        cols = tables.section_columns[s]
        cols = cols[cols < net.cfg.mask_size]
        tot = target[:, cols].sum(1, keepdims=True)
        target[:, cols] = np.where(tot > 0, target[:, cols] / np.maximum(tot, 1e-12), 0)
    ce_t, h_t = expert.policy_cross_entropy(torch.from_numpy(logits), torch.from_numpy(positions.mask),
                                            torch.from_numpy(positions.phases), torch.from_numpy(target))
    ce_m, h_m = TR.policy_cross_entropy(mx.array(logits), mx.array(positions.mask),
                                        mx.array(positions.phases), mx.array(target), tables)
    np.testing.assert_allclose(np.array(ce_m), ce_t.numpy(), rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(np.array(h_m), h_t.numpy(), rtol=1e-5, atol=1e-4)
    g = mx.grad(lambda l: TR.policy_cross_entropy(l, mx.array(positions.mask), mx.array(positions.phases),
                                                  mx.array(target), tables)[0].sum())(mx.array(logits))
    assert (np.array(g)[positions.mask == 0] == 0).all()
    # A one-hot target is -log P(type, arg) of that move.
    types, args, logp = actions.sample(torch.from_numpy(logits), torch.from_numpy(positions.mask),
                                       torch.from_numpy(positions.phases), torch.Generator().manual_seed(1))
    oh = TR.one_hot_target(types.numpy(), args.numpy(), positions.phases, tables, net.cfg.mask_size)
    ce1, _ = TR.policy_cross_entropy(mx.array(logits), mx.array(positions.mask),
                                     mx.array(positions.phases), mx.array(oh), tables)
    np.testing.assert_allclose(np.array(ce1), -logp.numpy(), rtol=1e-5, atol=1e-4)


def test_aux_and_value_losses_match_torch():
    tn, net = pair()
    x = torch_inputs(tn.cfg, 4)
    targets = {"vp_margin": torch.tensor([15, 16, 0, 30]), "turns_left": torch.tensor([0, 1, 2, 3]),
               "own_corner": torch.randint(0, 5, (4, 54), generator=torch.Generator().manual_seed(0)),
               "own_edge": torch.randint(0, 3, (4, 72), generator=torch.Generator().manual_seed(1))}
    weight = torch.tensor([1., 1, 0, 1])
    with torch.no_grad():
        out_t = tn.outputs(x)
        ref, ref_parts = G.aux_loss(out_t, targets, weight)
        vref = G.value_loss(out_t["value_logit"], torch.tensor([0., 1, 1, 0.3]))
    out_m = net.outputs(to_mx(x))
    got, parts = TR.aux_loss(out_m, {k: mx.array(v.numpy()) for k, v in targets.items()},
                             mx.array(weight.numpy()), G.AUX_WEIGHTS)
    np.testing.assert_allclose(float(got), float(ref), rtol=1e-4)
    for k, v in ref_parts.items():
        np.testing.assert_allclose(float(parts[k]), v, rtol=1e-4)
    vgot = TR.value_loss(out_m["value_logit"], mx.array([0., 1, 1, 0.3]))
    np.testing.assert_allclose(float(vgot), float(vref), rtol=1e-4)


# ---- compile, save / load, training ----------------------------------------------------------------

def test_compiled_forward_matches():
    _, net = pair(attention_layers=1)
    x = to_mx(torch_inputs(net.cfg, 9))
    for uk in (False, True):
        net.use_kernels = uk
        f = mx.compile(lambda a, b, c, d: net.outputs(M.GraphInputs(a, b, c, d))["logits"])
        np.testing.assert_allclose(np.array(f(*x)), np.array(net(x)), atol=1e-5)


@pytest.mark.parametrize("kw", [{"norm": "rms", "attention_layers": 1}, {}])
def test_save_load_round_trip(tmp_path, kw):
    _, net = pair(**kw)
    M.save(net, tmp_path / "net", meta={"update": 7})
    loaded, meta = M.load(tmp_path / "net")
    assert meta == {"update": 7} and loaded.cfg == net.cfg
    x = to_mx(torch_inputs(net.cfg))
    for k, v in net.outputs(x).items():
        np.testing.assert_array_equal(np.array(loaded.outputs(x)[k]), np.array(v))
    (tmp_path / "bad.safetensors.json").write_text('{"format": "other"}')
    mx.save_safetensors(str(tmp_path / "bad.safetensors"), {"a": mx.zeros(1)})
    with pytest.raises(ValueError):
        M.load(tmp_path / "bad")


@pytest.mark.parametrize("use_kernels", [True, False, "norm", "float16"])
def test_tiny_overfit_with_train_step(use_kernels):
    """32 random positions, a random legal move and result each: the compiled MLX train step
    (Adam) learns to pick each move and predict each result (graphnet's test_tiny_overfit)."""
    net = M.GraphNet(cfg(depth=2), use_kernels=bool(use_kernels), seed=0,
                     norm_kernels=use_kernels in ("norm", "float16"))
    TR.set_compute_dtype(net, "float16" if use_kernels == "float16" else "float32")
    b, size = 32, net.cfg.mask_size
    x = torch_inputs(net.cfg, b, seed=9)
    g = torch.Generator().manual_seed(2)
    mask = torch.zeros(b, size, dtype=torch.uint8)
    mask[:, [1, 2, 3, 7, 10]] = 1
    mask[:, 13:193] = 1
    mask[:, 193:212] = 1
    phases = torch.full((b,), 5)
    types, args, _ = actions.sample(torch.zeros(b, size), mask, phases, g)
    won = (torch.rand(b, generator=g) < 0.5).float()
    tables = TR.PolicyTables.from_engine(net.cfg)
    batch = {"x": tuple(t.numpy() for t in x), "mask": mask.numpy(), "phases": phases.numpy(),
             "target": TR.one_hot_target(types.numpy(), args.numpy(), phases.numpy(), tables, size),
             "value_target": won.numpy(), "aux_weight": np.ones(b, np.float32),
             "vp_margin": np.full(b, 15), "turns_left": np.zeros(b, np.int64),
             "own_corner": np.zeros((b, 54), np.int64), "own_edge": np.zeros((b, 72), np.int64)}
    step = TR.make_train_step(net, optim.Adam(learning_rate=3e-3), tables, aux=True)
    first = step(batch)
    for _ in range(299):
        last = step(batch)
    assert last["loss"] < first["loss"] / 5
    out = net.outputs(to_mx(x), aux=False)
    logits = torch.from_numpy(np.array(out["logits"]))
    logp, _ = actions.log_prob_entropy(logits, mask, phases, types, args)
    t, a = actions.mode(logits, mask, phases)
    assert logp.exp().mean() > 0.9
    assert ((t == types) & (a == args)).float().mean() > 0.95
    assert ((np.array(out["value"]) > 0.5) == won.numpy().astype(bool)).all()


@needs_gpu
def test_float16_inference_close():
    """set_dtype(float16) runs the same kernels in 16-bit (inference): logits within 0.02 of
    float32 on a randomized net, and the fused path stays active."""
    _, net = pair()
    x = to_mx(torch_inputs(net.cfg, 64))
    ref = np.array(net(x))
    half = M.GraphNet(net.cfg)
    half.update(net.parameters())
    half.set_dtype(mx.float16)
    assert half.kernels_active(half._inputs(x))
    got = np.array(half(x).astype(mx.float32))
    assert np.abs(got - ref).max() < 0.02 * max(1.0, np.abs(ref).max())


# ---- training-step kernels and half precision -------------------------------------------------------

@needs_gpu
@pytest.mark.parametrize("batch", [1, 31, 32, 33, 300])
def test_kernels_match_plain_at_every_chunk_boundary(batch):
    """The block kernels dispatch CHUNK = 32 boards at a time and the norm kernel sums gradients
    over groups of 256 rows: batches around both sizes, forward and gradients."""
    _, net = pair()
    x = to_mx(torch_inputs(net.cfg, batch))
    w = mx.array(np.random.default_rng(0).normal(size=(batch, net.cfg.mask_size)).astype(np.float32))
    out = {}
    for uk in (False, True):
        net.use_kernels = uk
        (loss, g) = nn.value_and_grad(net, lambda m: all_heads_loss(m.outputs(x), w))(net)
        out[uk] = (np.array(net(x)), {k: np.array(v) for k, v in tree_flatten(g)})
    np.testing.assert_allclose(out[True][0], out[False][0], atol=2e-5, rtol=1e-5)
    for k, ref in out[False][1].items():
        np.testing.assert_allclose(out[True][1][k], ref, rtol=1e-3, atol=1e-4 * np.abs(ref).max(), err_msg=k)


@needs_gpu
@pytest.mark.parametrize("kw", [{}, {"input_transform": "log1p"}, {"norm": "rms", "attention_layers": 1}])
def test_half_precision_training_gradients(kw):
    """compute_dtype = float16: float32 outputs and gradients close to the float32 network's, at
    a batch mean whose per-row gradients would underflow without the internal scale; the
    parameters stay float32 and untouched."""
    _, net = pair(**kw)
    b = 512
    x = to_mx(torch_inputs(net.cfg, b))
    w = mx.array(np.random.default_rng(0).normal(size=(b, net.cfg.mask_size)).astype(np.float32))
    grad = nn.value_and_grad(net, lambda m: all_heads_loss(m.outputs(x), w))
    before = {k: np.array(v) for k, v in tree_flatten(net.parameters())}
    _, ref = grad(net)
    TR.set_compute_dtype(net, "float16")
    out = net.outputs(x)
    assert all(v.dtype == mx.float32 for v in out.values())
    _, got = grad(net)
    for (k, r), (_, g) in zip(tree_flatten(ref), tree_flatten(got)):
        assert g.dtype == mx.float32
        r, g = np.array(r), np.array(g)
        assert np.linalg.norm(g - r) < 0.03 * np.linalg.norm(r), k
    for k, v in tree_flatten(net.parameters()):
        assert v.dtype == mx.float32
        np.testing.assert_array_equal(np.array(v), before[k])
    with pytest.raises(ValueError):
        TR.set_compute_dtype(net, "bfloat16")


@pytest.mark.parametrize("bad", [False, True])
def test_guarded_update_skips_non_finite_gradients(bad):
    from functools import partial
    nets = [M.GraphNet(cfg(depth=2)) for _ in range(2)]
    grads = [tree_map(lambda p: mx.ones_like(p) * 0.1, net.trainable_parameters()) for net in nets]
    opts = [optim.Adam(learning_rate=1e-2) for _ in nets]
    for net, opt, g in zip(nets, opts, grads):
        opt.init(net.trainable_parameters())
        opt.update(net, g)                       # non-trivial moments
    before = [np.array(v) for _, v in tree_flatten([nets[0].parameters(), opts[0].state])]
    state = [nets[0].state, opts[0].state]
    step = partial(mx.compile, inputs=state, outputs=state)(
        lambda g: TR.guarded_update(nets[0], opts[0], g))
    if bad:
        grads[0]["o_value"]["bias"] = mx.array([float("inf")])
    skipped = float(step(grads[0]))
    after = [np.array(v) for _, v in tree_flatten([nets[0].parameters(), opts[0].state])]
    if bad:
        assert skipped == 1
        for a, b in zip(after, before):
            np.testing.assert_array_equal(a, b)
    else:
        assert skipped == 0
        opts[1].update(nets[1], grads[1])
        for a, (_, b) in zip(after, tree_flatten([nets[1].parameters(), opts[1].state])):
            np.testing.assert_allclose(a, np.array(b), rtol=1e-6)
