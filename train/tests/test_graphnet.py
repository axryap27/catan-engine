"""Tests for catan_rl.graphnet (GraphNet) and catan_rl.topology_tensors."""

import numpy as np
import pytest
import torch

from catan_rl import actions
from catan_rl import graphnet as G
from catan_rl import topology_tensors as tt

SIZES = dict(corner_features=7, edge_features=3, tile_features=5, global_features=11)
needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(),
                               reason="needs an Apple GPU (torch.backends.mps)")


def make(seed=0, **kw) -> G.GraphNet:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return G.GraphNet(G.GraphConfig(**{**SIZES, "width": 32, "hidden": 32,
                                           "global_width": 48, "head": 48, "depth": 4, **kw}))


def inputs(cfg, batch=6, seed=1) -> G.GraphInputs:
    return G.random_inputs(cfg, batch, generator=torch.Generator().manual_seed(seed))


def randomize(net, seed=3):
    """Gives every parameter random values (the heads start near 0, which would make
    equivariance tests trivially pass)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    return net


# ---- topology --------------------------------------------------------------------------------

def test_topology_matches_engine():
    ce = pytest.importorskip("catan_rl.engine").ce
    ref, t = ce.topology(), tt.topology()
    assert (t.hex_corners == np.array(ref["hex_vertices"])).all()
    assert (t.hex_edges == np.array(ref["hex_edges"])).all()
    assert (t.edge_corners == np.array(ref["edge_vertices"])).all()
    nb = np.array([[-1 if x is None else x for x in row] for row in ref["hex_neighbors"]])
    assert (t.hex_neighbors == nb).all()
    assert t.corner_tiles == [list(x) for x in ref["vertex_hexes"]]
    assert t.corner_neighbors == [list(x) for x in ref["vertex_vertices"]]
    assert t.corner_edges == [list(x) for x in ref["vertex_edges"]]
    ports = [(int(t.port_edges[i]), *map(int, t.port_corners[i]), int(t.port_hexes[i]))
             for i in range(tt.NUM_PORTS)]
    assert ports == [tuple(p) for p in ref["port_slots"]]


def test_default_mask_sections_match_engine():
    ce = pytest.importorskip("catan_rl.engine").ce
    assert G.engine_mask_sections() == tuple(
        sorted(((n, s, k) for n, (s, k) in ce.MASK_SECTIONS.items()), key=lambda x: x[1]))


def test_dense_matrices():
    m = tt.dense()
    cc01 = m["corner_corner01"]
    assert (cc01 == cc01.T).all() and (np.diag(cc01) == 0).all()
    assert cc01.sum() == 2 * tt.NUM_EDGES
    assert set(cc01.sum(1)) == {2.0, 3.0}
    for name in ("corner_corner", "corner_tile", "tile_corner", "dir_scatter"):
        np.testing.assert_allclose(m[name].sum(1), 1, rtol=1e-6)
    assert (m["corner_edge"].sum(0) == 2).all()
    assert (m["edge_corner_sum"] == m["corner_edge"].T).all()
    assert (m["dir_gather"].sum(1) == 1).all()
    # corner-tile and tile-corner have the same support (each corner of a tile, both ways).
    assert ((m["corner_tile"] > 0) == (m["tile_corner"].T > 0)).all()
    assert (m["tile_corner"] > 0).sum(1).tolist() == [6] * tt.NUM_TILES
    # Scatter after gather is the normalised adjacency: messages travel along edges only.
    np.testing.assert_allclose(m["dir_scatter"] @ m["dir_gather"], m["corner_corner"], atol=1e-6)


@pytest.mark.parametrize("sym", [tt.rotation, tt.reflection])
def test_symmetries_are_automorphisms(sym):
    pt, pc, pe = sym()
    for p, n in ((pt, tt.NUM_TILES), (pc, tt.NUM_CORNERS), (pe, tt.NUM_EDGES)):
        assert sorted(p.tolist()) == list(range(n))
    m = tt.dense()
    for name, rows, cols in (("corner_corner01", pc, pc), ("corner_tile", pc, pt),
                             ("tile_corner", pt, pc), ("corner_edge", pc, pe)):
        a = m[name]
        permuted = np.empty_like(a)
        permuted[np.ix_(rows, cols)] = a
        assert (permuted == a).all(), name


def test_rotation_has_order_six():
    pt, pc, pe = tt.rotation()
    for p in (pt, pc, pe):
        q = np.arange(len(p))
        for k in range(1, 7):
            q = p[q]
            assert (q == np.arange(len(p))).all() == (k == 6)


# ---- shapes and layout -----------------------------------------------------------------------

def test_shapes_and_flat_input():
    net = make()
    cfg = net.cfg
    x = inputs(cfg)
    out = net.outputs(x)
    assert out["logits"].shape == (6, cfg.mask_size)
    assert out["value_logit"].shape == out["value"].shape == (6,)
    assert out["vp_margin"].shape == (6, 2 * cfg.vp_margin_max + 1)
    assert out["turns_left"].shape == (6, len(cfg.turn_bins))
    assert out["own_corner"].shape == (6, 54, G.OWN_CORNER_CLASSES)
    assert out["own_edge"].shape == (6, 72, G.OWN_EDGE_CLASSES)
    flat = torch.cat([x.corners.flatten(1), x.edges.flatten(1), x.tiles.flatten(1), x.glob], 1)
    assert flat.shape[1] == cfg.flat_size
    with torch.no_grad():
        torch.testing.assert_close(net(flat), net(x))
        torch.testing.assert_close(net(tuple(x)), net(x))
    logits, value = net.logits_and_value(x)
    torch.testing.assert_close(logits, out["logits"])
    assert ((value > 0) & (value < 1)).all()
    assert net(G.random_inputs(cfg, 0)).shape == (0, cfg.mask_size)


def test_untrained_net_is_near_uniform():
    net = make()
    out = net.outputs(inputs(net.cfg, 32))
    assert out["logits"].abs().max() < 0.2
    assert (out["value"] - 0.5).abs().max() < 0.05


def test_board_logits_land_in_mask_sections():
    """Each board section is its head's output, at MASK_SECTIONS' offsets."""
    net = randomize(make())
    x = inputs(net.cfg)
    with torch.no_grad():
        out = net.outputs(x)
        sec = {n: (s, k) for n, s, k in net.cfg.mask_sections}
        ac, at, ag, ze, z = net._body(net._inputs(x))
        c = net.ctx(ag)[None]
        corner = net.o_corner(torch.nn.functional.gelu(net.h_corner(ac) + c)).transpose(0, 1)
        tile = net.o_tile(torch.nn.functional.gelu(net.h_tile(at) + c)).transpose(0, 1)
        glob = net.o_glob(z)

    def part(name):
        s, k = sec[name]
        return out["logits"][:, s:s + k]
    torch.testing.assert_close(part("settlement"), corner[..., 0])
    torch.testing.assert_close(part("city"), corner[..., 1])
    torch.testing.assert_close(part("tile"), tile[..., 0])
    s0, k0 = sec["type"]
    torch.testing.assert_close(part("type"), glob[:, :k0])


def test_custom_mask_layout():
    """A 1v1 layout with one player slot: the player section shrinks, others follow."""
    layout = (("type", 0, 13), ("settlement", 13, 54), ("city", 67, 54), ("edge", 121, 72),
              ("tile", 193, 19), ("devcard", 212, 5), ("player", 217, 1), ("resource", 218, 5))
    net = make(mask_sections=layout)
    assert net(inputs(net.cfg)).shape == (6, 223)
    with pytest.raises(ValueError):
        make(mask_sections=(("type", 0, 13), ("settlement", 14, 54)))


def test_config_validation():
    with pytest.raises(ValueError):
        make(norm="batch")
    with pytest.raises(ValueError):
        make(attention_layers=1, attention_heads=5)
    with pytest.raises(ValueError):
        make().split_flat(torch.zeros(2, 3))


# ---- masking ---------------------------------------------------------------------------------

def test_masked_distribution_on_real_masks(positions):
    """The net's logits drive actions.py's two-part distribution: only legal moves are drawn,
    illegal ones have probability 0, and log-probs agree with log_prob_entropy."""
    net = randomize(make())
    n = len(positions)
    with torch.no_grad():
        logits = net(inputs(net.cfg, n, seed=5))
    assert logits.shape == positions.mask.shape
    mask = torch.from_numpy(positions.mask)
    phases = torch.from_numpy(positions.phases)
    g = torch.Generator().manual_seed(0)
    for _ in range(5):
        types, args, logp = actions.sample(logits, mask, phases, g)
        for i in range(n):
            assert (int(types[i]), int(args[i])) in {tuple(m) for m in positions.legal[i]}
        lp, ent = actions.log_prob_entropy(logits, mask, phases, types, args)
        torch.testing.assert_close(lp, logp)
        assert torch.isfinite(ent).all() and (ent >= -1e-5).all()
    masked = actions.masked_logits(logits, mask)
    p_type = torch.softmax(masked[:, :13], -1)
    assert (p_type[mask[:, :13] == 0] == 0).all()


def test_masked_distribution_synthetic():
    net = randomize(make())
    b, size = 64, net.cfg.mask_size
    g = torch.Generator().manual_seed(1)
    mask = (torch.rand(b, size, generator=g) < 0.3).to(torch.uint8)
    # Legal types: ROLL, END_TURN (no argument) and BUILD_SETTLEMENT, with at least one
    # legal settlement corner (the engine guarantees a legal type has a legal argument).
    mask[:, :13] = 0
    mask[:, [0, 2, 10]] = 1
    mask[:, 13] = 1
    phases = torch.full((b,), 5)
    logits = net(inputs(net.cfg, b))
    types, args, _ = actions.sample(logits, mask, phases, g)
    sec = actions.arg_sections(types, phases)
    cols = actions._SECTION_COLUMNS[sec, args]
    legal_arg = torch.where(sec == 0, torch.ones_like(types, dtype=torch.bool),
                            mask[torch.arange(b), cols.clamp(max=size - 1)].bool())
    assert mask[torch.arange(b), types].bool().all() and legal_arg.all()


# ---- equivariance ----------------------------------------------------------------------------

def _permute_inputs(x, pt, pc, pe):
    """Entity i moves to perm[i]: new[:, perm[i]] = old[:, i]."""
    def apply(t, p):
        out = torch.empty_like(t)
        out[:, torch.from_numpy(p)] = t
        return out
    return G.GraphInputs(apply(x.corners, pc), apply(x.edges, pe), apply(x.tiles, pt), x.glob)


@pytest.mark.parametrize("attention", [0, 1])
@pytest.mark.parametrize("sym", [tt.rotation, tt.reflection])
def test_equivariance(sym, attention):
    net = randomize(make(attention_layers=attention)).double()
    pt, pc, pe = sym()
    x = G.GraphInputs(*(t.double() for t in inputs(net.cfg)))
    with torch.no_grad():
        a = net.outputs(x)
        b = net.outputs(_permute_inputs(x, pt, pc, pe))
    sec = {n: (s, k) for n, s, k in net.cfg.mask_sections}
    perms = {"settlement": pc, "city": pc, "edge": pe, "tile": pt}
    for name, (s, k) in sec.items():
        la, lb = a["logits"][:, s:s + k], b["logits"][:, s:s + k]
        if name in perms:
            torch.testing.assert_close(lb[:, torch.from_numpy(perms[name])], la)
        else:
            torch.testing.assert_close(lb, la)
    torch.testing.assert_close(b["value_logit"], a["value_logit"])
    torch.testing.assert_close(b["vp_margin"], a["vp_margin"])
    torch.testing.assert_close(b["own_corner"][:, torch.from_numpy(pc)], a["own_corner"])
    torch.testing.assert_close(b["own_edge"][:, torch.from_numpy(pe)], a["own_edge"])


def test_messages_are_local():
    """With depth 1 a corner's logit depends only on itself, its neighbours and its tiles
    (through the board path), and through the global stream on nothing (depth 1 has no global
    update): changing a far corner's features leaves the corner's logit unchanged."""
    net = randomize(make(depth=1, global_every=2)).double()
    x = G.GraphInputs(*(t.double() for t in inputs(net.cfg, 2)))
    topo = tt.topology()
    v = 0
    near = {v, *topo.corner_neighbors[v]}
    for t in topo.corner_tiles[v]:
        near |= set(topo.hex_corners[t].tolist())
    far = next(u for u in range(54) if u not in near and
               not set(topo.corner_tiles[u]) & set(topo.corner_tiles[v]))
    y = x.corners.clone()
    y[:, far] += 1.0
    with torch.no_grad():
        # the corner head reads the global context and pools only via the trunk, so compare
        # the body's corner state directly
        ac0 = net._body(net._inputs(x))[0][v]
        ac1 = net._body(net._inputs(G.GraphInputs(y, x.edges, x.tiles, x.glob)))[0][v]
    torch.testing.assert_close(ac0, ac1)


# ---- parameters, gradients, save/load ----------------------------------------------------------

def test_default_param_count():
    net = G.GraphNet(G.GraphConfig(**G.PROPOSED_SIZES))
    n = G.num_params(net)
    assert 400_000 < n < 600_000, n
    assert sum(G.param_breakdown(net).values()) == n
    # The topology matrices are buffers, not parameters, and are not saved.
    assert not any(k in net.state_dict() for k in tt.dense())
    assert net.cfg.width == 64 and net.cfg.depth == 6


@pytest.mark.parametrize("kw", [{}, {"norm": "rms"}, {"attention_layers": 2}])
def test_gradient_reaches_every_parameter(kw):
    net = make(**kw)
    out = net.outputs(inputs(net.cfg, 8))
    loss = (out["logits"].logsumexp(-1).mean() + out["value_logit"].pow(2).mean()
            + out["vp_margin"].logsumexp(-1).mean() + out["turns_left"].logsumexp(-1).mean()
            + out["own_corner"].logsumexp(-1).mean() + out["own_edge"].logsumexp(-1).mean())
    loss.backward()
    dead = [n for n, p in net.named_parameters() if p.grad is None or p.grad.abs().max() == 0]
    assert not dead


def test_save_load_round_trip(tmp_path):
    net = randomize(make(norm="rms", attention_layers=1))
    path = tmp_path / "net.pt"
    G.save(net, path, meta={"update": 7})
    loaded, meta = G.load(path)
    assert meta == {"update": 7} and loaded.cfg == net.cfg
    x = inputs(net.cfg)
    with torch.no_grad():
        for k, v in net.outputs(x).items():
            torch.testing.assert_close(loaded.outputs(x)[k], v)
    torch.save({"format": "other"}, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        G.load(tmp_path / "bad.pt")


def test_loss_helpers():
    net = make()
    out = net.outputs(inputs(net.cfg, 4))
    assert torch.isclose(G.value_loss(out["value_logit"], torch.tensor([0., 1, 1, 0])),
                         torch.tensor(np.log(2), dtype=torch.float32), atol=0.05)
    assert G.vp_margin_class(torch.tensor([-20, 0, 3, 40]), 15).tolist() == [0, 15, 18, 30]
    assert G.turns_left_class(torch.tensor([0, 1, 2, 69, 70, 500]), net.cfg.turn_bins).tolist() \
        == [0, 0, 1, 10, 11, 11]
    targets = {"vp_margin": torch.tensor([15, 16, 0, 30]), "turns_left": torch.tensor([0, 1, 2, 3]),
               "own_corner": torch.zeros(4, 54, dtype=torch.long),
               "own_edge": torch.zeros(4, 72, dtype=torch.long)}
    loss, parts = G.aux_loss(out, targets, torch.tensor([1., 1, 0, 0]))
    assert set(parts) == {"vp_margin", "turns_left", "own_corner", "own_edge"}
    assert torch.isfinite(loss)
    zero, _ = G.aux_loss(out, targets, torch.zeros(4))
    assert zero == 0


# ---- learning ---------------------------------------------------------------------------------

def test_tiny_overfit():
    """32 random positions, a random legal move and a random result each: the net learns to
    pick each position's move and predict its result."""
    torch.manual_seed(0)
    net = make(depth=2)
    b, size = 32, net.cfg.mask_size
    x = inputs(net.cfg, b, seed=9)
    g = torch.Generator().manual_seed(2)
    mask = torch.zeros(b, size, dtype=torch.uint8)
    mask[:, [1, 2, 3, 7, 10]] = 1  # road, settlement, city, robber, end turn
    mask[:, 13:193] = 1            # every settlement, city and edge arg
    mask[:, 193:212] = 1           # every tile
    phases = torch.full((b,), 5)
    types, args, _ = actions.sample(torch.zeros(b, size), mask, phases, g)
    won = (torch.rand(b, generator=g) < 0.5).float()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(300):
        out = net.outputs(x, aux=False)
        logp, _ = actions.log_prob_entropy(out["logits"], mask, phases, types, args)
        loss = -logp.mean() + G.value_loss(out["value_logit"], won)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        out = net.outputs(x, aux=False)
        logp, _ = actions.log_prob_entropy(out["logits"], mask, phases, types, args)
        t, a = actions.mode(out["logits"], mask, phases)
    assert logp.exp().mean() > 0.9
    assert ((t == types) & (a == args)).float().mean() > 0.95
    assert ((out["value"] > 0.5).float() == won).all()


# ---- devices ----------------------------------------------------------------------------------

@needs_mps
def test_mps_matches_cpu():
    net = randomize(make(attention_layers=1))
    x = inputs(net.cfg, 16)
    with torch.no_grad():
        cpu = net.outputs(x)
        net_m = net.to("mps")
        mps = net_m.outputs(G.GraphInputs(*(t.to("mps") for t in x)))
    for k, v in cpu.items():
        torch.testing.assert_close(mps[k].cpu(), v, rtol=1e-3, atol=1e-3)
    out = net_m.outputs(G.GraphInputs(*(t.to("mps") for t in x)))
    (out["logits"].sum() + out["value_logit"].sum() + out["vp_margin"].sum()).backward()
    for name, p in net_m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
