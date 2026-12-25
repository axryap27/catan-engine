"""ce.graph_playouts (selfplay/playout.h) through the bindings, on a tiny net: shapes, common random
numbers, agreement with GraphPlayer's own moves, a served forward, and bad arguments. The playout
itself is tested in selfplay/tests/test_playout.cpp."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from catan_rl import graphnet as G, graphnet_export  # noqa: E402
from catan_rl.engine import ce  # noqa: E402
from catan_rl.mlx_net import az as AZ, convert, model as M  # noqa: E402

pytestmark = pytest.mark.skipif(not hasattr(ce, "graph_playouts"),
                                reason="this catan_engine build has no graph_playouts")


@pytest.fixture(scope="module")
def nets(tmp_path_factory):
    cfg = G.GraphConfig(**ce.GRAPH_SIZES, width=8, hidden=8, global_width=16, head=16, depth=2, aux_heads=False)
    net = M.GraphNet(cfg, seed=1)
    path = tmp_path_factory.mktemp("net") / "net.bin"
    graphnet_export.write(convert.mlx_to_torch(net), path, ce.GRAPH_FEATURE_VERSION)
    return net, ce.GraphNet(path.read_bytes())


def position(plies=60):
    g = ce.Game(4, variant="dcog1v1")
    while g.ply < plies or len(g.legal_actions()) < 2:
        g.step(*g.greedy_action())
    return g


def test_shapes_and_common_random_numbers(nets):
    g = position()
    a, b = g.legal_actions()[:2]
    r = ce.graph_playouts(nets[1], [g, g, g], [[a], [a], [b]], [5, 5, 5], samples=6, horizons=[0, 4], threads=2)
    assert r["result"].shape == r["evaluations"].shape == (3, 6) and r["value"].shape == (3, 6, 2)
    assert set(np.unique(r["result"])) <= {0, 0.5, 1}
    assert ((r["value"] >= 0) & (r["value"] <= 1)).all()
    assert 0 < r["rows"] < r["evaluations"].sum()  # the equal jobs share rows
    for k in r.keys() - {"rows"}:
        np.testing.assert_array_equal(r[k][0], r[k][1])
    late = ce.graph_playouts(nets[1], [g], [[a]], [5], samples=3, first_sample=3, horizons=[0, 4])
    np.testing.assert_array_equal(late["value"][0], r["value"][0, 3:])
    other = ce.graph_playouts(nets[1], [g], [[a]], [6], samples=6, horizons=[0, 4])
    assert (other["value"][0] != r["value"][0]).any()


def test_a_served_forward_is_close_to_the_cpu(nets):
    g = position()
    kw = dict(samples=4, horizons=[0], to_end=False)
    cpu = ce.graph_playouts(nets[1], [g], [[g.legal_actions()[0]]], [0], **kw)
    gpu = ce.graph_playouts(nets[1], [g], [[g.legal_actions()[0]]], [0], threads=2,
                            forward=AZ.MLXForward(nets[0], half=False), **kw)
    np.testing.assert_allclose(gpu["value"], cpu["value"], atol=1e-4)
    np.testing.assert_array_equal(gpu["result"], gpu["value"][:, :, 0])


def test_recorded_inputs_give_the_recorded_values(nets):
    g = position()
    r = ce.graph_playouts(nets[1], [g, g], [[a] for a in g.legal_actions()[:2]], [0, 0], samples=4, horizons=[1],
                          to_end=False, record=3)
    assert r["input"].shape == (2, 3, ce.GRAPH_INPUT_SIZE) and r["input"].dtype == np.float16
    live = r["input_mine"] != 255
    assert live.any()
    v = nets[1].forward(r["input"][live].astype(np.float32))[1]
    p = 1 / (1 + np.exp(-np.asarray(v)))
    np.testing.assert_allclose(np.where(r["input_mine"][live] == 1, p, 1 - p), r["value"][:, :3, 0][live], atol=2e-3)


def test_bad_arguments(nets):
    g = position()
    ok = [g.legal_actions()[0]]
    for games, first, streams, kw in (([g], [], [0], {}), ([g], [ok], [], {}), ([g], [[(99, 0)]], [0], {}),
                                      ([g], [ok], [0], dict(samples=0)), ([g], [ok], [0], dict(to_end=False)),
                                      ([g], [ok], [0], dict(simulations=-1)), ([g], [ok], [0], dict(batch=0))):
        with pytest.raises(ValueError):
            ce.graph_playouts(nets[1], games, first, streams, **{"samples": 1, **kw})
