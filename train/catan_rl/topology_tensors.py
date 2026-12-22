"""The board's fixed topology as numpy index tables and dense matrices, for graphnet.GraphNet.

Built in pure Python from the geometry that core/include/catan/topology.h documents, so it does
not need the compiled engine (tests/test_graphnet.py checks every table against ce.topology()
when the engine is importable):

    hexes     pointy-top, axial (q, r), row-major top to bottom (rows of 3, 4, 5, 4, 3)
    centre    hex (q, r) sits at (2q + r, 3r), x in units of sqrt(3)/2 and y in units of 1/2
    corners   clockwise from the top: offsets (0,-2) (1,-1) (1,1) (0,2) (-1,1) (-1,-1)
    sides     side i joins corner i and corner (i + 1) % 6: NE, E, SE, SW, W, NW
    vertices  numbered by position, sorted by (y, x)
    edges     numbered by midpoint, sorted by (y, x)
    ports     the 9 (hex, side) harbor slots of the printed frame, clockwise from top-left

Dense matrices (float32) are what the network multiplies by: message passing as one matmul per
topology op, entity-major ((N, B * d) operands), which jvstokes/catan measured faster than
index gathers. All of them, for the 54 corners (C), 72 edges (E), 19 tiles (T):

    corner_corner   (C, C)    A / deg: row v averages v's 2 or 3 neighbours (row-stochastic)
    corner_corner01 (C, C)    0/1 symmetric adjacency
    corner_tile     (C, T)    row v averages v's 1 to 3 land tiles (row-stochastic)
    tile_corner     (T, C)    row t averages t's 6 corners (row-stochastic, = 0/1 / 6)
    corner_edge     (C, E)    0/1 incidence: corner v touches edge e
    edge_corner_sum (E, C)    = corner_edge.T: row e sums e's 2 endpoints
    dir_gather      (2E, C)   directed edge k < E is edge k read from its 2nd endpoint toward
                              its 1st; k >= E is edge k - E from its 1st toward its 2nd. Row k
                              is one-hot on the message's source corner
    dir_scatter     (C, 2E)   averages the incoming directed messages at each destination
                              (row v: 1 / deg(v) on the directed edges that end at v)

dir_gather @ h gives each directed edge its source's state; adding the edge's own embedding and
a nonlinearity, then dir_scatter @ (...) gives each corner the mean of its incoming messages:
mean_u f(h_u + z_uv), the edge-conditioned message of the reference HexNet.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np

NUM_TILES = 19
NUM_CORNERS = 54
NUM_EDGES = 72
NUM_PORTS = 9

_ROWS = [(-2, range(0, 3)), (-1, range(-1, 3)), (0, range(-2, 3)), (1, range(-2, 2)),
         (2, range(-2, 1))]
_CORNER_OFFSETS = [(0, -2), (1, -1), (1, 1), (0, 2), (-1, 1), (-1, -1)]
_NEIGHBOR_DELTA = [(1, -1), (1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1)]  # across side i
# (hex, side) of each harbor slot, from topology.h's table.
_PORT_HEX_SIDE = [(0, 5), (1, 0), (6, 0), (11, 1), (15, 2), (17, 2), (16, 3), (12, 4), (3, 4)]


@dataclass(frozen=True)
class Topology:
    hex_coord: np.ndarray        # (T, 2) int (q, r)
    hex_corners: np.ndarray      # (T, 6) corner ids, clockwise from the top
    hex_edges: np.ndarray        # (T, 6) edge ids; side i joins corners i, i + 1
    hex_neighbors: np.ndarray    # (T, 6) tile across side i, -1 for sea
    edge_corners: np.ndarray     # (E, 2) ascending
    corner_pos: np.ndarray       # (C, 2) int (x, y) in topology.h's units
    port_edges: np.ndarray       # (9,) edge of each harbor slot
    port_corners: np.ndarray     # (9, 2) its corners, ascending
    port_hexes: np.ndarray       # (9,) the land hex it borders

    @property
    def corner_tiles(self) -> list[list[int]]:
        out: list[list[int]] = [[] for _ in range(NUM_CORNERS)]
        for t in range(NUM_TILES):
            for v in self.hex_corners[t]:
                out[int(v)].append(t)
        return [sorted(x) for x in out]

    @property
    def corner_neighbors(self) -> list[list[int]]:
        out: list[list[int]] = [[] for _ in range(NUM_CORNERS)]
        for a, b in self.edge_corners:
            out[int(a)].append(int(b))
            out[int(b)].append(int(a))
        return [sorted(x) for x in out]

    @property
    def corner_edges(self) -> list[list[int]]:
        out: list[list[int]] = [[] for _ in range(NUM_CORNERS)]
        for e, (a, b) in enumerate(self.edge_corners):
            out[int(a)].append(e)
            out[int(b)].append(e)
        return [sorted(x) for x in out]


@functools.lru_cache(maxsize=None)
def topology() -> Topology:
    coords = [(q, r) for r, qs in _ROWS for q in qs]
    assert len(coords) == NUM_TILES
    centre = [(2 * q + r, 3 * r) for q, r in coords]
    hex_pos = {c: h for h, c in enumerate(coords)}

    corner_xy = sorted({(cx + dx, cy + dy) for cx, cy in centre for dx, dy in _CORNER_OFFSETS},
                       key=lambda p: (p[1], p[0]))
    assert len(corner_xy) == NUM_CORNERS
    corner_id = {p: i for i, p in enumerate(corner_xy)}
    hex_corners = np.array([[corner_id[(cx + dx, cy + dy)] for dx, dy in _CORNER_OFFSETS]
                            for cx, cy in centre], np.int64)

    pairs = {tuple(sorted((int(hc[i]), int(hc[(i + 1) % 6])))) for hc in hex_corners
             for i in range(6)}

    def midpoint(p: tuple[int, int]) -> tuple[int, int]:  # doubled, (y, x) sort key
        (ax, ay), (bx, by) = corner_xy[p[0]], corner_xy[p[1]]
        return (ay + by, ax + bx)

    edges = sorted(pairs, key=midpoint)
    assert len(edges) == NUM_EDGES
    edge_id = {p: i for i, p in enumerate(edges)}
    hex_edges = np.array([[edge_id[tuple(sorted((int(hc[i]), int(hc[(i + 1) % 6]))))]
                           for i in range(6)] for hc in hex_corners], np.int64)
    hex_neighbors = np.array([[hex_pos.get((q + dq, r + dr), -1) for dq, dr in _NEIGHBOR_DELTA]
                              for q, r in coords], np.int64)
    edge_corners = np.array(edges, np.int64)
    port_edges = np.array([hex_edges[h, s] for h, s in _PORT_HEX_SIDE], np.int64)
    return Topology(
        hex_coord=np.array(coords, np.int64), hex_corners=hex_corners, hex_edges=hex_edges,
        hex_neighbors=hex_neighbors, edge_corners=edge_corners,
        corner_pos=np.array(corner_xy, np.int64), port_edges=port_edges,
        port_corners=edge_corners[port_edges], port_hexes=np.array([h for h, _ in _PORT_HEX_SIDE]))


@functools.lru_cache(maxsize=None)
def dense() -> dict[str, np.ndarray]:
    """The dense float32 matrices of the module docstring, by name."""
    topo = topology()
    C, E, T = NUM_CORNERS, NUM_EDGES, NUM_TILES
    cc = np.zeros((C, C), np.float32)
    ce_ = np.zeros((C, E), np.float32)
    for e, (a, b) in enumerate(topo.edge_corners):
        cc[a, b] = cc[b, a] = 1
        ce_[a, e] = ce_[b, e] = 1
    deg = cc.sum(1)
    ct = np.zeros((C, T), np.float32)
    for t, ring in enumerate(topo.hex_corners):
        ct[ring, t] = 1
    tc = ct.T / 6.0
    ct_mean = ct / ct.sum(1, keepdims=True)

    gather = np.zeros((2 * E, C), np.float32)
    scatter = np.zeros((C, 2 * E), np.float32)
    for e, (a, b) in enumerate(topo.edge_corners):
        gather[e, b] = 1          # message b -> a
        scatter[a, e] = 1 / deg[a]
        gather[E + e, a] = 1      # message a -> b
        scatter[b, E + e] = 1 / deg[b]
    return {
        "corner_corner": cc / deg[:, None],
        "corner_corner01": cc,
        "corner_tile": ct_mean,
        "tile_corner": tc.astype(np.float32),
        "corner_edge": ce_,
        "edge_corner_sum": np.ascontiguousarray(ce_.T),
        "dir_gather": gather,
        "dir_scatter": scatter,
    }


def rotation() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The 60-degree clockwise rotation of the board as permutations (tiles (T,), corners (C,),
    edges (E,)): entity i goes to entity perm[i]. Axial (q, r) -> (-r, q + r) turns the board
    clockwise, so corner c of hex h lands on corner (c + 1) % 6 of the rotated hex."""
    topo = topology()
    pos = {tuple(c): h for h, c in enumerate(topo.hex_coord.tolist())}
    tiles = np.array([pos[(-r, q + r)] for q, r in topo.hex_coord.tolist()], np.int64)
    corners = np.full(NUM_CORNERS, -1, np.int64)
    edges = np.full(NUM_EDGES, -1, np.int64)
    for h in range(NUM_TILES):
        for c in range(6):
            for table, perm in ((topo.hex_corners, corners), (topo.hex_edges, edges)):
                src, dst = table[h, c], table[tiles[h], (c + 1) % 6]
                if perm[src] not in (-1, dst):
                    raise AssertionError("rotation is not consistent")
                perm[src] = dst
    assert (corners >= 0).all() and (edges >= 0).all()
    return tiles, corners, edges


def reflection() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mirror left-right (x -> -x) as permutations (tiles, corners, edges), like rotation()."""
    topo = topology()
    corner_of = {tuple(p): i for i, p in enumerate(topo.corner_pos.tolist())}
    corners = np.array([corner_of[(-x, y)] for x, y in topo.corner_pos.tolist()], np.int64)
    edge_of = {tuple(p): e for e, p in enumerate(topo.edge_corners.tolist())}
    edges = np.array([edge_of[tuple(sorted((int(corners[a]), int(corners[b]))))]
                      for a, b in topo.edge_corners], np.int64)
    pos = {tuple(c): h for h, c in enumerate(topo.hex_coord.tolist())}
    # x = 2q + r -> -x with r fixed: q' = -q - r.
    tiles = np.array([pos[(-q - r, r)] for q, r in topo.hex_coord.tolist()], np.int64)
    return tiles, corners, edges
