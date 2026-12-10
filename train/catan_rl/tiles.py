"""The --arch tiles network: attention over the board's 19 tiles.

The MLP (policy.PolicyNet) reads the observation as one flat vector, so its first layer, most
of its weights, learns each tile separately, though what a tile is worth depends on the same
things everywhere: its number, its resource, its harbor, its neighbours, who has built around
it. TileNet reads every tile with the same weights and lets the tiles look at each other:

    tile tokens  each tile's TILE_FEATURES bytes (encode.h's tile block, log1p'd) -> Linear ->
                 LayerNorm, plus a learned embedding of the tile's position. Hex ids are
                 absolute (the board is never rotated), so position h is always the same place
                 and the net can learn which tiles are neighbours.
    attention    BLOCKS pre-LayerNorm transformer blocks over the 19 tokens: every tile attends
                 to every tile (HEADS heads), then a small per-tile MLP; a final LayerNorm.
    features     the tokens' mean and max over the tiles, concatenated with the rest of the
                 observation (the self, player and global blocks, log1p'd as PolicyNet does),
                 then `layers` x [Linear, LayerNorm, ReLU] of width `hidden`: features(), the
                 trunk's output, which a value head reads as it reads PolicyNet's.
    logits       a Linear from the features to all MASK_SIZE entries, like PolicyNet's head,
                 plus board logits read from the tokens: each tile scores its 6 corners for a
                 settlement and for a city, its 6 sides for a road, and itself for the robber;
                 a vertex's (an edge's) board logit is the mean of the scores its 1 to 3 (1 or
                 2) tiles gave it. The features summarize the board; the board logits say where.

Both output layers start with tiny weights (orthogonal, gain 0.01) and zero bias, so an
untrained net's logits are all about 0 and it plays like the random bot, as PolicyNet does.

Why these choices. A probe: imitate the greedy bot (300k of its decisions on training boards,
3000 Adam steps of 256), scored on 40k decisions from boards never trained on (held-out
log-loss; how often the most likely move is greedy's, by the kind of argument):

                                     log-loss  robber tile  settlement  city   road
    MLP (hidden 256, 2 layers)         0.91        46%         58%      66%    34%
    tiles, pooled features only        0.93         8%         51%      63%    31%
    tiles + flattened tokens (19x16)   0.69        82%         61%      61%    40%
    tiles + board logits (this net)    0.53        84%         65%      89%    58%

  - Mean and max pooling cannot say which tile is which (the robber's tile stays at chance);
    the board logits say where, with weights shared by every tile, and carry over to new
    boards (log-loss about 0.47 on the last training batches, 0.53 held out; the MLP's about
    0.60 and 0.91).
  - DIM 32 with 2 heads scored the same as 64 with 4 (0.53, 0.52) or 32 with 4, at about half
    the training cost of 64 with 4. On one CPU thread it still costs more than the MLP: a
    forward and backward pass over 4096 moves about 4x (19 tokens per move make every per-token
    step long; a PPO update's optimize() about 3x), Agent.act about 1.7x to 2x at 8 rows (what
    a rollout step sends) and 2.4x at 64.
  - Position embeddings starting at std 0.02 did as well as std 1.

In PPO pilots (2 seeds each: 100 updates against random bots, 200 against greedy ones with
reward vp) it learned at least as fast per update as the MLP (against random: 96.5% at update
60, the MLP 93.5% and 89.5%, both about 95% at 100; against greedy both reached about 4.4 VP),
but not per second of CPU.

In C++. infer/include/catan/tilenet.h runs the same function (export.py writes its weights,
cpp_rollout.py and `--rollout cpp` play it), with logits equal to torch's to float rounding
(about 1e-6 relative) and the board map built from the engine's own topology. There a forward
pass costs about 2x the MLP's (28 us against 15 on one M3 Pro core), a whole decision of a game
against greedy bots about 1.8x (32 us against 18), and a 128-game update's games take 0.33 s on
one thread and 0.07 s on six, where the Python loop takes 0.5 to 0.7 s.
"""

import torch
import torch.nn.functional as F
from torch import nn

from catan_rl.engine import ce

DIM = 32         # width of a tile token
HEADS = 2        # attention heads (DIM // HEADS per head)
BLOCKS = 2       # transformer blocks
FF = 2 * DIM     # width of each block's per-tile MLP

TILES_AT, TILES, TILE_FEATURES = ce.OBS_SECTIONS["tiles"]  # offset, rows, bytes per row
# The other sections (self, players, global) follow the tiles and fill the rest of the
# observation; the trunk reads them as one slice.
_REST = [(at, rows * width) for name, (at, rows, width) in ce.OBS_SECTIONS.items()
         if name != "tiles"]
REST_AT = min(at for at, _ in _REST)
if (REST_AT != TILES_AT + TILES * TILE_FEATURES
        or REST_AT + sum(size for _, size in _REST) != ce.OBS_SIZE):
    raise ImportError("tiles.py expects the tile block first and the other blocks right after "
                      f"it, filling the observation: got {ce.OBS_SECTIONS}")
# Each tile scores its 6 corners for a settlement, its 6 corners for a city, its 6 sides for a
# road and itself for the robber, in that order.
CORNERS = SIDES = 6
BOARD_SCORES = 2 * CORNERS + SIDES + 1


def board_map() -> torch.Tensor:
    """(TILES * BOARD_SCORES, MASK_SIZE) float32: board_scores.flatten(1) @ board_map() puts
    each mask entry's board logit in place, the mean of the scores its tiles gave it. Corner
    c of tile h is topology's hex_vertices[h][c], side s is hex_edges[h][s]."""
    topology = ce.topology()
    section = {name: at for name, (at, _) in ce.MASK_SECTIONS.items()}
    m = torch.zeros(TILES, BOARD_SCORES, ce.MASK_SIZE, dtype=torch.float64)
    for h in range(TILES):
        for c, vertex in enumerate(topology["hex_vertices"][h]):
            m[h, c, section["settlement"] + vertex] = 1
            m[h, CORNERS + c, section["city"] + vertex] = 1
        for s, edge in enumerate(topology["hex_edges"][h]):
            m[h, 2 * CORNERS + s, section["edge"] + edge] = 1
        m[h, 2 * CORNERS + SIDES, section["tile"] + h] = 1
    m = m.reshape(TILES * BOARD_SCORES, ce.MASK_SIZE)
    # A column sums the scores of its tiles; dividing by their number makes it their mean.
    return (m / m.sum(dim=0).clamp(min=1)).to(torch.float32)


class Block(nn.Module):
    """A pre-LayerNorm transformer block: x + attention(LN(x)), then + mlp(LN(x))."""

    def __init__(self, dim: int, heads: int, ff: int):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim {dim} is not a multiple of heads {heads}")
        self.heads = heads
        self.attn_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)  # queries, keys and values in one matrix product
        self.attn_out = nn.Linear(dim, dim)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp_in = nn.Linear(dim, ff)
        self.mlp_out = nn.Linear(ff, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, T, dim) -> (B, T, dim)."""
        batch, tokens, dim = x.shape
        # (B, T, 3 * dim) -> three (B, heads, T, dim / heads) views, without copying.
        q, k, v = self.qkv(self.attn_norm(x)).view(
            batch, tokens, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)
        # One fused kernel (softmax(q k^T / sqrt(d)) v); faster than spelling it out, even at a
        # rollout's 8 rows.
        attended = F.scaled_dot_product_attention(q, k, v)
        x = x + self.attn_out(attended.transpose(1, 2).reshape(batch, tokens, dim))
        return x + self.mlp_out(F.relu(self.mlp_in(self.mlp_norm(x))))


class TileNet(nn.Module):
    """observation (B, OBS_SIZE) -> logits (B, MASK_SIZE), like PolicyNet, with attention over
    the tiles (see the module docstring). `hidden` and `layers` size the trunk as they size
    PolicyNet's MLP; dim, heads, blocks and ff size the tile tokens and their blocks."""

    def __init__(self, hidden: int = 256, layers: int = 2, *, dim: int = DIM,
                 heads: int = HEADS, blocks: int = BLOCKS, ff: int = FF):
        super().__init__()
        self.tile_embed = nn.Linear(TILE_FEATURES, dim)  # one Linear, shared by every tile
        self.tile_norm = nn.LayerNorm(dim)
        # Small next to the LayerNorm'd features (std 1), as in GPT-2 and BERT: training grows
        # what the tokens need.
        self.position = nn.Parameter(torch.randn(TILES, dim) * 0.02)
        self.blocks = nn.Sequential(*(Block(dim, heads, ff) for _ in range(blocks)))
        self.final_norm = nn.LayerNorm(dim)

        trunk: list[nn.Module] = []
        width = 2 * dim + (ce.OBS_SIZE - REST_AT)  # mean and max of the tokens, and the rest
        for _ in range(layers):
            trunk += [nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.ReLU()]
            width = hidden
        self.body = nn.Sequential(*trunk)
        self.head = nn.Linear(width, ce.MASK_SIZE)
        self.board_head = nn.Linear(dim, BOARD_SCORES)  # shared by every tile, like tile_embed
        for out in (self.head, self.board_head):
            # As in PolicyNet: every logit starts near 0, so the untrained net plays like the
            # random bot.
            nn.init.orthogonal_(out.weight, gain=0.01)
            nn.init.zeros_(out.bias)
        # A constant of the board's topology, not a weight: not saved in state_dict.
        self.register_buffer("board_map", board_map(), persistent=False)

    def tile_tokens(self, obs: torch.Tensor) -> torch.Tensor:
        """obs (B, OBS_SIZE), uint8 or float, on the net's device -> the final tile tokens
        (B, TILES, dim): token h belongs to tile (hex) h."""
        return self._tokens(torch.log1p(obs.float()))

    def _tokens(self, x: torch.Tensor) -> torch.Tensor:
        """x: the log1p'd observation."""
        tiles = x[:, TILES_AT:TILES_AT + TILES * TILE_FEATURES].reshape(-1, TILES, TILE_FEATURES)
        tokens = self.tile_norm(self.tile_embed(tiles)) + self.position
        return self.final_norm(self.blocks(tokens))

    def _tokens_and_features(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.log1p(obs.float())
        tokens = self._tokens(x)
        trunk_in = torch.cat([tokens.mean(dim=1), tokens.amax(dim=1), x[:, REST_AT:]], dim=1)
        return tokens, self.body(trunk_in)

    def _logits(self, tokens: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        board = self.board_head(tokens).flatten(1)  # (B, TILES * BOARD_SCORES)
        return torch.addmm(self.head(features), board, self.board_map)

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        """obs (B, OBS_SIZE), uint8 or float, on the net's device -> the trunk's output
        (B, hidden), what a value head reads."""
        return self._tokens_and_features(obs)[1]

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: uint8 or float, on the net's device."""
        return self._logits(*self._tokens_and_features(obs))


class TileActorCriticNet(TileNet):
    """A TileNet plus a critic, as actor_critic.ActorCriticNet is a PolicyNet plus one:
    logits_and_value(obs) gives both outputs, the value read from features() by a Linear with
    small initial weights (every value starts near 0)."""

    def __init__(self, hidden: int = 256, layers: int = 2, **sizes):
        super().__init__(hidden, layers, **sizes)
        self.value_head = nn.Linear(self.head.in_features, 1)
        nn.init.orthogonal_(self.value_head.weight, gain=0.01)
        nn.init.zeros_(self.value_head.bias)

    def logits_and_value(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """obs (B, OBS_SIZE), uint8 or float, on the net's device -> (logits (B, MASK_SIZE),
        equal to forward(obs); value (B,) float32)."""
        tokens, features = self._tokens_and_features(obs)  # one pass, read by all three heads
        return self._logits(tokens, features), self.value_head(features).squeeze(-1)
