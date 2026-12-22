"""Star Drop agent: a MaskablePPO policy with a features extractor that
derives extra features from the standard 594-number observation.

Everything is computed inside the network from `batch.obs()`, so the trained
model plugs straight into `stardrop.replay.make_submission(model, ...)` and
each move is still one forward pass (no simulator, no look-ahead).

Extra features (all from the observation itself):
  * the board as exponent planes (one-hot 1..16) + an empty plane
  * the board relative to the current tile (one-hot of exponent - cur, -8..8)
  * cells equal to the current tile / to the next tile
  * per column: height, full flag, and for the current and the next tile how
    many equal neighbours (below, left, right) the landing cell has, whether
    a full column's top tile equals the tile, and the top tile relative to it
"""
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

ROWS, COLS, L = 7, 5, 16
BOARD = ROWS * COLS * L          # 560
REL = 8                          # relative exponent window -8..8


def decode(obs):
    """obs (B, 594) -> ex (B,7,5) exponents (0 empty), cur_e, nxt_e (B,), star flags."""
    B = obs.shape[0]
    board = obs[:, :BOARD].view(B, ROWS, COLS, L)
    lv = torch.arange(1, L + 1, device=obs.device, dtype=obs.dtype)
    ex = (board * lv).sum(-1)                                  # (B,7,5)
    cur = obs[:, BOARD:BOARD + L + 1]
    nxt = obs[:, BOARD + L + 1:BOARD + 2 * (L + 1)]
    cur_e = (cur[:, :L] * lv).sum(-1)
    nxt_e = (nxt[:, :L] * lv).sum(-1)
    return board, ex, cur_e, cur[:, L], nxt_e, nxt[:, L]


def column_features(ex, t_e, t_star):
    """Per-column features for dropping tile t (exponent t_e, or star)."""
    B = ex.shape[0]
    filled = (ex > 0)
    h = filled.sum(1)                                          # (B,5) heights
    full = (h >= ROWS)
    # pad with -1 so out-of-board never matches
    pad = torch.full((B, ROWS + 2, COLS + 2), -1.0, device=ex.device, dtype=ex.dtype)
    pad[:, 1:-1, 1:-1] = ex
    cols = torch.arange(COLS, device=ex.device).expand(B, COLS)
    r = h.clamp(max=ROWS - 1)                                  # landing row (top if full)
    bidx = torch.arange(B, device=ex.device).unsqueeze(1).expand(B, COLS)
    pr, pc = r + 1, cols + 1                                   # padded coords
    below = pad[bidx, pr - 1, pc]
    left = pad[bidx, pr, pc - 1]
    right = pad[bidx, pr, pc + 1]
    top = torch.where(h > 0, pad[bidx, h, pc], torch.zeros_like(below))   # top tile (h-1 -> padded h)
    te = t_e.unsqueeze(1)
    not_full = (~full).to(ex.dtype)
    k = ((below == te).to(ex.dtype) + (left == te).to(ex.dtype)
         + (right == te).to(ex.dtype)) * not_full              # merges on landing
    top_eq = ((top == te) & full).to(ex.dtype)                 # full column, merges on top
    rel_top = torch.where(h > 0, (top - te).clamp(-REL, REL) / REL, torch.zeros_like(top))
    star = t_star.unsqueeze(1).expand(B, COLS)
    star_top = torch.where(h > 0, top / L, torch.zeros_like(top)) * star
    nonstar = 1.0 - star
    return torch.stack([k / 3.0 * nonstar, top_eq * nonstar, rel_top * nonstar,
                        star_top], -1)                         # (B,5,4)


class StarDropExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, arch="cnn", channels=64, out_dim=512):
        self.arch = arch
        super().__init__(observation_space, features_dim=out_dim)
        in_ch = L + 1 + (2 * REL + 1) + 2                      # 16 abs, empty, 17 rel, eq_cur, eq_nxt
        col_dim = COLS * (2 + 4 + 4)                           # height, full, 4 cur, 4 nxt
        tile_dim = 2 * (L + 1)
        if arch == "cnn":
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, channels, 3, padding=1), nn.ReLU(),
                nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
                nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
            )
            board_dim = channels * ROWS * COLS
        else:
            self.conv = None
            board_dim = in_ch * ROWS * COLS
        self.head = nn.Sequential(nn.Linear(board_dim + col_dim + tile_dim, out_dim), nn.ReLU())

    def forward(self, obs):
        B = obs.shape[0]
        board, ex, cur_e, cur_s, nxt_e, nxt_s = decode(obs)
        filled = (ex > 0).to(obs.dtype)
        empty = 1.0 - filled
        # relative-to-current one-hot (zero for empty cells and when cur is a star)
        diff = (ex - cur_e.view(B, 1, 1)).clamp(-REL, REL).long() + REL
        rel = torch.nn.functional.one_hot(diff, 2 * REL + 1).to(obs.dtype)
        rel = rel * (filled * (1.0 - cur_s).view(B, 1, 1)).unsqueeze(-1)
        eq_cur = ((ex == cur_e.view(B, 1, 1)) & (ex > 0)).to(obs.dtype)
        eq_nxt = ((ex == nxt_e.view(B, 1, 1)) & (ex > 0)).to(obs.dtype)
        planes = torch.cat([board, empty.unsqueeze(-1), rel,
                            eq_cur.unsqueeze(-1), eq_nxt.unsqueeze(-1)], -1)   # (B,7,5,C)
        if self.conv is not None:
            x = self.conv(planes.permute(0, 3, 1, 2)).flatten(1)
        else:
            x = planes.flatten(1)
        h = filled.sum(1)                                       # (B,5)
        colf = torch.cat([
            (h / ROWS).unsqueeze(-1), (h >= ROWS).to(obs.dtype).unsqueeze(-1),
            column_features(ex, cur_e, cur_s), column_features(ex, nxt_e, nxt_s),
        ], -1).flatten(1)
        tiles = obs[:, BOARD:]
        return self.head(torch.cat([x, colf, tiles], 1))
