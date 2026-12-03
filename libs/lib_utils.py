import numpy as np
import torch


def scale_points(pred_xyz, mult_factor):
    if pred_xyz.ndim == 4:
        mult_factor = mult_factor[:, None]
    scaled_xyz = pred_xyz * mult_factor[:, None, :]
    return scaled_xyz


def rotz(t):
    """Rotation about the z-axis."""
    c = np.cos(t)
    s = np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# ----------------------------------------
# Simple Point manipulations
# ----------------------------------------
def shift_scale_points(pred_xyz, src_range, dst_range=None):
    """
    pred_xyz: B x N x 3
    src_range: [[B x 3], [B x 3]] - min and max XYZ coords
    dst_range: [[B x 3], [B x 3]] - min and max XYZ coords
    """
    if dst_range is None:
        dst_range = [
            torch.zeros((src_range[0].shape[0], 3), device=src_range[0].device),
            torch.ones((src_range[0].shape[0], 3), device=src_range[0].device),
        ]

    if pred_xyz.ndim == 4:
        src_range = [x[:, None] for x in src_range]
        dst_range = [x[:, None] for x in dst_range]

    assert src_range[0].shape[0] == pred_xyz.shape[0]
    assert dst_range[0].shape[0] == pred_xyz.shape[0]
    assert src_range[0].shape[-1] == pred_xyz.shape[-1]
    assert src_range[0].shape == src_range[1].shape
    assert dst_range[0].shape == dst_range[1].shape
    assert src_range[0].shape == dst_range[1].shape

    src_diff = src_range[1][:, None, :] - src_range[0][:, None, :]
    dst_diff = dst_range[1][:, None, :] - dst_range[0][:, None, :]
    prop_xyz = (((pred_xyz - src_range[0][:, None, :]) * dst_diff) / src_diff
                ) + dst_range[0][:, None, :]
    return prop_xyz


# ----------------------------------------------------------------------
# helper: gather xyz or any (B,N,*) tensor by (B,L) indices
def batched_index_points(tensor, idx):
    """
    tensor : (B, N, C)
    idx    : (B, L)      or (B, G, M)
    return : (B, L, C)   or (B, G, M, C)
    """
    B = tensor.size(0)
    view_shape = list(idx.shape) + [-1]
    idx_exp = idx.reshape(B, -1)
    gathered = tensor[torch.arange(B)[:, None], idx_exp]  # (B, L', C)
    return gathered.view(*view_shape)


# ----------------------------------------------------------------------------
# Utility: batched farthest point sampling (naive O(S^2))
# ----------------------------------------------------------------------------
def masked_fps(xyz: torch.Tensor, mask: torch.Tensor, m: int):
    """
    xyz:  [B,N,3]
    mask: [B,N] bool
    """
    B, N, _ = xyz.shape
    device = xyz.device
    m = int(max(1, min(m, N)))
    valid_counts = mask.sum(dim=1)
    m_eff = min(m, int(valid_counts.max().item()))
    m_eff = max(m_eff, 1)
    big_neg = torch.finfo(xyz.dtype).min
    xyz_masked = xyz * mask.unsqueeze(-1).to(xyz.dtype)
    mean_xyz = xyz_masked.sum(dim=1, keepdim=True) / valid_counts.clamp_min(1).view(B, 1, 1).to(xyz.dtype)

    d2_mean = ((xyz - mean_xyz) ** 2).sum(dim=-1)
    d2_mean = torch.where(mask, d2_mean, torch.full_like(d2_mean, big_neg))
    first_idx = d2_mean.argmax(dim=1)

    fps_idx = torch.zeros(B, m_eff, dtype=torch.long, device=device)
    fps_idx[:, 0] = first_idx

    chosen = torch.zeros(B, N, dtype=torch.bool, device=device)
    chosen.scatter_(1, first_idx.unsqueeze(1), True)

    first_xyz = xyz[torch.arange(B, device=device), first_idx].unsqueeze(1)
    min_d2 = torch.cdist(xyz, first_xyz, p=2).pow(2).squeeze(-1)
    min_d2 = torch.where(mask, min_d2, torch.full_like(min_d2, big_neg))

    for t in range(1, m_eff):
        cand = torch.where(chosen, torch.full_like(min_d2, big_neg), min_d2)
        next_idx = cand.argmax(dim=1)
        fps_idx[:, t] = next_idx
        chosen.scatter_(1, next_idx.unsqueeze(1), True)

        next_xyz = xyz[torch.arange(B, device=device), next_idx].unsqueeze(1)
        d2_new = torch.cdist(xyz, next_xyz, p=2).pow(2).squeeze(-1)
        d2_new = torch.where(mask, d2_new, torch.full_like(d2_new, big_neg))

        prev_valid = (min_d2 >= 0)
        min_d2 = torch.where(prev_valid, torch.minimum(min_d2, d2_new), d2_new)
        min_d2 = torch.where(mask, min_d2, torch.full_like(min_d2, big_neg))

    fps_mask = torch.arange(m_eff, device=device).view(1, m_eff) < valid_counts.view(B, 1)
    return fps_idx, fps_mask
