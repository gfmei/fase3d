import numpy as np
import torch


def num_to_natural_numpy(group_ids, void_number=-1):
    """
    Convert group IDs to contiguous natural numbers, preserving the void label.
    
    Args:
        group_ids (array-like): Input group labels, e.g., [-1, 0, 3, 4, 0, 6].
        void_number (int): The label for 'void' class (only supports -1 or 0).
        
    Returns:
        array_ids (np.ndarray): Mapped IDs with contiguous natural numbers and voids untouched.
    """
    group_ids = np.asarray(group_ids, dtype=int)

    if void_number not in (-1, 0):
        raise ValueError("void_number must be either -1 or 0.")

    void_mask = group_ids == void_number
    valid_ids = group_ids[~void_mask]

    if valid_ids.size == 0:
        return group_ids.copy()  # all voids

    unique_ids = np.unique(valid_ids)
    remap = np.zeros(unique_ids.max() + 1, dtype=int)

    if void_number == -1:
        remap = np.full(unique_ids.max() + 1, -1, dtype=int)
        remap[unique_ids] = np.arange(len(unique_ids))
        result = remap[group_ids.clip(min=0)]
        result[void_mask] = -1
    else:
        remap[unique_ids] = np.arange(1, len(unique_ids) + 1)
        result = remap[group_ids]

    return result


def superpoint_pool_broadcast_voxels(
    voxel_features: torch.Tensor,   # [U, C] sparse voxel features after the stem
    point_to_voxel: torch.Tensor,   # [B*N] inverse voxelization (point -> voxel idx in [0,U-1])
    point_superpoints: torch.Tensor,  # [B*N] point-level superpoint IDs (<0 invalid)
    point_batch_ids: torch.Tensor,  # [B*N] scene index per point
    batch_size: int,
) -> torch.Tensor:
    """Point-weighted superpoint pooling + broadcast for voxel features: voxel features -> point-weighted superpoint
    means -> back to the voxels (a voxel holding points of several superpoints gets the point-count-weighted mix of
    their means).  Accumulation in fp32; the pooling structure depends only on the integer labels."""
    if voxel_features.ndim != 2:
        raise ValueError(f"voxel_features must be [U, C], got {tuple(voxel_features.shape)}.")
    U, C = voxel_features.shape
    device, out_dtype = voxel_features.device, voxel_features.dtype
    point_to_voxel = point_to_voxel.reshape(-1).long()
    point_superpoints = point_superpoints.reshape(-1).long()
    point_batch_ids = point_batch_ids.reshape(-1).long()
    valid = ((point_superpoints >= 0) & (point_to_voxel >= 0) & (point_to_voxel < U)
             & (point_batch_ids >= 0) & (point_batch_ids < batch_size))
    if not torch.any(valid):
        return voxel_features
    point_sp = point_superpoints[valid]
    point_batch = point_batch_ids[valid]
    point_voxel = point_to_voxel[valid]
    # compact global SP ids via per-scene offsets (missing ids just make empty rows)
    sp_counts = torch.zeros(batch_size, device=device, dtype=torch.long)
    sp_counts.scatter_reduce_(0, point_batch, point_sp + 1, reduce="amax", include_self=True)
    offsets = torch.cat([torch.zeros(1, device=device, dtype=torch.long), sp_counts.cumsum(0)[:-1]], 0)
    global_sp = point_sp + offsets[point_batch]
    total_superpoints = int(sp_counts.sum().item())
    if total_superpoints <= 0:
        return voxel_features
    # count each (voxel, global-superpoint) pair
    pairs = torch.stack([point_voxel, global_sp], dim=1)
    unique_pairs, pair_inverse = torch.unique(pairs, dim=0, return_inverse=True, sorted=True)
    pair_counts = torch.bincount(pair_inverse, minlength=unique_pairs.size(0)).float()
    pair_voxel = unique_pairs[:, 0].long()
    pair_sp = unique_pairs[:, 1].long()
    pair_weight = pair_counts.unsqueeze(-1)
    vff = voxel_features.float()
    # voxel -> superpoint: point-weighted mean
    sp_sums = torch.zeros(total_superpoints, C, device=device).index_add_(0, pair_sp, vff[pair_voxel] * pair_weight)
    sp_weights = torch.zeros(total_superpoints, 1, device=device).index_add_(0, pair_sp, pair_weight)
    sp_means = sp_sums / sp_weights.clamp_min(1.0)
    # superpoint -> voxel: weighted broadcast (mixed voxel = point-count-weighted mix of SP means)
    voxel_sums = torch.zeros(U, C, device=device).index_add_(0, pair_voxel, sp_means[pair_sp] * pair_weight)
    voxel_weights = torch.zeros(U, 1, device=device).index_add_(0, pair_voxel, pair_weight)
    broadcast = voxel_sums / voxel_weights.clamp_min(1.0)
    has_sp = voxel_weights.squeeze(-1) > 0
    broadcast = torch.where(has_sp.unsqueeze(-1), broadcast, vff)   # keep feats for label-less voxels
    return broadcast.to(out_dtype)


def dominant_label_per_group(group: torch.Tensor, label: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Most-frequent (mode) integer label per group.
    ``group`` [P] group ids in [0,num_groups), ``label`` [P] integer labels.  Returns [num_groups]
    dominant label per group (-1 for empty groups).  All ops on integers -> DDP-safe."""
    # invalid (group, label) pairs go to a dump group; ties are broken arbitrarily
    dom = torch.full((num_groups + 1,), -1, device=group.device, dtype=torch.long)
    g0, l0 = group.long(), label.long()
    if g0.numel() == 0:
        return dom[:num_groups].to(label.dtype)
    valid = (g0 >= 0) & (l0 >= 0) & (g0 < num_groups)                 # drop invalid group/label
    g0 = torch.where(valid, g0, torch.full_like(g0, num_groups))      # -> dump group
    l0 = torch.where(valid, l0, torch.zeros_like(l0))
    # count the (group, label) pairs through one integer key: key = group * L + label, injective for label in [0, L)
    L = int(l0.max().item()) + 1
    uk, cnt = torch.unique(g0 * L + l0, return_counts=True)           # [K] unique (group,label) + counts
    g, l = uk // L, uk % L
    maxc = torch.zeros(num_groups + 1, device=group.device, dtype=cnt.dtype)
    maxc.scatter_reduce_(0, g, cnt, reduce="amax", include_self=True) # per-group max count
    is_max = cnt >= maxc[g]                                           # pairs achieving the group max
    dom.scatter_(0, torch.where(is_max, g, torch.full_like(g, num_groups)), torch.where(is_max, l, torch.full_like(l, -1)))
    dom[num_groups] = -1
    return dom[:num_groups].to(label.dtype)
