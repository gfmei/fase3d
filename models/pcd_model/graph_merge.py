"""Superpoint graph token merging.

The superpoints of a scene become T tokens in four steps:
  1. superpoint graph: multi-curve window voting over the (voxelized) points, k most-voted neighbours per superpoint;
  2. seeds: T farthest-point-sampled anchors, each mapped to the superpoint it falls in; duplicated or invalid seeds
     are replaced by uncovered superpoints taken evenly along the Hilbert curve;
  3. pooling: each token is the graph-weighted mean of its seed superpoint and the seed's 1-hop neighbours;
  4. serialization: tokens are ordered by the Hilbert position of their seed superpoint.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from libs.fps_triton import masked_fps_fused
from libs.lib_utils import batched_index_points
from serialization.lib_curve import build_multi_curve_index


def build_superpoint_graph(
        xyz: torch.Tensor,  # [B,N,3] point coords
        sp_labels: torch.Tensor,  # [B,N] point -> SP id in [0..S-1], or -1
        sp_centers: torch.Tensor,  # [B,S,3] SP centers
        sp_center_ids: torch.Tensor,  # [B,S] valid SP mask is >=0
        graph_feat: torch.Tensor,  # [B,S,D] graph feature for similarity
        k: int = 16,
        window: int = 32,
        point_stride: int = 1,
        index=None,
        curves=("hilbert", "thilbert", "zorder", "tzorder"),
        vote_power: float = 1.0,
        eps: float = 1e-6,
):
    """
    Superpoint graph by multi-curve window voting.  The points are serialized along several space-filling curves;
    every ``point_stride``-th position votes for the superpoint pairs found within +-``window`` positions of it.
    Each superpoint keeps its ``k`` most-voted neighbours (ties: closer centre first), with edge weight
        weight = cosine(graph_feat similarity) * normalized vote count
    Returns:
        nbr_idx:    [B,S,k] neighbor SP ids (-1 for padding)
        nbr_weight: [B,S,k] edge weights in [0,1]
        valid_sp:   [B,S]   bool
    """
    device = xyz.device
    dtype = sp_centers.dtype
    B, S, _ = sp_centers.shape

    assert k > 0 and window > 0 and point_stride >= 1

    valid_sp = (sp_center_ids >= 0)
    valid_pt = (sp_labels >= 0)

    if S == 0 or (not bool(valid_sp.any())) or (not bool(valid_pt.any())):
        nbr_idx = torch.full((B, S, k), -1, device=device, dtype=torch.long)
        nbr_weight = torch.zeros((B, S, k), device=device, dtype=dtype)
        return nbr_idx, nbr_weight, valid_sp

    if index is None:
        index = build_multi_curve_index(xyz, mask=valid_pt, curves=curves)

    curve2orig_all = torch.stack(index["pos2orig_list"], dim=0)  # [C,B,N] curve position -> point index
    C = curve2orig_all.shape[0]
    N = xyz.shape[1]

    pos_samp = torch.arange(0, N, point_stride, device=device)
    offsets = torch.arange(-window, window + 1, device=device)
    Ns, No = pos_samp.numel(), offsets.numel()

    curve_flat = curve2orig_all.reshape(C * B, N)
    labels_flat = sp_labels.unsqueeze(0).expand(C, -1, -1).reshape(C * B, N)
    vpt_flat = valid_pt.unsqueeze(0).expand(C, -1, -1).reshape(C * B, N)
    vsp_flat = valid_sp.unsqueeze(0).expand(C, -1, -1).reshape(C * B, S)

    pos_src = pos_samp.unsqueeze(0).expand(C * B, Ns)
    pos_nbr = (pos_samp.unsqueeze(-1) + offsets).clamp(0, N - 1)
    pos_nbr = pos_nbr.unsqueeze(0).expand(C * B, -1, -1)

    src_pt_idx = curve_flat.gather(1, pos_src)
    nbr_pt_idx = curve_flat.unsqueeze(1).expand(-1, Ns, -1).gather(2, pos_nbr)
    # masked curve slots hold -1 (points excluded from the curve index, e.g. void superpoint) -> safe index + invalid
    src_in = (src_pt_idx >= 0).unsqueeze(-1)
    nbr_in = nbr_pt_idx >= 0
    src_pt_idx = src_pt_idx.clamp_min(0)
    nbr_pt_idx = nbr_pt_idx.clamp_min(0)

    src_sp = labels_flat.gather(1, src_pt_idx)
    nbr_sp = labels_flat.unsqueeze(1).expand(-1, Ns, -1).gather(2, nbr_pt_idx)

    v_src_pt = vpt_flat.gather(1, src_pt_idx).unsqueeze(-1)
    v_nbr_pt = vpt_flat.unsqueeze(1).expand(-1, Ns, -1).gather(2, nbr_pt_idx)

    src_sp_safe = src_sp.clamp_min(0)
    nbr_sp_safe = nbr_sp.clamp_min(0)
    zero_bool = torch.zeros(1, device=device, dtype=torch.bool)

    v_src_sp = torch.where(
        src_sp >= 0,
        vsp_flat.gather(1, src_sp_safe),
        zero_bool,
    ).unsqueeze(-1)

    v_nbr_sp = torch.where(
        nbr_sp >= 0,
        vsp_flat.unsqueeze(1).expand(-1, Ns, -1).gather(2, nbr_sp_safe),
        zero_bool,
    )

    valid_pair = (v_src_pt & v_nbr_pt & v_src_sp & v_nbr_sp & src_in & nbr_in
                  & (src_sp.unsqueeze(-1) != nbr_sp))

    if not bool(valid_pair.any()):
        nbr_idx = torch.full((B, S, k), -1, device=device, dtype=torch.long)
        nbr_weight = torch.zeros((B, S, k), device=device, dtype=dtype)
        return nbr_idx, nbr_weight, valid_sp

    batch_per_cb = torch.arange(B, device=device).repeat(C)
    b_rep = batch_per_cb.view(C * B, 1, 1).expand(-1, Ns, No)

    vote_b = b_rep[valid_pair]
    vote_s = src_sp.unsqueeze(-1).expand_as(nbr_sp)[valid_pair]
    vote_t = nbr_sp[valid_pair]

    # symmetrize
    vote_b0, vote_s0, vote_t0 = vote_b, vote_s, vote_t
    vote_b = torch.cat([vote_b0, vote_b0], dim=0)
    vote_s = torch.cat([vote_s0, vote_t0], dim=0)
    vote_t = torch.cat([vote_t0, vote_s0], dim=0)

    keep = (vote_s >= 0) & (vote_s < S) & (vote_t >= 0) & (vote_t < S) & (vote_s != vote_t)
    vote_b = vote_b[keep]
    vote_s = vote_s[keep]
    vote_t = vote_t[keep]

    if vote_b.numel() == 0:
        nbr_idx = torch.full((B, S, k), -1, device=device, dtype=torch.long)
        nbr_weight = torch.zeros((B, S, k), device=device, dtype=dtype)
        return nbr_idx, nbr_weight, valid_sp

    vals = torch.ones_like(vote_b, dtype=torch.float32)
    coo = torch.sparse_coo_tensor(
        torch.stack([vote_b, vote_s, vote_t], dim=0),
        vals,
        size=(B, S, S),
        device=device,
    ).coalesce()

    b_idx, s_idx, t_idx = coo.indices()
    votes = coo.values()

    d2 = ((sp_centers[b_idx, s_idx] - sp_centers[b_idx, t_idx]) ** 2).sum(-1)
    group = b_idx * S + s_idx
    ord1 = torch.argsort(d2, stable=True)
    ord2 = torch.argsort(-votes[ord1], stable=True)
    order = torch.argsort(group[ord1][ord2], stable=True)
    perm = ord1[ord2][order]

    b_sorted = b_idx[perm]
    s_sorted = s_idx[perm]
    t_sorted = t_idx[perm]
    votes_sorted = votes[perm]
    group_sorted = group[perm]

    eg = group_sorted.numel()
    new_grp = torch.ones(eg, dtype=torch.bool, device=device)
    new_grp[1:] = (group_sorted[1:] != group_sorted[:-1])

    indices = torch.arange(1, eg + 1, device=device)
    group_starts = torch.cummax(indices * new_grp.int(), dim=0)[0]
    pos_in_group = indices - group_starts + 1
    take = pos_in_group <= k

    b_top = b_sorted[take]
    s_top = s_sorted[take]
    t_top = t_sorted[take]
    v_top = votes_sorted[take]

    gs = b_top * S + s_top
    new_grp2 = torch.ones_like(gs, dtype=torch.bool)
    new_grp2[1:] = (gs[1:] != gs[:-1])

    indices2 = torch.arange(1, gs.numel() + 1, device=device)
    group_starts2 = torch.cummax(indices2 * new_grp2.int(), dim=0)[0]
    pos = indices2 - group_starts2 + 1
    rank_k = (pos - 1).clamp(max=k - 1)

    nbr_idx = torch.full((B, S, k), -1, device=device, dtype=torch.long)
    nbr_votes = torch.zeros((B, S, k), device=device, dtype=torch.float32)
    nbr_idx[b_top, s_top, rank_k] = t_top
    nbr_votes[b_top, s_top, rank_k] = v_top

    nbr_weight = torch.zeros((B, S, k), device=device, dtype=dtype)
    keep_mask = nbr_idx >= 0

    if keep_mask.any():
        src_ids = torch.arange(S, device=device).view(1, S, 1).expand(B, S, k)[keep_mask]
        dst_ids = nbr_idx[keep_mask]
        bb_ids = torch.arange(B, device=device).view(B, 1, 1).expand(B, S, k)[keep_mask]

        f_s = graph_feat[bb_ids, src_ids]
        f_t = graph_feat[bb_ids, dst_ids]
        f_s = F.normalize(f_s, dim=-1)
        f_t = F.normalize(f_t, dim=-1)
        cos_sim = (f_s * f_t).sum(-1).clamp(-1.0, 1.0)
        w_feat = ((cos_sim + 1.0) * 0.5).clamp(0.0, 1.0)

        v_raw = nbr_votes[keep_mask]
        bs_lin = bb_ids * S + src_ids

        vote_max = torch.zeros(B * S, device=device, dtype=v_raw.dtype)
        vote_max.scatter_reduce_(0, bs_lin, v_raw, reduce="amax", include_self=False)

        vote_max = vote_max.clamp_min(eps)
        v_max = vote_max[bs_lin]
        v_norm = (v_raw / v_max).clamp(0.0, 1.0)

        w = w_feat.to(v_norm.dtype) * (v_norm ** vote_power)
        nbr_weight[keep_mask] = w.to(dtype).clamp(min=eps, max=1.0)

    nbr_idx[~valid_sp] = -1
    nbr_weight[~valid_sp] = 0.0
    return nbr_idx, nbr_weight, valid_sp


def dedup_local_idx_and_weight(local_idx, local_w, local_mask):
    """Drop repeated superpoint ids inside each token's local support (keep the first occurrence)."""
    B, M, K = local_idx.shape
    device = local_idx.device
    safe_idx = torch.where(local_mask, local_idx, torch.full_like(local_idx, -1))
    eq = (safe_idx.unsqueeze(-1) == safe_idx.unsqueeze(-2))  # [B,M,K,K]
    earlier = torch.tril(torch.ones((K, K), device=device, dtype=torch.bool), diagonal=-1)
    repeated = (eq & earlier.view(1, 1, K, K)).any(dim=-1)
    keep = local_mask & (~repeated)
    local_w = torch.where(keep, local_w, torch.zeros_like(local_w))
    local_idx = torch.where(keep, local_idx, torch.full_like(local_idx, -1))
    return local_idx, local_w, keep


def duplicate_seed_mask(seed_sp, seed_valid):
    """True for a valid seed whose superpoint was already taken by an earlier valid seed."""
    M = seed_sp.size(1)
    safe = seed_sp.clamp_min(0)
    same = safe[:, :, None] == safe[:, None, :]                                     # [B,M,M]
    earlier = torch.tril(torch.ones((M, M), device=seed_sp.device, dtype=torch.bool), diagonal=-1)
    both = seed_valid[:, :, None] & seed_valid[:, None, :]
    return (same & earlier.unsqueeze(0) & both).any(dim=-1)


def refill_seeds(seed_sp, anchor_xyz, seed_keep, sp_xyz, sp_mask, sp_rank):
    """Replace the dropped seeds (invalid or duplicated) by uncovered valid superpoints, taken evenly spaced along
    the curve order ``sp_rank`` [B,S]; a replaced token is placed at its superpoint centre.
    Returns final seed ids [B,M], their validity [B,M], token positions [B,M,3] and the replaced mask [B,M]."""
    S = sp_xyz.size(1)
    device = seed_sp.device
    final_seed_sp = seed_sp.clone()
    final_seed_valid = seed_keep.clone()
    final_anchor_xyz = anchor_xyz.clone()
    bad_mask = ~seed_keep                                                            # [B,M]
    if not bool(bad_mask.any()):
        return final_seed_sp, final_seed_valid, final_anchor_xyz, torch.zeros_like(bad_mask)
    kept = torch.where(seed_keep, seed_sp.clamp_min(0), torch.full_like(seed_sp, -1))
    sp_ids = torch.arange(S, device=device).view(1, 1, S)
    covered = (kept.unsqueeze(-1) == sp_ids).any(dim=1)                              # [B,S]
    uncovered = sp_mask & (~covered)
    n_uncovered = uncovered.sum(dim=1)                                               # [B]
    bad_rank = bad_mask.cumsum(dim=1) - 1                                            # [B,M]
    can_fill = bad_mask & (bad_rank < n_uncovered.unsqueeze(1))
    big = torch.iinfo(torch.long).max
    key = torch.where(uncovered, sp_rank.long(), torch.full_like(sp_rank.long(), big))
    unc_sorted = torch.argsort(key, dim=1, stable=True)                              # uncovered first, curve order
    n_bad = bad_mask.sum(dim=1, keepdim=True)
    nu = n_uncovered.view(-1, 1)
    q = torch.where(nu >= n_bad, ((bad_rank.float() + 0.5) * nu.float() / n_bad.clamp_min(1).float()).long(), bad_rank)
    repl_seed = unc_sorted.gather(1, q.clamp(0, max(S - 1, 0)))
    final_seed_sp = torch.where(can_fill, repl_seed, final_seed_sp)
    final_seed_valid = seed_keep | can_fill
    repl_xyz = batched_index_points(sp_xyz, final_seed_sp.clamp_min(0))
    final_anchor_xyz = torch.where(can_fill.unsqueeze(-1), repl_xyz, final_anchor_xyz)
    return final_seed_sp, final_seed_valid, final_anchor_xyz, can_fill


class GraphTokenMerge(nn.Module):
    """Merge M superpoint features into T tokens over the superpoint graph (see the module docstring).
    The only learned part is ``graph_norm`` (edge-similarity features); token features are pooled superpoint features."""

    def __init__(self, d_model: int, n_tokens: int = 256, graph_k: int = 4, graph_window: int = 16,
                 graph_point_stride: int = 8, curves=("hilbert", "thilbert", "zorder", "tzorder"),
                 vote_power: float = 1.0, eps: float = 1e-6):
        super().__init__()
        self.d_model = int(d_model)
        self.n_tokens = int(n_tokens)
        self.graph_k = int(graph_k)
        self.graph_window = int(graph_window)
        self.graph_point_stride = int(graph_point_stride)
        self.curves = tuple(curves)
        self.vote_power = float(vote_power)
        self.eps = float(eps)
        self.graph_norm = nn.RMSNorm(d_model)

    def _build_graph_feat(self, sp_feats, sp_mask):
        x = self.graph_norm(F.normalize(sp_feats, dim=-1))
        return x * sp_mask.unsqueeze(-1).to(x.dtype)

    def _pool(self, sp_feats, local_idx, local_w, local_mask):
        dtype = sp_feats.dtype
        local_feats = batched_index_points(sp_feats, local_idx.clamp(0, max(sp_feats.size(1) - 1, 0)))  # [B,T,L,D]
        local_feats = local_feats * local_mask.unsqueeze(-1).to(dtype)
        pool_w = torch.where(local_mask, local_w, torch.zeros_like(local_w))
        pool_w = pool_w / pool_w.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        return torch.sum(pool_w.unsqueeze(-1) * local_feats, dim=2)                 # [B,T,D]

    def forward(self, sp_feats, sp_xyz, sp_mask, point_xyz, point_sp_labels, sp_center_ids, point_mask,
                curve_index, point_rank):
        """sp_feats [B,S,D], sp_xyz [B,S,3], sp_mask [B,S]: superpoint features / centres / presence;
        point_xyz [B,N,3], point_sp_labels [B,N] (-1 void), point_mask [B,N]: the points (here: voxels) the graph and
        the anchors are computed on; curve_index: their multi-curve serialization (``pos2orig_list`` per curve);
        point_rank [B,N]: their Hilbert position (-1 invalid)."""
        B, S, D = sp_feats.shape
        dev, dtype = sp_feats.device, sp_feats.dtype
        sp_mask = sp_mask.bool()
        T = min(self.n_tokens, point_xyz.size(1))

        # 1. superpoint graph
        nbr_idx, nbr_w, valid_sp = build_superpoint_graph(
            xyz=point_xyz, sp_labels=point_sp_labels, sp_centers=sp_xyz, sp_center_ids=sp_center_ids,
            graph_feat=self._build_graph_feat(sp_feats, sp_mask), k=self.graph_k, window=self.graph_window,
            point_stride=self.graph_point_stride, index=curve_index, curves=self.curves,
            vote_power=self.vote_power, eps=self.eps)
        valid_sp = valid_sp & sp_mask

        # Hilbert position of each superpoint = min over its points
        big = torch.iinfo(torch.long).max // 4
        lab = point_sp_labels.long()
        okp = (lab >= 0) & (lab < S) & (point_rank >= 0)
        flat = torch.where(okp, torch.arange(B, device=dev).view(B, 1) * S + lab.clamp(0, max(S - 1, 0)),
                           torch.full_like(lab, B * S))
        rk = torch.where(okp, point_rank.long(), torch.full_like(lab, big))
        sp_rank = torch.full((B * S + 1,), big, device=dev, dtype=torch.long).scatter_reduce_(
            0, flat.reshape(-1), rk.reshape(-1), reduce="amin", include_self=True)[:B * S].view(B, S)

        # 2. seeds: FPS anchors -> superpoints, duplicates / invalid ones refilled
        anchor_idx, _ = masked_fps_fused(point_xyz, point_mask.bool(), T)
        anchor_xyz = batched_index_points(point_xyz, anchor_idx)                        # [B,T,3]
        seed_sp = batched_index_points(point_sp_labels.unsqueeze(-1).float(), anchor_idx).squeeze(-1).long()
        seed_valid = (seed_sp >= 0) & (seed_sp < S)
        seed_keep = seed_valid & ~duplicate_seed_mask(seed_sp, seed_valid)
        seed_sp, seed_valid, anchor_xyz, replaced = refill_seeds(seed_sp, anchor_xyz, seed_keep, sp_xyz, valid_sp,
                                                                 sp_rank)
        safe_seed = seed_sp.clamp(0, max(S - 1, 0))

        # 3. 1-hop graph-weighted pooling
        seed_nbr = batched_index_points(nbr_idx, safe_seed)                             # [B,T,K]
        seed_nbr_w = batched_index_points(nbr_w, safe_seed)
        local_idx = torch.cat([safe_seed.unsqueeze(-1), seed_nbr], dim=-1)              # [B,T,1+K]
        local_w = torch.cat([torch.ones((B, T, 1), device=dev, dtype=dtype), seed_nbr_w.to(dtype)], dim=-1)
        local_mask = torch.cat([seed_valid.unsqueeze(-1), seed_nbr >= 0], dim=-1)
        local_idx, local_w, local_mask = dedup_local_idx_and_weight(local_idx, local_w, local_mask)
        tokens = self._pool(sp_feats, local_idx, local_w, local_mask) * seed_valid.unsqueeze(-1).to(dtype)
        coords = anchor_xyz * seed_valid.unsqueeze(-1).to(dtype)
        pool_w = torch.where(local_mask, local_w, torch.zeros_like(local_w)).float()
        pool_w = pool_w / pool_w.sum(dim=-1, keepdim=True).clamp_min(self.eps)        # normalized pooling weights
        local_idx = torch.where(local_mask, local_idx.clamp(0, max(S - 1, 0)), torch.full_like(local_idx, -1))

        # 4. order the tokens by the Hilbert position of their seed superpoint (valid first)
        key = torch.where(seed_valid, sp_rank.gather(1, safe_seed), torch.full_like(seed_sp, big))
        order = torch.argsort(key, dim=1, stable=True)
        take = lambda x: batched_index_points(x, order)
        return {
            "sel_tokens": take(tokens),
            "sel_coords": take(coords),
            "sel_masks": seed_valid.gather(1, order).long(),
            "local_idx": take(local_idx.float()).long(),
            "local_mask": take(local_mask.float()).bool(),
            "local_w": take(pool_w),
            "seed_sp": take(seed_sp.unsqueeze(-1).float()).squeeze(-1).long(),
            "anchor_xyz": take(anchor_xyz),
            "replaced_mask": take(replaced.unsqueeze(-1).float()).squeeze(-1).bool(),
        }
