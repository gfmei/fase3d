from typing import Dict, Iterable, List, Literal, Optional

import torch

from serialization import encode as curve_encode  # Point Transformer V3 curve encoders


# ------------------------------------------
# Core: Multi-curve encoding (supports both bits and grid modes)
# ------------------------------------------
def build_multi_curve_index(
        xyz: torch.Tensor,  # [B,N,3] float coordinates
        mask: Optional[torch.Tensor] = None,  # [B,N] bool/{0,1} validity mask
        curves: Iterable[str] = ("hilbert", "thilbert", "zorder", "tzorder"),
        *,
        bits: Optional[int] = 12,  # Used when grid_size=None; can be None for adaptive mode
        grid_size: Optional[float] = None,  # Grid mode (recommended when physical size matters)
        per_batch_bbox: bool = True,  # Only used in bits mode
        pack_batch_into_code: bool = False,  # Usually False
        cubeize: bool = True,  # Bits mode: cubify bbox for better stability
        quantize_mode: Literal["round", "floor"] = "round",  # Bits mode quantization scheme
        big_depth=16
) -> Dict[str, List[torch.Tensor]]:
    """
    - Grid mode: Aligns each batch to xmin, divides by grid_size to get integer grid, depth auto-computed (or limited by bits).
    - Bits mode: Normalizes bbox to [0, 2^bits-1], default cubeize + round.
    Returns per-curve codes and (pos->orig / orig->pos) sorting indices.
    """
    assert xyz.ndim == 3 and xyz.shape[-1] == 3, "xyz must be [B,N,3]"
    B, N, _ = xyz.shape
    device, dtype = xyz.device, xyz.dtype
    mask = torch.ones((B, N), dtype=torch.bool, device=device) if mask is None else mask.bool()
    if not torch.isfinite(xyz).all():
        raise ValueError("xyz contains NaN/Inf values")

    # ----- Integer grid + depth computation -----
    if grid_size is not None:
        # Grid mode (PTv3 style)
        xmin = torch.where(mask.unsqueeze(-1), xyz,
                           torch.full_like(xyz, torch.finfo(dtype).max)).amin(1, keepdim=True)  # [B,1,3]
        grid_f = torch.div(xyz - xmin, grid_size, rounding_mode="trunc").clamp_min(0)  # Float integer values
        grid_coord = grid_f.to(torch.int64)  # [B,N,3]
        depth_auto = int(grid_coord.max().item()).bit_length()  # Auto depth
        depth = depth_auto if bits is None else int(bits)
        depth = min(depth, big_depth)  # 48-bit budget
        scene_min, scene_scale = xmin, None
    else:
        # Bits mode
        assert bits is not None, "Must provide bits when grid_size is None."
        depth = int(min(bits, big_depth))
        big, small = torch.finfo(dtype).max, torch.finfo(dtype).min
        m3 = mask.unsqueeze(-1)
        if per_batch_bbox:
            pmin = torch.where(m3, xyz, torch.full_like(xyz, big)).amin(1, keepdim=True)  # [B,1,3]
            pmax = torch.where(m3, xyz, torch.full_like(xyz, small)).amax(1, keepdim=True)  # [B,1,3]
        else:
            v = xyz[mask]
            if v.numel() == 0:  # no valid point
                pmin = torch.zeros((1, 1, 3), device=device, dtype=dtype)
                pmax = torch.ones((1, 1, 3), device=device, dtype=dtype)
            else:
                pmin = v.amin(0, keepdim=True).view(1, 1, 3)
                pmax = v.amax(0, keepdim=True).view(1, 1, 3)
        rng = (pmax - pmin).clamp_min(1e-6)  # [B,1,3]

        if cubeize:
            max_rng = rng.amax(dim=-1, keepdim=True)  # [B,1,1]
            scale = (2 ** depth - 1) / max_rng  # [B,1,1]
        else:
            scale = (2 ** depth - 1) / rng  # [B,1,3]

        qf = ((xyz - pmin) * scale).clamp(0, 2 ** depth - 1)
        q = torch.round(qf) if quantize_mode == "round" else torch.floor(qf + 1e-6)
        grid_coord = q.to(torch.int64)  # [B,N,3]
        scene_min, scene_scale = pmin, scale

    if pack_batch_into_code:
        assert depth * 3 + (B.bit_length()) <= 63, "Code overflows int64 when batch-packed."

    # ----- Encoding (using curve_encode directly) -----
    order_map = {"zorder": "z", "tzorder": "z-trans", "hilbert": "hilbert", "thilbert": "hilbert-trans"}
    orders = [order_map[c] for c in curves]

    grid_flat = grid_coord.reshape(-1, 3).contiguous()  # [BN,3]
    batch_vec = (torch.arange(B, device=device, dtype=torch.long).repeat_interleave(N)
                 if pack_batch_into_code else None)

    # Generate all curve codes
    codes_list: List[torch.Tensor] = [
        curve_encode(grid_flat, batch=batch_vec, depth=depth, order=o).view(B, N).to(torch.int64)
        for o in orders
    ]

    # ----- Stable sorting; push invalid entries to end -----
    invalid_big = torch.iinfo(torch.int64).max
    valid_counts = mask.sum(1)  # [B]
    range_n = torch.arange(N, device=device).unsqueeze(0)  # [1,N]
    keep_pos = range_n < valid_counts.unsqueeze(1)  # [B,N]

    # sort all curves at once (invalid entries last)
    C = len(codes_list)
    codes_stacked = torch.stack(codes_list, dim=0)  # [C,B,N]
    sort_keys = torch.where(mask.unsqueeze(0), codes_stacked,
                            torch.full_like(codes_stacked, invalid_big))  # [C,B,N]

    # Perform sorting for all curves at once
    pos2orig_stacked = torch.argsort(sort_keys, dim=2, stable=True)  # [C,B,N]

    # Compute inverse permutation for all curves
    orig2pos_stacked = torch.empty_like(pos2orig_stacked)
    orig2pos_stacked.scatter_(2, pos2orig_stacked,
                                range_n.unsqueeze(0).expand(C, B, -1))  # [C,B,N]

    # Gather sorted codes for all curves
    codes_sorted_stacked = torch.gather(codes_stacked, 2, pos2orig_stacked)  # [C,B,N]

    # Apply masking for all curves
    keep_pos_expanded = keep_pos.unsqueeze(0)  # [1,B,N]
    mask_expanded = mask.unsqueeze(0)  # [1,B,N]

    pos2orig_stacked = torch.where(keep_pos_expanded, pos2orig_stacked,
                                     torch.full_like(pos2orig_stacked, -1))
    orig2pos_stacked = torch.where(mask_expanded, orig2pos_stacked,
                                     torch.full_like(orig2pos_stacked, -1))
    codes_sorted_stacked = torch.where(keep_pos_expanded, codes_sorted_stacked,
                                       torch.full_like(codes_sorted_stacked, -1))

    # Convert back to lists
    pos2orig_list = [pos2orig_stacked[i] for i in range(C)]
    orig2pos_list = [orig2pos_stacked[i] for i in range(C)]
    keys_sorted_list = [codes_sorted_stacked[i] for i in range(C)]

    return {
        "curves": list(curves),
        "depth": depth,
        "grid_coord": grid_coord,  # [B,N,3] int
        "codes_list": codes_list,  # list of [B,N] int64
        "pos2orig_list": pos2orig_list,    # per curve [B,N]: curve position -> point index (-1 past the count)
        "orig2pos_list": orig2pos_list,    # per curve [B,N]: point index -> curve position (-1 for masked points)
        "keys_sorted_list": keys_sorted_list,  # list of [B,N]
        "valid_counts": valid_counts,  # [B]
        "scene_min": scene_min,  # [B,1,3]
        "scene_scale": scene_scale,  # [B,1,1] or [B,1,3] or None
    }
