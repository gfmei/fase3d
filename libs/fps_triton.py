"""Fused farthest point sampling (Triton): the whole T-step FPS of a scene runs inside one kernel program.

Same algorithm and outputs as libs.lib_utils.masked_fps: the first point is the valid point farthest from the valid
centroid, then T-1 times the valid, not-yet-chosen point with the largest squared distance to the chosen set is added
(ties -> lowest index).  One program per scene loops over T and scans the points in BLOCK chunks, keeping the running
min-distance in a scratch buffer; the chosen flag is written by the lane that owns the point (no cross-lane barrier).
Falls back to masked_fps on CPU or without Triton.
"""
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only / no triton
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _fps_kernel(xyz_ptr, valid_ptr, first_ptr, mind_ptr, out_ptr, N, T,
                    NEG: tl.constexpr, CHOSEN: tl.constexpr, BLOCK: tl.constexpr):
        b = tl.program_id(0)
        pbase = b.to(tl.int64) * N
        cur = tl.load(first_ptr + b)
        tl.store(out_ptr + b * T, cur)
        for t in range(1, T):
            cx = tl.load(xyz_ptr + (pbase + cur) * 3 + 0)
            cy = tl.load(xyz_ptr + (pbase + cur) * 3 + 1)
            cz = tl.load(xyz_ptr + (pbase + cur) * 3 + 2)
            best_val = -float("inf")
            best_idx = 0
            for start in range(0, N, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                inb = offs < N
                x = tl.load(xyz_ptr + (pbase + offs) * 3 + 0, mask=inb, other=0.0)
                y = tl.load(xyz_ptr + (pbase + offs) * 3 + 1, mask=inb, other=0.0)
                z = tl.load(xyz_ptr + (pbase + offs) * 3 + 2, mask=inb, other=0.0)
                v = tl.load(valid_ptr + pbase + offs, mask=inb, other=0)
                dx = x - cx
                dy = y - cy
                dz = z - cz
                d = dx * dx + dy * dy + dz * dz
                old = tl.load(mind_ptr + pbase + offs, mask=inb, other=NEG)
                chosen = (old == CHOSEN) | (offs == cur)
                new = tl.where(old >= 0.0, tl.minimum(old, d), d)
                new = tl.where(v != 0, new, NEG)
                new = tl.where(chosen, CHOSEN, new)
                tl.store(mind_ptr + pbase + offs, new, mask=inb)
                cand = tl.where(chosen, NEG, new)
                cand = tl.where(inb, cand, -float("inf"))
                bm = tl.max(cand, axis=0)
                bi = tl.argmax(cand, axis=0)
                take = bm > best_val                      # strict: an earlier block wins ties (lowest index)
                best_idx = tl.where(take, start + bi, best_idx)
                best_val = tl.where(take, bm, best_val)
            cur = best_idx
            tl.store(out_ptr + b * T + t, cur)


def masked_fps_fused(xyz: torch.Tensor, mask: torch.Tensor, m: int, block: int = 4096, num_warps: int = 32):
    """Same contract as libs.lib_utils.masked_fps: returns (fps_idx [B,m_eff] long, fps_mask [B,m_eff] bool)."""
    if not (_HAS_TRITON and xyz.is_cuda):
        from libs.lib_utils import masked_fps
        return masked_fps(xyz, mask, m)
    B, N, _ = xyz.shape
    dev = xyz.device
    m = int(max(1, min(m, N)))
    mask = mask.bool()
    valid_counts = mask.sum(dim=1)
    m_eff = max(min(m, int(valid_counts.max().item())), 1)
    xyz_f = xyz.float().contiguous()
    big_neg = torch.finfo(torch.float32).min
    # first point: farthest valid point from the valid centroid (exactly as masked_fps)
    xyz_masked = xyz_f * mask.unsqueeze(-1).float()
    mean_xyz = xyz_masked.sum(dim=1, keepdim=True) / valid_counts.clamp_min(1).view(B, 1, 1).float()
    d2_mean = ((xyz_f - mean_xyz) ** 2).sum(dim=-1)
    d2_mean = torch.where(mask, d2_mean, torch.full_like(d2_mean, big_neg))
    first = d2_mean.argmax(dim=1).to(torch.int32).contiguous()
    mind = torch.full((B, N), big_neg, device=dev, dtype=torch.float32)
    out = torch.empty((B, m_eff), device=dev, dtype=torch.int32)
    _fps_kernel[(B,)](xyz_f, mask.to(torch.int8).contiguous(), first, mind, out, N, m_eff,
                      NEG=big_neg, CHOSEN=-1.0, BLOCK=block, num_warps=num_warps)
    fps_mask = torch.arange(m_eff, device=dev).view(1, m_eff) < valid_counts.view(B, 1)
    return out.long(), fps_mask
