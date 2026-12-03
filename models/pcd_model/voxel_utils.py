"""Small helpers for packed (batch-folded) voxel sets."""
import torch


def _densify_by_batch(vals, batch_id, B, M, dev):
    """Assign the items of a packed list (sorted stably by scene) to slots 0, 1, 2, ... of their scene.
    Returns (order, scene of each sorted item, its slot, slot < M)."""
    order = torch.argsort(batch_id, stable=True)
    bs = batch_id[order]
    slot = torch.zeros_like(bs)
    if bs.numel():
        first = torch.ones_like(bs, dtype=torch.bool)
        first[1:] = bs[1:] != bs[:-1]
        gstart = torch.cummax(
            torch.where(first, torch.arange(bs.numel(), device=dev), torch.zeros_like(bs)), 0).values
        slot = torch.arange(bs.numel(), device=dev) - gstart
    keep = slot < M
    return order, bs, slot, keep
