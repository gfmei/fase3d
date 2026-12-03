"""Batch collation for all datasets."""
from typing import Any, Dict, List

import numpy as np
import torch


def _stack_if_present(batch: List[Dict[str, Any]], key: str, dtype):
    if not all(key in b for b in batch):
        return None
    return torch.from_numpy(np.stack([np.asarray(b[key], dtype=dtype) for b in batch], axis=0))


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    B = len(batch)

    # Point clouds have a per-scene number of points: pad every cloud to the batch max by repeating its own points
    # (repeated points fall into occupied voxels, so the tokens are unchanged).  Superpoint ids and the per-point
    # instance / semantic labels (training targets, -1 if absent) are padded with the same indices.
    pcs = [np.asarray(b["point_clouds"], dtype=np.float32) for b in batch]
    sps = [np.asarray(b["spts"], dtype=np.int64) for b in batch]
    inss = [np.asarray(b.get("gt_ins_cls_label", b.get("instance_labels", np.full(p.shape[0], -1, np.int64))),
                       dtype=np.int64).reshape(-1) for b, p in zip(batch, pcs)]
    sems = [np.asarray(b.get("gt_sem_cls_label", np.full(p.shape[0], -1, np.int64)), dtype=np.int64).reshape(-1)
            for b, p in zip(batch, pcs)]
    max_n = max(p.shape[0] for p in pcs)
    pc_pad, sp_pad, in_pad, se_pad = [], [], [], []
    for p, s, il, sl in zip(pcs, sps, inss, sems):
        n = p.shape[0]
        if il.shape[0] != n:
            il = np.full(n, -1, np.int64)
        if sl.shape[0] != n:
            sl = np.full(n, -1, np.int64)
        if n < max_n:
            extra = np.random.choice(n, max_n - n, replace=True)
            p, s = np.concatenate([p, p[extra]], 0), np.concatenate([s, s[extra]], 0)
            il, sl = np.concatenate([il, il[extra]], 0), np.concatenate([sl, sl[extra]], 0)
        pc_pad.append(p)
        sp_pad.append(s)
        in_pad.append(il)
        se_pad.append(sl)
    out["point_clouds"] = torch.from_numpy(np.stack(pc_pad, axis=0)).float()
    out["spts"] = torch.from_numpy(np.stack(sp_pad, axis=0)).long()
    out["gt_ins_cls_label"] = torch.from_numpy(np.stack(in_pad, axis=0)).long()
    out["gt_sem_cls_label"] = torch.from_numpy(np.stack(se_pad, axis=0)).long()
    out["scan_idx"] = torch.as_tensor([int(b.get("scan_idx", -1)) for b in batch], dtype=torch.long)

    for key in ("prompt_bbox", "point_cloud_dims_min", "point_cloud_dims_max", "prompt_iou"):
        val = _stack_if_present(batch, key, np.float32)
        if val is not None:
            out[key] = val.float()
    for key in ("instruction", "instruction_mask", "input_ids", "attention_mask", "labels",
                "obj_instruction", "obj_instruction_mask", "qa_object_ids"):
        val = _stack_if_present(batch, key, np.int64)
        if val is not None:
            out[key] = val.long()
    for key in ("instruction_text", "target_text", "task_name", "scene_id"):
        if any(key in b for b in batch):
            out[key] = [b.get(key) for b in batch]

    # ---- object prompts: [Kp,6] (one object) or [Kobj,Kp,6] (all objects of a scene), padded to
    # [B, Kobj_max, Kp_max, 6] ----
    if not any("prompt_data" in b for b in batch):
        return out
    norm = []
    for b in batch:
        pd = np.asarray(b["prompt_data"], dtype=np.float32)
        pm = np.asarray(b.get("prompt_mask", 0), dtype=np.float32)
        pt = np.asarray(b.get("prompt_type", 0), dtype=np.int64).reshape(-1)
        oid = np.asarray(b.get("object_ids", -1), dtype=np.int64).reshape(-1)
        pom = np.asarray(b["prompt_obj_mask"], dtype=np.float32).reshape(-1) \
            if b.get("prompt_obj_mask") is not None else None
        if pd.ndim == 2:
            pd = pd[None, ...]
        if pm.ndim == 1:
            pm = pm[None, ...]
        if pd.ndim != 3 or pd.shape[-1] != 6:
            raise ValueError(f"prompt_data must be [Kp,6] or [Kobj,Kp,6], got {pd.shape}")
        Kobj, Kp = pd.shape[:2]
        if pm.shape != (Kobj, Kp):
            raise ValueError(f"prompt_mask shape mismatch: got {pm.shape}, expected {(Kobj, Kp)}")
        if pt.size == 0:
            pt = np.zeros((Kobj,), dtype=np.int64)
        elif pt.size == 1 and Kobj > 1:
            pt = np.full((Kobj,), int(pt[0]), dtype=np.int64)
        oid = np.concatenate([oid, np.full((max(Kobj - oid.size, 0),), -1, dtype=np.int64)])[:Kobj] \
            if oid.size != 1 or Kobj == 1 else np.full((Kobj,), int(oid[0]), dtype=np.int64)
        if pom is None:
            pom = (pm.sum(-1) > 0).astype(np.float32)
        elif pom.size == 1 and Kobj > 1:
            pom = np.full((Kobj,), float(pom[0]), dtype=np.float32)
        norm.append((pd, pm, pt, oid, pom))

    Kobj_max = max(x[0].shape[0] for x in norm)
    Kp_max = max(x[0].shape[1] for x in norm)
    pd_pad = np.zeros((B, Kobj_max, Kp_max, 6), dtype=np.float32)
    pm_pad = np.zeros((B, Kobj_max, Kp_max), dtype=np.float32)
    pt_pad = np.zeros((B, Kobj_max), dtype=np.int64)
    oid_pad = np.full((B, Kobj_max), -1, dtype=np.int64)
    pom_pad = np.zeros((B, Kobj_max), dtype=np.float32)
    for i, (pd, pm, pt, oid, pom) in enumerate(norm):
        ko, kp = pd.shape[:2]
        pd_pad[i, :ko, :kp] = pd
        pm_pad[i, :ko, :kp] = pm
        pt_pad[i, :ko] = pt
        oid_pad[i, :ko] = oid
        pom_pad[i, :ko] = pom
    out["prompt_data"] = torch.from_numpy(pd_pad).float()
    out["prompt_mask"] = torch.from_numpy(pm_pad).float()
    out["prompt_type"] = torch.from_numpy(pt_pad).long()
    out["object_ids"] = torch.from_numpy(oid_pad).long()
    out["prompt_obj_mask"] = torch.from_numpy(pom_pad).float()
    return out
