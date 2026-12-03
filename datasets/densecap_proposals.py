"""Mask3D-proposal dense-captioning evaluation (``m@kIoU`` protocol).

Evaluation only.  Every ground-truth object is assigned a Mask3D proposal (boxes after greedy score-ordered NMS); the
proposal box replaces the ground-truth box in every prompt channel (box corners, visual-prompt box, box text), the
model captions it, and the caption counts at threshold k only if IoU(proposal, GT) >= k (otherwise it is scored as
``sos eos``).  Caches hold ``aligned_boxes`` (cx, cy, cz, dx, dy, dz) and ``scores`` per scene, in the aligned frame
of the (un-augmented) validation point clouds.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Axis-aligned IoU of (cx,cy,cz,dx,dy,dz) boxes: a [N,6], b [M,6] -> [N,M]."""
    a = np.asarray(a, np.float64).reshape(-1, 6)
    b = np.asarray(b, np.float64).reshape(-1, 6)
    alo, ahi = a[:, None, :3] - a[:, None, 3:] / 2, a[:, None, :3] + a[:, None, 3:] / 2
    blo, bhi = b[None, :, :3] - b[None, :, 3:] / 2, b[None, :, :3] + b[None, :, 3:] / 2
    inter = np.clip(np.minimum(ahi, bhi) - np.maximum(alo, blo), 0, None).prod(-1)
    va = a[:, 3:].prod(-1)[:, None]
    vb = b[:, 3:].prod(-1)[None, :]
    return inter / np.maximum(va + vb - inter, 1e-12)


@lru_cache(maxsize=512)
def scene_proposals(proposal_dir: str, scene_id: str, nms_iou: float = 0.5,
                    score_threshold: float = 0.0, top_k: int = 0) -> np.ndarray:
    """Retained proposal boxes [n,6] of one scene (score filter -> greedy NMS -> top-k)."""
    path = os.path.join(proposal_dir, f"{scene_id}.npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"missing Mask3D proposal cache {path}")
    with np.load(path) as z:
        boxes = np.asarray(z["aligned_boxes"], np.float64).reshape(-1, 6)
        scores = np.asarray(z["scores"], np.float64).reshape(-1)
    order = [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] >= score_threshold]
    if nms_iou > 0 and order:
        kept = []
        for i in order:
            if not kept or float(box_iou(boxes[i], boxes[kept]).max()) <= nms_iou:
                kept.append(i)
        order = kept
    if top_k > 0:
        order = order[:top_k]
    return boxes[np.asarray(order, np.int64)].reshape(-1, 6)


def gt_box_metric(ret: dict, obj_id: int):
    """The object's GT box (cx,cy,cz,dx,dy,dz) in the point-cloud frame, or None."""
    gt_obj = np.asarray(ret["gt_object_ids"], np.int64)
    present = np.asarray(ret["gt_box_present"], np.float32)
    sel = np.where((gt_obj == int(obj_id)) & (present > 0.5))[0]
    if sel.size == 0:
        return None
    mn = np.asarray(ret["point_cloud_dims_min"], np.float64).reshape(3)
    mx = np.asarray(ret["point_cloud_dims_max"], np.float64).reshape(3)
    c = np.asarray(ret["gt_box_centers_normalized"], np.float64)[sel[0]] * (mx - mn) + mn
    s = np.asarray(ret["gt_box_sizes_normalized"], np.float64)[sel[0]] * (mx - mn)
    return np.concatenate([c, s])


def match(gt_box, proposals: np.ndarray):
    """(best proposal box [6], IoU) for one GT box; (None, 0.0) if nothing to match."""
    if gt_box is None or proposals.shape[0] == 0:
        return None, 0.0
    ious = box_iou(gt_box, proposals)[0]
    j = int(ious.argmax())
    return proposals[j].copy(), float(ious[j])


def gt_boxes_all(ret: dict):
    """All present GT boxes of the scene [G,6] (point-cloud frame) and their object ids [G]."""
    gt_obj = np.asarray(ret["gt_object_ids"], np.int64)
    present = np.asarray(ret["gt_box_present"], np.float32) > 0.5
    mn = np.asarray(ret["point_cloud_dims_min"], np.float64).reshape(3)
    mx = np.asarray(ret["point_cloud_dims_max"], np.float64).reshape(3)
    c = np.asarray(ret["gt_box_centers_normalized"], np.float64)[present] * (mx - mn) + mn
    s = np.asarray(ret["gt_box_sizes_normalized"], np.float64)[present] * (mx - mn)
    return np.concatenate([c, s], axis=1), gt_obj[present]


class ExclusiveMatcher:
    """Scan2Cap assignment: every proposal belongs to its best-IoU GT object (among all the scene's objects); a GT
    object takes the best proposal assigned to it.  An object with no assigned proposal still gets its best-overlap
    box captioned, but with IoU 0 (scored as unmatched).  ``match`` instead lets one proposal serve two objects."""

    def __init__(self, ret: dict, proposals: np.ndarray):
        self.props = proposals
        boxes, self.ids = gt_boxes_all(ret)
        self.M = box_iou(proposals, boxes) if (proposals.shape[0] and boxes.shape[0]) else None   # [P,G]
        self.best_g = self.M.argmax(1) if self.M is not None else None

    def __call__(self, obj_id: int):
        if self.M is None:
            return None, 0.0
        g = np.where(self.ids == int(obj_id))[0]
        if g.size == 0:
            return None, 0.0
        g = int(g[0])
        mine = self.best_g == g
        if mine.any():
            j = int(np.where(mine)[0][self.M[mine, g].argmax()])
            return self.props[j].copy(), float(self.M[j, g])
        j = int(self.M[:, g].argmax())
        return self.props[j].copy(), 0.0


def box_normalized(box: np.ndarray, ret: dict):
    """Metric box -> (centre, size) normalized by the scene dims (the GT box-text convention)."""
    mn = np.asarray(ret["point_cloud_dims_min"], np.float64).reshape(3)
    mx = np.asarray(ret["point_cloud_dims_max"], np.float64).reshape(3)
    span = np.maximum(mx - mn, 1e-6)
    return (box[:3] - mn) / span, box[3:6] / span
