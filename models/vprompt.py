# -*- coding: utf-8 -*-
"""Box / click visual prompt: 9 tokens placed first in the LLM prefix (before the scene tokens).

  * 1 geometry token = MLP(Fourier(box centre), Fourier(box size), in-box RGB mean / std, log count), in the
    per-scene frame of the tokens (token centroid + RMS radius);
  * 8 content tokens = one per box octant: mean of the object's own fine-voxel features inside the octant (tokenizer
    features before the token merge), mapped by the same tok_up + projector as the scene tokens, plus a
    zero-initialized residual adapter;
  * an empty octant gets a learned token; per-slot and per-kind (box / click) embeddings are added.

A click is a ``CLICK_BOX_SIZE`` cube around the clicked point.  Training and inference build the prompt with the
same functions.
"""
import math

import torch
import torch.nn as nn

BOX_CELLS = 8
N_TOKENS = 1 + BOX_CELLS
CLICK_BOX_SIZE = 0.2          # metres
KIND_NONE, KIND_BOX, KIND_CLICK = 0, 1, 2   # kind embedding ids
_FREQ = 8
_FW = 1 + 2 * _FREQ
GEOM_FEATURES = 6 * _FW + 7   # centre, size (Fourier), rgb mean/std, log count


def _fourier(v):
    s = (2.0 ** torch.arange(_FREQ, device=v.device, dtype=v.dtype)) * math.pi
    a = v.unsqueeze(-1) * s
    return torch.cat([v, a.sin().flatten(-2), a.cos().flatten(-2)], dim=-1)


class VisualPromptEncoder(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        H = int(hidden_size)
        self.hidden_size = H
        self.geometry = nn.Sequential(nn.Linear(GEOM_FEATURES, H // 4), nn.GELU(), nn.Linear(H // 4, H))
        self.content_adapter = nn.Sequential(nn.Linear(H, H // 4), nn.GELU(), nn.Linear(H // 4, H))
        nn.init.zeros_(self.content_adapter[-1].weight)
        nn.init.zeros_(self.content_adapter[-1].bias)
        self.empty_cell = nn.Parameter(torch.randn(H) * 0.02)
        self.slot = nn.Parameter(torch.randn(N_TOKENS, H) * 0.02)
        self.kind = nn.Embedding(3, H)
        nn.init.normal_(self.kind.weight, std=0.02)

    @staticmethod
    def octant_stats(fine, boxes, chunk: int = 32):
        """Pool the fine-voxel cache inside each box octant.

        fine: {"xyz" [B,M,3], "feat" [B,M,C], "attr" [B,M,A] (colour first) or None, "mask" [B,M]}
        boxes: [B,K,6] metric (centre, size).  Returns cell_feat [B,K,8,C] (float32 mean), cell_cnt [B,K,8],
        rgb_mean [B,K,3], rgb_std [B,K,3], box_cnt [B,K]."""
        xyz, feat, mask = fine["xyz"].float(), fine["feat"], fine["mask"].bool()
        attr = fine.get("attr")
        B, M, C = feat.shape
        K = boxes.size(1)
        dev = xyz.device
        cell_sum = torch.zeros(B * K * BOX_CELLS, C, device=dev, dtype=torch.float32)
        cell_cnt = torch.zeros(B * K * BOX_CELLS, device=dev)
        rgb_s = torch.zeros(B * K, 3, device=dev)
        rgb_q = torch.zeros(B * K, 3, device=dev)
        for k0 in range(0, K, chunk):
            k1 = min(K, k0 + chunk)
            bx = boxes[:, k0:k1].float()
            c, h = bx[..., :3], (bx[..., 3:6] * 0.5).clamp_min(0.025)
            rel = (xyz.unsqueeze(1) - c.unsqueeze(2)) / h.unsqueeze(2)       # [B,k,M,3]
            inside = mask.unsqueeze(1) & (rel.abs() <= 1.0 + 1e-4).all(-1)   # [B,k,M]
            bi, ki, mi = inside.nonzero(as_tuple=True)
            if bi.numel() == 0:
                continue
            r = rel[bi, ki, mi]
            octant = (r[:, 0] > 0).long() * 4 + (r[:, 1] > 0).long() * 2 + (r[:, 2] > 0).long()
            obj = bi * K + (ki + k0)
            cid = obj * BOX_CELLS + octant
            cell_sum.index_add_(0, cid, feat[bi, mi].float())
            cell_cnt.index_add_(0, cid, torch.ones_like(cid, dtype=torch.float32))
            if attr is not None:
                rgb = attr[bi, mi, :3].float()
                rgb_s.index_add_(0, obj, rgb)
                rgb_q.index_add_(0, obj, rgb * rgb)
        cell_feat = (cell_sum / cell_cnt.clamp_min(1.0).unsqueeze(-1)).view(B, K, BOX_CELLS, C)
        cell_cnt = cell_cnt.view(B, K, BOX_CELLS)
        box_cnt = cell_cnt.sum(-1)
        n = box_cnt.view(B * K, 1).clamp_min(1.0)
        mu = rgb_s / n
        sd = (rgb_q / n - mu * mu).clamp_min(0.0).sqrt()
        return cell_feat, cell_cnt, mu.view(B, K, 3), sd.view(B, K, 3), box_cnt

    def forward(self, boxes, kinds, frame_mean, frame_scale, cell_tok, cell_cnt, rgb_mean, rgb_std, box_cnt):
        """boxes [B,K,6] metric, kinds [B,K] long, frame_mean [B,3], frame_scale [B,1],
        cell_tok [B,K,8,H] (projected pooled features), cell_cnt [B,K,8], rgb_* [B,K,3], box_cnt [B,K].
        Returns prompt tokens [B,K,9,H]."""
        dt = self.slot.dtype
        sc = frame_scale.view(-1, 1, 1).float().clamp_min(1e-6)
        cen = (boxes[..., :3].float() - frame_mean.view(-1, 1, 3).float()) / sc
        siz = boxes[..., 3:6].float() / sc
        g = torch.cat([_fourier(cen), _fourier(siz), rgb_mean.float(), rgb_std.float(),
                       torch.log1p(box_cnt.float()).unsqueeze(-1) / 10.0], dim=-1)
        geo = self.geometry(g.to(dt)).unsqueeze(2)                                   # [B,K,1,H]
        cells = cell_tok.to(dt)
        cells = cells + self.content_adapter(cells)
        cells = torch.where((cell_cnt > 0).unsqueeze(-1), cells, self.empty_cell.to(dt))
        tok = torch.cat([geo, cells], dim=2) + self.slot.to(dt)
        return tok + self.kind(kinds.long()).unsqueeze(2).to(dt)
