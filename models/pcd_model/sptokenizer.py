"""Encoder-free point-cloud tokenizer.

Points are voxelized at ``fine_voxel`` (attributes mean-pooled) and encoded by a two-level submanifold sparse-conv
stem; after the first level the features are averaged inside each superpoint and broadcast back (SptPool).  A
Fourier context enhancer (models/pcd_model/spectral_mixer.py) mixes the voxels along space-filling curves, and the
superpoint graph merge (models/pcd_model/graph_merge.py) turns the superpoints into ``target_tokens`` tokens.

Output: sel_tokens [B,T,c_out], sel_coords [B,T,3], sel_masks [B,T] (+ the per-token superpoint histogram sel_P and
the per-superpoint majority instance / semantic labels when ``return_soft``, used by the training losses).
"""
from typing import Dict

import torch
import torch.nn as nn
import spconv.pytorch as spconv
from spconv.core import ConvAlgo

from libs.lib_spts import dominant_label_per_group, superpoint_pool_broadcast_voxels
from models.pcd_model.graph_merge import GraphTokenMerge
from models.pcd_model.posembed import NonPaEmb
from models.pcd_model.spectral_mixer import SpectralFilterMixer
from models.pcd_model.voxel_utils import _densify_by_batch
from serialization.lib_curve import build_multi_curve_index


def _make_norm(c, kind="rms"):
    if str(kind).lower() in ("bn", "batchnorm", "batch"):
        return nn.BatchNorm1d(c, eps=1e-3, momentum=0.01)
    return nn.RMSNorm(c, eps=1e-5)


class SpTokenizer(nn.Module):
    """voxelize -> SubMConv (level 0) -> SptPool -> SubMConv (levels 1..) -> Fourier enhancer -> superpoint graph merge."""

    # FFT-mixer curve names -> graph-merge curve names (the merge reuses the mixer's serializations)
    _MIX2MERGE = {"hilbert": "hilbert", "hilbert-trans": "thilbert", "z": "zorder", "z-trans": "tzorder"}

    def __init__(
        self,
        coord_in: int = 3,
        c_in: int = 7,
        c_out: int = 512,
        target_tokens: int = 256,
        fine_voxel: float = 0.05,
        kernel=(3, 3),
        norm: str = "rms",
        superpoint_pool: bool = True,
        fft_mixer: bool = True,
        fft_window: int = 128,
        fft_layers: int = 2,
        fft_qk_gate: bool = True,
        graph_k: int = 4,
        graph_window: int = 16,
        graph_stride: int = 8,
        alpha: int = 100,
        beta: int = 1000,
    ):
        super().__init__()
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.target_tokens = int(target_tokens)
        self.fine_voxel = float(fine_voxel)
        self.superpoint_pool = bool(superpoint_pool)
        self.return_fine = False          # set by the visual prompt: also return the fine-voxel cache
        self.use_coord_pe = True          # additive Fourier coordinate PE (switched off when 3D RoPE is used)

        ks = [int(k) for k in kernel]
        K = len(ks)
        dims = [max(self.c_out // (2 ** (K - 1 - i)), 1) for i in range(K)]
        stem_layers, rest_layers = [], []
        in_c = self.c_in
        for i, k in enumerate(ks):
            (stem_layers if i == 0 else rest_layers).extend([
                spconv.SubMConv3d(in_c, dims[i], kernel_size=k, padding=k // 2, bias=False,
                                  indice_key=f"subm{i}", algo=ConvAlgo.Native),
                _make_norm(dims[i], norm), nn.GELU(),
            ])
            in_c = dims[i]
        self.stem = spconv.SparseSequential(*stem_layers)
        self.encoder = spconv.SparseSequential(*rest_layers)

        self.fft_mixer = SpectralFilterMixer(self.c_out, window=int(fft_window), layers=int(fft_layers),
                                             qk_gate=bool(fft_qk_gate)) if fft_mixer else None
        self.sp_merger = GraphTokenMerge(d_model=self.c_out, n_tokens=self.target_tokens, graph_k=int(graph_k),
                                         graph_window=int(graph_window), graph_point_stride=int(graph_stride))
        self.pos_enc = NonPaEmb(coord_in, self.c_out, alpha=alpha, beta=beta)

    def forward(self, xyz, feats, spts, ins_labels=None, sem_labels=None, return_soft=False) -> Dict[str, torch.Tensor]:
        """xyz [B,N,3], feats [B,N,c_in], spts [B,N] superpoint ids (-1 void); ins_labels / sem_labels [B,N] (optional,
        training targets)."""
        B, N, _ = xyz.shape
        dev = xyz.device
        xyz = xyz.float()
        f = feats.float()
        if f.size(-1) != self.c_in:
            f = f[..., :self.c_in] if f.size(-1) > self.c_in else \
                torch.cat([f, f.new_zeros(B, N, self.c_in - f.size(-1))], -1)
        cmin = xyz.amin(1)                                                     # [B,3] per-scene origin
        Cf = f.size(-1)

        # ---- voxelize (scene id folded into the voxel key), mean-pool the point attributes ----
        bidx = torch.arange(B, device=dev).view(B, 1).expand(B, N).reshape(-1)
        vc = torch.floor((xyz.reshape(-1, 3) - cmin[bidx]) / self.fine_voxel).long()
        uniq, inv = torch.unique(torch.cat([bidx.view(-1, 1), vc], dim=1), dim=0, return_inverse=True)
        U = uniq.size(0)
        ff = f.reshape(-1, Cf)
        cnt = ff.new_zeros(U, 1).index_add_(0, inv, torch.ones_like(ff[:, :1]))
        vox_feat = ff.new_zeros(U, Cf).index_add_(0, inv, ff) / cnt.clamp_min(1.0)
        ss = (uniq[:, 1:].amax(0) + 1).tolist()

        # ---- sparse conv stem, SptPool after level 0, Fourier context on the voxels ----
        x = self.stem(spconv.SparseConvTensor(vox_feat, uniq.int(), ss, B))
        if self.superpoint_pool:
            x = x.replace_feature(superpoint_pool_broadcast_voxels(x.features, inv, spts.reshape(-1), bidx, B))
        x = self.encoder(x)
        if self.fft_mixer is not None:
            x = x.replace_feature(self.fft_mixer(x.features, x.indices))
        feat = x.features                                                      # [U,c_out] (submanifold: rows = uniq)
        cb = x.indices[:, 0].long()
        cxyz = (x.indices[:, 1:].float() + 0.5) * self.fine_voxel + cmin[cb]   # voxel centres (m)
        vox_spt = dominant_label_per_group(inv, spts.reshape(-1).long(), U)   # dominant superpoint per voxel

        # ---- per-scene padded voxel arrays [B,M,*] ----
        M = max(int(torch.bincount(cb, minlength=B).max().item()) if cb.numel() else 1, 1)
        dord, bs, slot, _ = _densify_by_batch(cb, cb, B, M, dev)             # M = max count: every voxel fits
        v_feat = feat.new_zeros(B, M, self.c_out)
        v_xyz = cxyz.new_zeros(B, M, 3)
        v_mask = torch.zeros(B, M, device=dev, dtype=torch.long)
        v_spt = torch.full((B, M), -1, dtype=torch.long, device=dev)
        v_feat[bs, slot] = feat[dord].to(v_feat.dtype)
        v_xyz[bs, slot] = cxyz[dord].to(v_xyz.dtype)
        v_mask[bs, slot] = 1
        v_spt[bs, slot] = vox_spt[dord]

        # ---- superpoint graph merge -> tokens ----
        want_soft = bool(return_soft)
        vox = self._voxel_graph_inputs(cb, B, M, slot, dord, v_xyz, v_mask, v_spt)
        tokens, coords, masks, sel_P = self._graph_pool(feat, inv, spts, bidx, xyz, want_soft, vox)

        # ---- training targets: majority instance / semantic label of every superpoint ----
        sp_ins = sp_sem = None
        if want_soft:
            sp_flat = spts.reshape(-1).long()
            vpt = sp_flat >= 0
            Sp = int(sp_flat[vpt].max().item()) + 1 if bool(vpt.any()) else 1
            gid = torch.where(vpt, bidx * Sp + sp_flat, torch.full_like(sp_flat, -1))
            sp_ins = dominant_label_per_group(gid, ins_labels.reshape(-1).long(), B * Sp).view(B, Sp) \
                if ins_labels is not None else torch.full((B, Sp), -1, dtype=torch.long, device=dev)
            sp_sem = dominant_label_per_group(gid, sem_labels.reshape(-1).long(), B * Sp).view(B, Sp) \
                if sem_labels is not None else torch.full((B, Sp), -1, dtype=torch.long, device=dev)

        # ---- scene frame (token centroid + RMS radius) shared with the prompt encoder ----
        mm = masks.unsqueeze(-1).to(coords.dtype)
        csum = mm.sum(1).clamp_min(1.0)
        pe_mean = (coords * mm).sum(1) / csum
        d2 = ((coords - pe_mean.unsqueeze(1)) ** 2).sum(-1, keepdim=True)
        pe_scale = ((d2 * mm).sum(1) / csum).clamp_min(1e-6).sqrt()
        if self.use_coord_pe:
            tokens = tokens + self.pos_enc(coords).to(tokens.dtype) * mm.to(tokens.dtype)

        result = {
            "sel_tokens": tokens,
            "sel_coords": coords,
            "pe_mean": pe_mean,
            "pe_scale": pe_scale,
            "sel_masks": masks.long(),
        }
        if want_soft:
            result["sel_P"] = sel_P                # [B,T,S] per-token superpoint histogram (pooling weights)
            result["sp_ins"] = sp_ins              # [B,S]
            result["sp_sem"] = sp_sem              # [B,S]
        if self.return_fine:
            v_attr = vox_feat.new_zeros(B, M, Cf).float()
            v_attr[bs, slot] = vox_feat.float()[dord]
            result["fine"] = {"xyz": v_xyz, "feat": v_feat, "attr": v_attr, "mask": v_mask}
        return result

    def _voxel_graph_inputs(self, cb, B, M, slot, dord, v_xyz, v_mask, v_spt):
        """Curve serializations of the voxels for the graph merge: the curves the Fourier mixer already ordered in
        this step are converted from its packed order, the others are encoded.  Returns the curve index
        (position -> voxel slot, -1 past the scene's count) and the Hilbert position of every voxel slot."""
        names = list(self.sp_merger.curves)
        dev = v_xyz.device
        U = cb.numel()
        srow = torch.empty(U, dtype=torch.long, device=dev)
        srow[dord] = slot                                                      # packed row -> slot in its scene
        n_per = torch.bincount(cb, minlength=B)
        start = torch.cumsum(n_per, 0) - n_per
        p2o, o2p = {}, {}
        for lyr in (self.fft_mixer.layers if self.fft_mixer is not None else []):
            nm, order = self._MIX2MERGE.get(lyr.curve), getattr(lyr, "last_order", None)
            if nm not in names or nm in p2o or order is None or order.numel() != U:
                continue
            b = cb[order]
            p = torch.arange(U, device=dev) - start[b]
            a = torch.full((B, M), -1, dtype=torch.long, device=dev)
            a[b, p] = srow[order]
            r = torch.full((B, M), -1, dtype=torch.long, device=dev)
            r[b, srow[order]] = p
            p2o[nm], o2p[nm] = a, r
        missing = [nm for nm in names if nm not in p2o]
        if missing:
            idx = build_multi_curve_index(v_xyz.float(), mask=v_mask.bool(), curves=tuple(missing))
            for k, nm in enumerate(missing):
                p2o[nm], o2p[nm] = idx["pos2orig_list"][k], idx["orig2pos_list"][k]
        index = {"curves": names, "pos2orig_list": [p2o[nm] for nm in names]}
        return {"xyz": v_xyz.float(), "spt": v_spt.long(), "index": index, "rank": o2p["hilbert"]}

    def _graph_pool(self, vfeat, inv, spts, bidx, xyz, want_soft, vox):
        """SptPool of the voxel features into superpoint features, then the graph merge.  Superpoint s of scene b
        sits at padded slot (b, s), so sel_P's columns share the id space of sp_ins / sp_sem."""
        B, N, _ = xyz.shape
        U, C = vfeat.shape
        dev = vfeat.device
        sp = spts.reshape(-1).long()
        ok = sp >= 0
        Sp = int(sp[ok].max().item()) + 1 if bool(ok.any()) else 1
        pv, pg = inv[ok].long(), bidx[ok].long() * Sp + sp[ok]                 # point -> voxel, point -> (b, s)
        pk, pw = torch.unique(pv * (B * Sp) + pg, return_counts=True)          # unique (voxel, superpoint) pairs
        pair_v, pair_g, pw = pk // (B * Sp), pk % (B * Sp), pw.float().unsqueeze(-1)
        cnt = torch.zeros(B * Sp, 1, device=dev).index_add_(0, pair_g, pw)
        sfeat = torch.zeros(B * Sp, C, device=dev).index_add_(0, pair_g, pw * vfeat[pair_v].float())
        sfeat = (sfeat / cnt.clamp_min(1.0)).view(B, Sp, C)                    # point-weighted superpoint mean
        sxyz = torch.zeros(B * Sp, 3, device=dev).index_add_(0, pg, xyz.reshape(-1, 3)[ok].float())
        sxyz = (sxyz / cnt.clamp_min(1.0)).view(B, Sp, 3)                      # superpoint centres
        present = cnt.view(B, Sp) > 0
        sp_ids = torch.where(present, torch.arange(Sp, device=dev).view(1, Sp).expand(B, Sp),
                             torch.full((B, Sp), -1, device=dev, dtype=torch.long))
        vsp = vox["spt"].clamp(-1, Sp - 1)
        out = self.sp_merger(sp_feats=sfeat.to(vfeat.dtype), sp_xyz=sxyz, sp_mask=present, point_xyz=vox["xyz"],
                             point_sp_labels=vsp, sp_center_ids=sp_ids, point_mask=(vsp >= 0),
                             curve_index=vox["index"], point_rank=vox["rank"])
        tokens, coords, masks = out["sel_tokens"], out["sel_coords"].float(), out["sel_masks"].long()
        sel_P = None
        if want_soft:   # per-token superpoint histogram = the (detached) pooling weights: a training TARGET
            li = out["local_idx"].clamp_min(0)
            lw = (out["local_w"] * out["local_mask"].float()).detach()
            sel_P = torch.zeros(B, tokens.size(1), Sp, device=dev).scatter_add_(2, li, lw)
            sel_P = sel_P * masks.unsqueeze(-1).float()
        return tokens, coords, masks, sel_P
