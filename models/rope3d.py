"""3D interleaved RoPE on the Qwen2.5-VL language model (``--rope3d 1``).

Every token of the [visual prompt][vision tokens] prefix gets a METRIC 3D position (x, y, z) inside the LLM's
rotary embedding (the tokenizer's additive coordinate PE is switched off); text tokens keep ordinary 1D positions
(t = h = w) continuing after the prefix.

Two pieces:
  1. INTERLEAVED axis composition.  Qwen2.5-VL's MRoPE splits the rotary frequencies into contiguous
     sections [16, 24, 24] for (t, h, w), so each axis only sees one band (one axis gets only the
     high frequencies, another only the low ones).  Here frequency f uses axis f % 3, so x, y and z
     each get high, mid and low frequencies.  For text tokens the three position streams are equal,
     so the composition is identical to standard 1D RoPE (the LLM's text behaviour is unchanged).
  2. POSITION MAPPING hook on the decoder's rotary embedding.  The model itself keeps producing 1D
     positions 0..L-1 (training, prefill and every KV-cache decode step, also for beam-expanded
     batches); the hook maps them: index i < Lp (prefix) -> the token's 3D position (metric /
     ``res``, relative to the scene's min corner), index i >= Lp -> base + (i - Lp) on all 3 axes,
     where base = max prefix position + 1 (Qwen2.5-VL convention: text resumes after the image).
     So no change to HF generate / position_ids plumbing is needed.

Usage (models/fase3d.py):  rot = install(language_stack); set_context(rot, Rope3DContext(...)) before
an LLM call; set_context(rot, None) after.
"""
from __future__ import annotations

import torch

INTERLEAVED = False                     # set by install(); read by kl_attention's own RoPE composition


def compose_interleaved(x: torch.Tensor) -> torch.Tensor:
    """x [3, B, L, hd] (per-axis cos or sin, hd = 2 x n_freq) -> [B, L, hd]; frequency f uses axis f % 3."""
    hd = x.size(-1)
    f = torch.arange(hd, device=x.device) % (hd // 2)
    axis = (f % 3).view(1, 1, 1, hd).expand(1, *x.shape[1:])
    return x.gather(0, axis).squeeze(0)


def interleaved_apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section=None, unsqueeze_dim=1):
    """Drop-in for transformers' Qwen2.5-VL ``apply_multimodal_rotary_pos_emb`` (sections ignored)."""
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import rotate_half
    cos = compose_interleaved(cos).unsqueeze(unsqueeze_dim)
    sin = compose_interleaved(sin).unsqueeze(unsqueeze_dim)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class Rope3DContext:
    """pos3d [B, Lp, 3] float positions of the prefix tokens; base [B] first text position."""

    def __init__(self, pos3d: torch.Tensor, base: torch.Tensor, valid: torch.Tensor = None):
        self.pos3d = pos3d.float()
        self.base = base.float().view(-1)
        # [B, Lp] valid prefix tokens (padded vision tokens = False).  Needed in GENERATION, where HF builds
        # positions as attention-mask cumsum (pads skipped) while training uses plain indices 0..L-1.
        self.valid = None if valid is None else valid.bool()
        self.cumsum = False        # set True around HF generate() (Fase3D._generate)

    def map(self, position_ids: torch.Tensor) -> torch.Tensor:
        """[3, B', L] model positions (1D ids replicated) -> [3, B', L] 3D float positions."""
        Bp = position_ids.size(1)
        pos3d, base = self.pos3d.to(position_ids.device), self.base.to(position_ids.device)
        valid = None if self.valid is None else self.valid.to(position_ids.device)
        if Bp != pos3d.size(0):                                   # beam search expands the batch
            rep = Bp // pos3d.size(0)
            pos3d, base = pos3d.repeat_interleave(rep, 0), base.repeat_interleave(rep, 0)
            valid = None if valid is None else valid.repeat_interleave(rep, 0)
        Lp = pos3d.size(1)
        p = position_ids[0].long()                                # [B', L]
        if self.cumsum and valid is not None:
            # generation: p = number of valid tokens before this one.  The c-th valid prefix token keeps its own
            # 3D position and text continues at base + (c - #valid prefix), i.e. the training (index) layout.
            nval = valid.sum(1, keepdim=True)                                         # [B',1]
            order = torch.argsort((~valid).to(torch.int8), dim=1, stable=True)       # valid indices first
            pos3d = pos3d.gather(1, order.unsqueeze(-1).expand(-1, -1, 3))
            inside = p < nval
            tab = pos3d.gather(1, p.clamp(0, Lp - 1).unsqueeze(-1).expand(-1, -1, 3))
            txt = ((p - nval).float() + base.view(-1, 1)).unsqueeze(-1).expand(-1, -1, 3)
            return torch.where(inside.unsqueeze(-1), tab, txt).permute(2, 0, 1).contiguous()
        inside = p < Lp
        tab = pos3d.gather(1, p.clamp(0, Lp - 1).unsqueeze(-1).expand(-1, -1, 3))   # [B', L, 3]
        txt = ((p - Lp).float() + base.view(-1, 1)).unsqueeze(-1).expand(-1, -1, 3)
        return torch.where(inside.unsqueeze(-1), tab, txt).permute(2, 0, 1).contiguous()


def install(language_stack) -> torch.nn.Module:
    """Patch the Qwen2.5-VL MRoPE composition to INTERLEAVED and wrap the decoder rotary embedding with
    the position-mapping hook.  Returns the rotary module (pass it to set_context)."""
    global INTERLEAVED
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as m
    rot = getattr(language_stack, "rotary_emb", None)
    if rot is None:
        raise RuntimeError("rope3d: the language stack has no rotary_emb (only Qwen2.5-VL is supported)")
    if not getattr(rot, "_rope3d_wrapped", False):
        orig = rot.forward

        def forward(x, position_ids):
            ctx = getattr(rot, "_rope3d_ctx", None)
            if ctx is not None:
                position_ids = ctx.map(position_ids)
            return orig(x, position_ids)

        rot.forward = forward
        rot._rope3d_wrapped = True
        rot._rope3d_ctx = None
    m.apply_multimodal_rotary_pos_emb = interleaved_apply_multimodal_rotary_pos_emb
    INTERLEAVED = True
    return rot


def set_context(rot, ctx):
    if rot is not None:
        rot._rope3d_ctx = ctx


def prompt_positions(boxes: torch.Tensor, P: int) -> torch.Tensor:
    """Metric positions of the P visual-prompt tokens for boxes [..., 6] (centre, size) -> [..., P, 3]:
    P == 9 (geometry token + 8 box-octant tokens, octant k = 4*(x>0) + 2*(y>0) + (z>0), as in
    models/vprompt.py) -> [centre, octant centres]; otherwise every prompt token sits at the centre."""
    c, s = boxes[..., :3].float(), boxes[..., 3:6].float()
    if P == 9:
        k = torch.arange(8, device=boxes.device)
        sign = torch.stack([(k >> 2) & 1, (k >> 1) & 1, k & 1], -1).float() * 2 - 1      # [8,3]
        octs = c.unsqueeze(-2) + sign * (s.unsqueeze(-2) * 0.25)
        return torch.cat([c.unsqueeze(-2), octs], dim=-2)
    return c.unsqueeze(-2).expand(*c.shape[:-1], max(int(P), 0), 3)


def prefix_context(prompt_xyz, v_coords, v_masks, res: float, origin=None):
    """Build the Rope3DContext for a [prompt (P)][vision (Nv)] prefix.
    prompt_xyz [B,P,3] metric or None (P = 0); v_coords [B,Nv,3] metric; v_masks [B,Nv] (0 = pad).
    Positions = (xyz - origin) / res, origin = per-scene min of the valid vision tokens."""
    vm = v_masks.bool()
    vc = v_coords.float()
    if origin is None:
        big = torch.full_like(vc, float("inf"))
        origin = torch.where(vm.unsqueeze(-1), vc, big).amin(1)                     # [B,3]
        origin = torch.where(torch.isfinite(origin), origin, torch.zeros_like(origin))
    vpos = (vc - origin.unsqueeze(1)) / float(res)
    vpos = torch.where(vm.unsqueeze(-1), vpos, torch.zeros_like(vpos))
    parts, valid = [vpos], [vm]
    if prompt_xyz is not None and prompt_xyz.size(1) > 0:
        ppos = (prompt_xyz.float().to(vc.device) - origin.unsqueeze(1)) / float(res)
        parts.insert(0, ppos)
        valid.insert(0, torch.ones(ppos.shape[:2], dtype=torch.bool, device=vc.device))
    pos3d = torch.cat(parts, 1)
    ok = torch.cat(valid, 1)
    base = torch.where(ok.unsqueeze(-1), pos3d, torch.full_like(pos3d, -1e9)).amax(dim=(1, 2)).clamp_min(0) + 1.0
    return Rope3DContext(pos3d, base, valid=ok), origin
