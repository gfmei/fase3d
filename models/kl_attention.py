"""Training-only KL supervision of the LLM's decoder attention onto the target object's scene tokens.

Follows Eq. (3) of Esmaeilkhani & Latecki, "Direct Visual Grounding by Directing Attention of Visual Tokens"
(arXiv:2511.12738).  For every supervised sample the queries are the causal rows predicting the answer tokens and the
keys are the scene tokens.  In every patched decoder layer the attention logits of these rows are softmax-normalized
over the scene keys separately per head (this cancels the full-sequence denominator, so no full attention matrix is
materialized), averaged over heads and over the query rows, and KL(target || attention) is taken.  The loss is the
layer mean, summed over samples and divided by the batch size.  The target is each scene token's occupancy by the
target object, normalized and mixed with ``smoothing`` uniform mass.

q / k are captured with forward hooks on ``q_proj`` / ``k_proj`` (so LoRA deltas are included) and the layer's own
multimodal RoPE is re-applied.  The context lives on each attention module (``_kl_ctx``) and is not cleared after the
forward: non-reentrant gradient checkpointing re-runs the layer during backward and must take the same path.  Every
generation entry point sets it to None.
"""
from dataclasses import dataclass, field
from types import MethodType
from typing import Dict, List, Optional

import math
import torch
import torch.nn.functional as F


@dataclass
class KLAttnContext:
    rows: torch.Tensor            # [R] batch rows supervised
    query_pos: torch.Tensor       # [R] sequence index of the query row, or [R,Q] several query rows
    vis_pos: torch.Tensor         # [R,Nv] sequence indices of the vision keys
    targets: torch.Tensor         # [R,Nv] smoothed target distribution (0 on padding)
    region_mask: torch.Tensor     # [R,Nv] valid vision keys
    losses: Dict[int, torch.Tensor] = field(default_factory=dict)
    query_mask: Optional[torch.Tensor] = None   # [R,Q] valid query rows (with a 2-D query_pos)


def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _compose_mrope(x, mrope_section):
    """Qwen2.5-VL multimodal RoPE: [3,B,S,hd] (t/h/w) -> [B,S,hd], exactly as the attention composes it."""
    from models import rope3d
    if rope3d.INTERLEAVED:                       # 3D RoPE: same interleaved composition as the patched attention
        return rope3d.compose_interleaved(x)
    sec = list(mrope_section) * 2
    return torch.cat([m[i % 3] for i, m in enumerate(x.split(sec, dim=-1))], dim=-1)


def _grounded_forward(module, *args, **kwargs):
    ctx = getattr(module, "_kl_ctx", None)
    base = type(module).forward
    if ctx is None:
        return base(module, *args, **kwargs)
    sel = {}
    hd = int(module.head_dim)

    qp = ctx.query_pos if ctx.query_pos.dim() == 2 else ctx.query_pos.unsqueeze(1)          # [R,Q]
    qmask = ctx.query_mask if ctx.query_mask is not None else torch.ones_like(qp, dtype=torch.bool)

    def cap_q(_m, _a, out):
        q = out[ctx.rows.unsqueeze(1), qp]                          # [R, Q, heads * hd]
        sel["q"] = q.reshape(q.shape[0], q.shape[1], -1, hd)

    def cap_k(_m, _a, out):
        k = out[ctx.rows.unsqueeze(1), ctx.vis_pos]                 # [R, Nv, kv_heads * hd]
        sel["k"] = k.reshape(k.shape[0], k.shape[1], -1, hd)

    hs = [module.q_proj.register_forward_hook(cap_q), module.k_proj.register_forward_hook(cap_k)]
    try:
        result = base(module, *args, **kwargs)
    finally:
        for h in hs:
            h.remove()
    pe = kwargs.get("position_embeddings")
    if pe is None:
        pe = args[-1]
    cos, sin = pe
    if cos.dim() == 4:                                              # MRoPE [3,B,S,hd]
        rp = getattr(module.config, "rope_parameters", None) or getattr(module.config, "rope_scaling", None)
        cos, sin = _compose_mrope(cos, rp["mrope_section"]), _compose_mrope(sin, rp["mrope_section"])
    # cos/sin now [B,S,hd]
    qc = cos[ctx.rows.unsqueeze(1), qp].unsqueeze(1)                # [R,1,Q,hd]
    qs = sin[ctx.rows.unsqueeze(1), qp].unsqueeze(1)
    kc = cos[ctx.rows.unsqueeze(1), ctx.vis_pos].unsqueeze(1)       # [R,1,Nv,hd]
    ks = sin[ctx.rows.unsqueeze(1), ctx.vis_pos].unsqueeze(1)
    q = sel["q"].transpose(1, 2)                                    # [R, heads, Q, hd]
    k = sel["k"].transpose(1, 2)                                    # [R, kv_heads, Nv, hd]
    q = q * qc + _rotate_half(q) * qs
    k = k * kc + _rotate_half(k) * ks
    groups = q.shape[1] // k.shape[1]
    if groups > 1:
        k = k.repeat_interleave(groups, dim=1)                      # == transformers repeat_kv
    scores = (q.float() @ k.float().transpose(-1, -2)) * float(module.scaling)              # [R,H,Q,Nv]
    rm = ctx.region_mask[:, None, None, :]
    scores = scores.masked_fill(~rm, float("-inf"))
    logp = F.log_softmax(scores, dim=-1).masked_fill(~rm, 0.0)     # per-head over vision keys
    log_mean = torch.logsumexp(logp, dim=1) - math.log(scores.shape[1])                     # [R,Q,Nv] head mean
    # average the attention distributions over the valid query rows (Q = 1: identical to the single row)
    cnt = qmask.float().sum(1, keepdim=True).clamp_min(1.0)
    lw = torch.where(qmask, -torch.log(cnt), torch.full_like(cnt.expand_as(qmask), float("-inf")))
    log_avg = torch.logsumexp(log_mean + lw.unsqueeze(-1), dim=1)                           # [R,Nv]
    kl = F.kl_div(log_avg.masked_fill(~ctx.region_mask, 0.0), ctx.targets, reduction="none").sum(-1)
    ctx.losses[int(module.layer_idx)] = kl                          # [R]
    return result


def parse_layers(spec, n_layers: int):
    """'all' | 'a-b' (inclusive) | 'i,j,k' | mixes like '18-23,30' -> sorted layer indices in [0, n_layers)."""
    spec = str(spec or "all").strip().lower()
    if spec in ("all", ""):
        return list(range(n_layers))
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            a = int(a) if a else 0
            b = int(b) if b else n_layers - 1
            out.update(range(max(a, 0), min(b, n_layers - 1) + 1))
        elif part:
            out.add(int(part) % n_layers)
    return sorted(out)


def install(language_stack, layers=None) -> List[torch.nn.Module]:
    """Patch the Qwen2.5-VL decoder self-attentions (all, or only the indices in `layers`)."""
    mods = []
    keep = None if layers is None else set(int(i) for i in layers)
    for li, layer in enumerate(getattr(language_stack, "layers", [])):
        if keep is not None and li not in keep:
            continue
        attn = getattr(layer, "self_attn", None)
        if attn is None or not hasattr(attn, "q_proj"):
            raise TypeError("KL attention needs q_proj / k_proj attention modules.")
        if getattr(attn, "sliding_window", None):
            raise ValueError("KL attention requires full-attention decoder layers (sliding window found).")
        attn.forward = MethodType(_grounded_forward, attn)
        attn._kl_ctx = None
        mods.append(attn)
    if not mods:
        raise RuntimeError("KL attention: no decoder layers found on the language stack.")
    return mods


def set_context(mods, ctx):
    for m in mods:
        m._kl_ctx = ctx


def layer_mean(ctx: KLAttnContext, n_layers: int) -> torch.Tensor:
    if len(ctx.losses) != n_layers:
        raise RuntimeError(f"KL attention traversed {len(ctx.losses)} of {n_layers} decoder layers.")
    return torch.stack([ctx.losses[i] for i in sorted(ctx.losses)]).mean(0)   # [R]
