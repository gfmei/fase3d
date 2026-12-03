"""LoRA adapters for the decoder layers of the language model."""
import math
from typing import List, Sequence

import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x, with W frozen, A Kaiming-initialized and B zero-initialized."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.in_features, self.out_features = base.in_features, base.out_features
        self.r = int(r)
        self.scale = float(alpha) / max(1, self.r)
        self.dropout = nn.Dropout(float(dropout)) if dropout and dropout > 0 else nn.Identity()
        w = base.weight
        self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features, dtype=w.dtype, device=w.device))
        self.lora_B = nn.Parameter(torch.empty(self.out_features, self.r, dtype=w.dtype, device=w.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(dtype=self.base.weight.dtype, device=self.base.weight.device)
        z = F.linear(F.linear(self.dropout(x), self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return self.base(x) + self.scale * z


def parse_layers(spec, n_layers: int) -> List[int]:
    """'all' | k (the first k layers) | 'i,j,...' -> sorted layer indices."""
    s = str(spec).strip().lower()
    if s in ("none", ""):
        return []
    if s == "all":
        return list(range(n_layers))
    if s.isdigit():
        return list(range(min(int(s), n_layers)))
    return sorted({int(p) for p in s.replace(";", ",").split(",") if p.strip() and 0 <= int(p) < n_layers})


def apply_lora(language_stack: nn.Module, layers, r: int, alpha: float, dropout: float = 0.0,
               targets: Sequence[str] = DEFAULT_TARGETS) -> List[int]:
    """Freeze ``language_stack`` and wrap the ``targets`` linears of the selected decoder layers with LoRA.
    Returns the selected layer indices."""
    for p in language_stack.parameters():
        p.requires_grad = False
    idxs = parse_layers(layers, len(language_stack.layers))
    n = 0
    for i in idxs:
        for parent in list(language_stack.layers[i].modules()):
            for name, child in list(parent.named_children()):
                if name in targets and isinstance(child, nn.Linear):
                    setattr(parent, name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                    n += 1
    print(f"[lora] r={r} alpha={alpha} on decoder layers {idxs} ({n} linears)", flush=True)
    return idxs


def expand_lora_rank(state_dict, model_sd, old_scale, new_scale) -> int:
    """Warm-start a larger LoRA rank from a smaller-rank checkpoint (in place on ``state_dict``): the trained rank-r0
    subspace is kept, the extra A rows keep the model's initialization, the extra B columns are zero and B is
    rescaled by old_scale / new_scale (scale = alpha / r), so the adapter computes exactly the same function.
    Returns the number of expanded tensors."""
    ratio = (float(old_scale) / float(new_scale)) if old_scale else 1.0
    n = 0
    for k, v in list(state_dict.items()):
        if k not in model_sd or v.dim() != 2 or tuple(model_sd[k].shape) == tuple(v.shape):
            continue
        tgt = model_sd[k]
        if k.endswith("lora_A") and v.shape[1] == tgt.shape[1] and v.shape[0] < tgt.shape[0]:
            new = tgt.detach().to(device="cpu", dtype=v.dtype).clone()
            new[: v.shape[0]] = v
        elif k.endswith("lora_B") and v.shape[0] == tgt.shape[0] and v.shape[1] < tgt.shape[1]:
            new = torch.zeros(tuple(tgt.shape), dtype=v.dtype)
            new[:, : v.shape[1]] = (v.float() * ratio).to(v.dtype)
        else:
            continue
        state_dict[k] = new
        n += 1
    return n
