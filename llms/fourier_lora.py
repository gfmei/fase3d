"""Fourier-augmented LoRA (``--lora_fft 1``): the Global Filter Module (GFM) in front of the FFN of every LoRA layer,
applied to the vision prefix only.

For every vision token z (positions [0, VIS_LEN) of the current LLM call):
    z_mixed = iFFT( FFT(z) * G )   along the channel dim, N_h heads of D / N_h channels (rFFT per head)
    z_out   = (z + z_mixed) / 2    replaces z as the FFN input (base + LoRA)
G = 1 + delta with delta zero-initialized, so the module starts as the identity.

The host model declares the length of the vision prefix before every LLM call (``set_vis_len``).  KV-cache decode
steps carry no prefix and pass straight through.
"""
import torch
import torch.nn as nn

VIS_LEN = 0          # [0, VIS_LEN) = vision prefix of the current LLM call; 0 = off


def set_vis_len(n: int) -> None:
    global VIS_LEN
    VIS_LEN = int(n)


class GlobalFilter(nn.Module):
    """Per-token multi-head channel-domain filter: z -> (z + irfft(rfft(z) * G)) / 2."""

    def __init__(self, dim: int, heads: int = 8):
        super().__init__()
        if dim % heads:
            raise ValueError(f"GlobalFilter: dim {dim} not divisible by heads {heads}")
        self.dim, self.heads, self.hd = int(dim), int(heads), int(dim) // int(heads)
        self.delta = nn.Parameter(torch.zeros(self.heads, self.hd // 2 + 1, 2))   # G = 1 + delta (complex)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        sh = z.shape
        with torch.autocast("cuda", enabled=False):
            x = z.float().reshape(*sh[:-1], self.heads, self.hd)
            d = self.delta.float()
            g = torch.complex(1.0 + d[..., 0], d[..., 1])
            y = torch.fft.irfft(torch.fft.rfft(x, dim=-1) * g, n=self.hd, dim=-1)
            out = 0.5 * (x + y)
        return out.reshape(sh).to(z.dtype)


def install(language_stack: nn.Module, layer_idxs, heads: int = 8) -> int:
    """Attach a GlobalFilter (as ``mlp.lora_gfm``, trained in the LoRA group) in front of the FFN of each listed
    decoder layer.  Returns the number of new parameters."""
    n_par = 0
    for i in layer_idxs:
        mlp = language_stack.layers[int(i)].mlp
        if hasattr(mlp, "lora_gfm"):
            continue
        p0 = next(mlp.parameters())
        mlp.lora_gfm = GlobalFilter(int(mlp.gate_proj.in_features), heads).to(device=p0.device)
        for p in mlp.lora_gfm.parameters():
            p.requires_grad_(True)
            n_par += p.numel()

        def forward(x, _orig=mlp.forward, _gf=mlp.lora_gfm):
            vl = VIS_LEN
            if vl > 0 and x.dim() == 3 and x.size(1) >= vl:
                x = torch.cat([_gf(x[:, :vl]), x[:, vl:]], dim=1)
            return _orig(x)

        mlp.forward = forward
    return n_par
