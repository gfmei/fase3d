"""Non-parametric Fourier (sin / cos) embedding of 3D coordinates."""
import torch
from torch import nn


class NonPaEmb(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, alpha: float = 1e4, beta: float = 1.0):
        super().__init__()
        self.out_dim, self.alpha, self.beta = out_dim, alpha, beta
        self.num = max(1, out_dim // (in_dim * 2))

    def forward(self, x):
        b, n, c = x.shape
        dev, dt = x.device, x.dtype
        f = torch.arange(self.num, device=dev, dtype=torch.float32)
        bands = (self.alpha ** (f / max(1.0, float(self.num)))).clamp_min(1.0).to(dt)
        z = (self.beta * x.unsqueeze(-1)) / bands
        y = torch.cat([z.sin(), z.cos()], -1).reshape(b, n, c * 2 * self.num)
        if y.size(-1) < self.out_dim:
            y = torch.cat([y, y.new_zeros(b, n, self.out_dim - y.size(-1))], -1)
        return y[..., :self.out_dim]
