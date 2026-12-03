"""Fourier context enhancer on curve-serialized voxels.

Each layer serializes the packed voxels along one space-filling curve (layers alternate curves), cuts every scene's
sequence into windows of W voxels on two grids offset by W/2, applies a learnable complex frequency filter
S' = iFFT(FFT(S) * G) inside each window, blends the two grids with squared-sine (Hann) overlap-add weights, and adds
the result back through a zero-initialized gated residual.  The filter runs at a channel bottleneck ``inner``.
Optional data-dependent gating: y = q * iFFT(G * FFT(k * v)) with q = 1 + Wq v, k = 1 + Wk v (zero-initialized).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _curve_order(indices: torch.Tensor, curve: str, bits: int) -> torch.Tensor:
    """Permutation sorting packed voxels by (scene, curve code).  indices [U,4] = (b, x, y, z)."""
    from serialization import encode
    code = encode(indices[:, 1:].long(), batch=indices[:, 0].long(), depth=bits, order=curve)
    return torch.argsort(code).clone()          # normal tensor (encode runs under inference_mode)


class SpectralFilterLayer(nn.Module):
    def __init__(self, dim: int, window: int = 128, curve: str = "hilbert", bits: int = 10, inner: int = 128,
                 qk_gate: bool = False):
        super().__init__()
        self.dim, self.window, self.curve, self.bits = int(dim), int(window), curve, int(bits)
        # channel BOTTLENECK for the spectral part: FFT / window scatter / gather cost scales with the width,
        # so filter at `inner` channels (down -> filter -> up); inner <= 0 or >= dim keeps the full width.
        self.inner = int(inner) if 0 < int(inner) < self.dim else self.dim
        nf = self.window // 2 + 1
        # complex filter as (real, imag); init = identity (1 + 0j) + small noise
        w = torch.zeros(nf, self.inner, 2)
        w[..., 0] = 1.0
        w += 0.02 * torch.randn_like(w)
        self.filt = nn.Parameter(w)
        self.norm = nn.RMSNorm(self.dim)
        self.down = nn.Linear(self.dim, self.inner, bias=False) if self.inner < self.dim else nn.Identity()
        self.mix = nn.Linear(self.inner, self.dim)          # up-projection + channel mix
        # data-dependent gating y = q * iFFT(G * FFT(k * v)), q = 1 + Wq v, k = 1 + Wk v; zero-init -> q = k = 1
        self.qk_gate = bool(qk_gate)
        if self.qk_gate:
            self.gq = nn.Linear(self.inner, self.inner)
            self.gk = nn.Linear(self.inner, self.inner)
            for m in (self.gq, self.gk):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
        slot = torch.arange(self.window, dtype=torch.float32)
        self.register_buffer("w_main", torch.sin(math.pi * (slot + 0.5) / self.window) ** 2, persistent=False)

    def _grid(self, xs, pos, b, n_per, shift):
        """Filter one window grid.  xs [U,C] curve-sorted, pos = position within its scene."""
        W = self.window
        p = pos + shift
        nwin = torch.div(n_per + shift + W - 1, W, rounding_mode="floor")          # windows per scene
        woff = torch.cumsum(nwin, 0) - nwin
        wid = woff[b] + torch.div(p, W, rounding_mode="floor")
        slot = p % W
        nW = int(nwin.sum().item())
        buf = xs.new_zeros(nW * W, xs.size(1))
        buf[wid * W + slot] = xs
        buf = buf.view(nW, W, -1)
        f = torch.fft.rfft(buf, dim=1)                                               # [nW, W/2+1, C]
        g = torch.view_as_complex(self.filt.float().contiguous())
        y = torch.fft.irfft(f * g.unsqueeze(0), n=W, dim=1)                          # [nW, W, C]
        return y.reshape(nW * W, -1)[wid * W + slot], slot

    def forward(self, feat: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        order = _curve_order(indices, self.curve, self.bits)
        self.last_order = order                                     # reused by the graph merge (same voxels)
        b = indices[order, 0].long()
        B = int(b.max().item()) + 1 if b.numel() else 1
        n_per = torch.bincount(b, minlength=B)
        start = torch.cumsum(n_per, 0) - n_per
        pos = torch.arange(b.numel(), device=b.device) - start[b]
        # norm + down-projection BEFORE the curve gather (gather/scatter move `inner`, not `dim`, channels)
        xs = self.down(self.norm(feat))[order]                     # [U, inner] curve-sorted
        with torch.autocast("cuda", enabled=False):
            xs = xs.float()
            q = None
            if self.qk_gate:
                q = 1.0 + F.linear(xs, self.gq.weight.float(), self.gq.bias.float())
                xs = xs * (1.0 + F.linear(xs, self.gk.weight.float(), self.gk.bias.float()))
            y0, s0 = self._grid(xs, pos, b, n_per, 0)
            y1, s1 = self._grid(xs, pos, b, n_per, self.window // 2)
            w0 = self.w_main[s0].unsqueeze(-1)
            w1 = self.w_main[s1].unsqueeze(-1)
            y = (w0 * y0 + w1 * y1) / (w0 + w1).clamp_min(1e-6)
            if q is not None:
                y = q * y
        out = torch.empty_like(y)
        out[order] = y                                              # back to the packed order (inner width)
        return self.mix(out.to(feat.dtype))                         # up-projection + channel mix


class SpectralFilterMixer(nn.Module):
    """Stack of curve-alternating spectral filter layers on packed voxels, zero-init gated residual."""

    # layers alternate curves (multi-curve serialization across depth)
    CURVES = ("hilbert", "z-trans", "hilbert-trans", "z")

    def __init__(self, dim: int, window: int = 128, layers: int = 2, bits: int = 10, inner: int = 128,
                 qk_gate: bool = False):
        super().__init__()
        self.layers = nn.ModuleList([
            SpectralFilterLayer(dim, window, self.CURVES[i % len(self.CURVES)], bits, inner, qk_gate)
            for i in range(int(layers))
        ])
        self.gates = nn.Parameter(torch.zeros(int(layers), int(dim)))

    def forward(self, feat: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            feat = feat + self.gates[i].to(feat.dtype) * layer(feat, indices)
        return feat
