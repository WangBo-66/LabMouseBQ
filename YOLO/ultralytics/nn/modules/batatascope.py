# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Custom BatataScope building blocks."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .block import C2f, C3
from .conv import Conv

__all__ = ("C2PSA_LSKA", "C3k2_WTConv", "iAFF")


class _Scale(nn.Module):
    """Learnable per-channel scale used by WTConv."""

    def __init__(self, channels: int, value: float = 1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.full((1, channels, 1, 1), value))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x


def _haar_filters(channels: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Create fixed db1/Haar decomposition and reconstruction filters."""
    lo = torch.tensor([1 / math.sqrt(2), 1 / math.sqrt(2)])
    hi = torch.tensor([1 / math.sqrt(2), -1 / math.sqrt(2)])
    filters = torch.stack(
        (
            lo[:, None] * lo[None, :],
            lo[:, None] * hi[None, :],
            hi[:, None] * lo[None, :],
            hi[:, None] * hi[None, :],
        )
    )
    filters = filters[:, None].repeat(channels, 1, 1, 1)
    return filters, filters.clone()


class WTConv2d(nn.Module):
    """Single-level Haar wavelet convolution following the ECCV 2024 WTConv design."""

    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()
        wt_filter, iwt_filter = _haar_filters(channels)
        self.register_buffer("wt_filter", wt_filter)
        self.register_buffer("iwt_filter", iwt_filter)
        self.channels = channels
        self.base_conv = nn.Conv2d(channels, channels, kernel_size, padding="same", groups=channels)
        self.base_scale = _Scale(channels)
        self.wavelet_conv = nn.Conv2d(
            channels * 4, channels * 4, kernel_size, padding="same", groups=channels * 4, bias=False
        )
        self.wavelet_scale = _Scale(channels * 4, 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        padded = F.pad(x, (0, shape[3] % 2, 0, shape[2] % 2))
        bands = F.conv2d(padded, self.wt_filter, stride=2, groups=self.channels)
        bands = self.wavelet_scale(self.wavelet_conv(bands))
        restored = F.conv_transpose2d(bands, self.iwt_filter, stride=2, groups=self.channels)
        restored = restored[:, :, : shape[2], : shape[3]]
        return self.base_scale(self.base_conv(x)) + restored


class BottleneckWTConv(nn.Module):
    """Residual bottleneck whose spatial transform is WTConv."""

    def __init__(self, c1: int, c2: int, shortcut: bool = True, g: int = 1, e: float = 1.0):
        super().__init__()
        hidden = int(c2 * e)
        self.cv1 = Conv(c1, hidden, 1, 1)
        self.wt = WTConv2d(hidden, kernel_size=5)
        self.cv2 = Conv(hidden, c2, 1, 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.wt(self.cv1(x)))
        return x + y if self.add else y


class C3kWTConv(C3):
    """C3k variant built from WTConv bottlenecks."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        hidden = int(c2 * e)
        self.m = nn.Sequential(*(BottleneckWTConv(hidden, hidden, shortcut, g) for _ in range(n)))


class C3k2_WTConv(C2f):
    """YOLO11 C3k2 block with WTConv bottlenecks for texture enhancement."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        g: int = 1,
        shortcut: bool = True,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3kWTConv(self.c, self.c, 2, shortcut, g)
            if c3k
            else BottleneckWTConv(self.c, self.c, shortcut, g)
            for _ in range(n)
        )


class LSKA(nn.Module):
    """Large separable kernel attention using the official 7x7 LSKA factorization."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv0h = nn.Conv2d(channels, channels, (1, 3), padding=(0, 1), groups=channels)
        self.conv0v = nn.Conv2d(channels, channels, (3, 1), padding=(1, 0), groups=channels)
        self.spatial_h = nn.Conv2d(channels, channels, (1, 3), padding=(0, 2), dilation=2, groups=channels)
        self.spatial_v = nn.Conv2d(channels, channels, (3, 1), padding=(2, 0), dilation=2, groups=channels)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention = self.conv0v(self.conv0h(x))
        attention = self.spatial_v(self.spatial_h(attention))
        return x * self.proj(attention)


class PSABlockLSKA(nn.Module):
    """YOLO11 PSA residual block with LSKA replacing self-attention."""

    def __init__(self, channels: int):
        super().__init__()
        self.attn = LSKA(channels)
        self.ffn = nn.Sequential(Conv(channels, channels * 2, 1), Conv(channels * 2, channels, 1, act=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x)
        return x + self.ffn(x)


class C2PSA_LSKA(nn.Module):
    """C2PSA variant that uses large-separable-kernel spatial attention."""

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        super().__init__()
        if c1 != c2:
            raise ValueError(f"C2PSA_LSKA requires equal input/output channels, got {c1}/{c2}")
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.m = nn.Sequential(*(PSABlockLSKA(self.c) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        return self.cv2(torch.cat((a, self.m(b)), 1))


class iAFF(nn.Module):
    """Iterative attentional feature fusion for two same-shaped feature maps."""

    def __init__(self, input_channels: list[int], channels: int, reduction: int = 4):
        super().__init__()
        if len(input_channels) != 2:
            raise ValueError(f"iAFF expects exactly two input channel definitions, got {input_channels}")
        self.projections = nn.ModuleList(
            nn.Identity() if c == channels else Conv(c, channels, 1, 1) for c in input_channels
        )
        inter = max(channels // reduction, 1)

        def local_attention() -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(channels, inter, 1, bias=False),
                nn.BatchNorm2d(inter),
                nn.ReLU(inplace=True),
                nn.Conv2d(inter, channels, 1, bias=False),
                nn.BatchNorm2d(channels),
            )

        def global_attention() -> nn.Sequential:
            return nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels, inter, 1, bias=False),
                nn.BatchNorm2d(inter),
                nn.ReLU(inplace=True),
                nn.Conv2d(inter, channels, 1, bias=False),
                nn.BatchNorm2d(channels),
            )

        self.local_att = local_attention()
        self.global_att = global_attention()
        self.local_att2 = local_attention()
        self.global_att2 = global_attention()
        self.sigmoid = nn.Sigmoid()

    def forward(self, inputs: list[torch.Tensor]) -> torch.Tensor:
        if len(inputs) != 2:
            raise ValueError(f"iAFF expects exactly two inputs, got {len(inputs)}")
        x, residual = (projection(value) for projection, value in zip(self.projections, inputs))
        fused = x + residual
        weight = self.sigmoid(self.local_att(fused) + self.global_att(fused))
        fused = x * weight + residual * (1 - weight)
        weight = self.sigmoid(self.local_att2(fused) + self.global_att2(fused))
        return x * weight + residual * (1 - weight)
