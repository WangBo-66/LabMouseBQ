# SPDX-License-Identifier: AGPL-3.0-or-later
"""SCAPE adapters: space-to-depth Conv, pure-PyTorch CARAFE and grouped EMA.

References: LabSAINT/SPD-Conv, Wang et al. ICCV 2019 CARAFE,
Ouyang et al. ICASSP 2023 Efficient Multi-Scale Attention.
CARAFE defaults: 64 compressed channels, 3x3 encoder, 5x5 reassembly,
shared reassembly kernel across channels (one upsampling group).
EMA here is feature attention, not exponential-moving-average model weights.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .conv import Conv


class SPDConv(nn.Module):
    def __init__(self, c1, c2, k=3):
        super().__init__()
        self.conv = Conv(c1 * 4, c2, k, 1)

    def forward(self, x):
        if x.shape[-2] % 2 or x.shape[-1] % 2:
            raise ValueError('SPDConv requires even spatial dimensions')
        # Keep all four spatial phases, then apply a stride-one convolution.
        phases = [x[..., 0::2, 0::2], x[..., 1::2, 0::2],
                  x[..., 0::2, 1::2], x[..., 1::2, 1::2]]
        return self.conv(torch.cat(phases, dim=1))


class CARAFE(nn.Module):
    def __init__(self, c1, scale_factor=2, compressed_channels=64, kernel_size=5, encoder_kernel=3):
        super().__init__()
        self.scale = int(scale_factor)
        self.kernel_size = int(kernel_size)
        if self.scale < 1 or self.kernel_size % 2 != 1 or encoder_kernel % 2 != 1:
            raise ValueError('CARAFE needs a positive scale and odd kernel sizes')
        self.compress = nn.Conv2d(c1, compressed_channels, 1)
        self.encoder = nn.Conv2d(compressed_channels,
                                 self.kernel_size ** 2 * self.scale ** 2,
                                 encoder_kernel, padding=encoder_kernel // 2)

    def forward(self, x):
        b, c, h, w = x.shape
        k, s = self.kernel_size, self.scale
        # Layout is equivalent to pixel_shuffle then softmax over the k*k neighbors.
        kernels = self.encoder(self.compress(x))
        kernels = kernels.reshape(b, k*k, s, s, h, w).permute(0, 1, 4, 2, 5, 3)
        kernels = kernels.softmax(dim=1)
        patches = F.unfold(x, kernel_size=k, padding=k // 2).reshape(b, c, k*k, h, w)
        # Reassemble at the low-resolution grid; don't materialize upsampled patches.
        y = torch.einsum('bckhw,bkhpwq->bchpwq', patches, kernels)
        return y.reshape(b, c, h*s, w*s)


class EMA(nn.Module):
    def __init__(self, c1, factor=32):
        super().__init__()
        self.groups = int(factor)
        if self.groups < 1 or c1 % self.groups:
            raise ValueError(f'EMA channels={c1} must be divisible by factor={factor}')
        d = c1 // self.groups
        self.axis_mix = nn.Conv2d(d, d, 1)
        self.local_mix = nn.Conv2d(d, d, 3, padding=1)
        self.norm = nn.GroupNorm(d, d)

    def forward(self, x):
        b, c, h, w = x.shape
        grouped = x.reshape(b * self.groups, c // self.groups, h, w)
        vertical = grouped.mean(dim=3, keepdim=True)
        horizontal = grouped.mean(dim=2, keepdim=True).transpose(2, 3)
        vertical, horizontal = self.axis_mix(torch.cat((vertical, horizontal), dim=2)).split((h, w), dim=2)
        gated = self.norm(grouped * vertical.sigmoid() * horizontal.transpose(2, 3).sigmoid())
        local = self.local_mix(grouped)
        query_a = gated.mean((2, 3)).softmax(dim=-1).unsqueeze(1)
        query_b = local.mean((2, 3)).softmax(dim=-1).unsqueeze(1)
        attention = query_a @ local.flatten(2) + query_b @ gated.flatten(2)
        attention = attention.reshape(b * self.groups, 1, h, w).sigmoid()
        return (grouped * attention).reshape(b, c, h, w)
