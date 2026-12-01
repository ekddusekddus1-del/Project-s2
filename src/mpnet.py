"""MP-SENet with TS-Transformer blocks, ported from the official implementation so that
its published pretrained weights (best_ckpt/g_best_dns, g_best_vb) load unchanged.

Source: https://github.com/yxlu-0102/MP-SENet (MIT License, Copyright (c) 2023 Yexin Lu)
Paper:  Lu, Ai & Ling, "MP-SENet", Interspeech 2023; "Explicit estimation of magnitude and
        phase spectra in parallel for high-quality speech enhancement", arXiv:2308.08926.

Note on the attention axes. The official code feeds [B*F, T, C] into batch_first=False
MultiheadAttention/GRU, so with batch size 1 its "time_transformer" actually runs along
frequency (one sequence per frame) and its "freq_transformer" along time (one sequence per
bin); with batch size > 1 the sequences of different items get concatenated. The pretrained
weights were evaluated at batch size 1, so this port implements exactly that behaviour, but
per item (batch-independent). Parameter names are kept identical to the official checkpoint.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .model import LearnableSigmoid2d, SPConvTranspose2d


class _DenseBlock(nn.Module):
    """Dense convs with causal-style time padding (official layout, kernel (2, 3))."""

    def __init__(self, c: int, kernel=(2, 3), depth: int = 4):
        super().__init__()
        self.dense_block = nn.ModuleList()
        for i in range(depth):
            dil = 2 ** i
            self.dense_block.append(nn.Sequential(
                nn.ConstantPad2d((1, 1, dil, 0), 0.0),
                nn.Conv2d(c * (i + 1), c, kernel, dilation=(dil, 1)),
                nn.InstanceNorm2d(c, affine=True),
                nn.PReLU(c),
            ))

    def forward(self, x):
        skip = x
        for layer in self.dense_block:
            x = layer(skip)
            skip = torch.cat([x, skip], dim=1)
        return x


class _DenseEncoder(nn.Module):
    def __init__(self, c: int, cin: int = 2):
        super().__init__()
        self.dense_conv_1 = nn.Sequential(nn.Conv2d(cin, c, (1, 1)), nn.InstanceNorm2d(c, affine=True), nn.PReLU(c))
        self.dense_block = _DenseBlock(c)
        self.dense_conv_2 = nn.Sequential(nn.Conv2d(c, c, (1, 3), (1, 2), padding=(0, 1)),
                                          nn.InstanceNorm2d(c, affine=True), nn.PReLU(c))

    def forward(self, x):
        return self.dense_conv_2(self.dense_block(self.dense_conv_1(x)))


class _MaskDecoder(nn.Module):
    def __init__(self, c: int, freq: int, beta: float):
        super().__init__()
        self.dense_block = _DenseBlock(c)
        self.mask_conv = nn.Sequential(
            SPConvTranspose2d(c, c, (1, 3), 2),
            nn.InstanceNorm2d(c, affine=True),
            nn.PReLU(c),
            nn.Conv2d(c, 1, (1, 2)),
        )
        self.lsigmoid = LearnableSigmoid2d(freq, beta)

    def forward(self, x):
        x = self.mask_conv(self.dense_block(x))
        return self.lsigmoid(x.permute(0, 3, 2, 1).squeeze(-1).float())     # [B, F, T]


class _PhaseDecoder(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.dense_block = _DenseBlock(c)
        self.phase_conv = nn.Sequential(SPConvTranspose2d(c, c, (1, 3), 2),
                                        nn.InstanceNorm2d(c, affine=True), nn.PReLU(c))
        self.phase_conv_r = nn.Conv2d(c, 1, (1, 2))
        self.phase_conv_i = nn.Conv2d(c, 1, (1, 2))

    def forward(self, x):
        x = self.phase_conv(self.dense_block(x))
        pha = torch.atan2(self.phase_conv_i(x).float(), self.phase_conv_r(x).float())
        return pha.permute(0, 3, 2, 1).squeeze(-1)                          # [B, F, T]


class _FFN(nn.Module):
    def __init__(self, d: int, dropout: float):
        super().__init__()
        self.gru = nn.GRU(d, d * 2, 1, bidirectional=True, batch_first=True)
        self.linear = nn.Linear(d * 4, d)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                                                   # [N, L, D]
        x, _ = self.gru(x)
        return self.linear(self.dropout(F.leaky_relu(x)))


class _TransformerBlock(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attention = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = _FFN(d, dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d)

    def forward(self, x):                                                   # [N, L, D]
        xt = self.norm1(x)
        xt, _ = self.attention(xt, xt, xt, need_weights=False)
        x = x + self.dropout1(xt)
        x = x + self.dropout2(self.ffn(self.norm2(x)))
        return self.norm3(x)


class _TSTransformerBlock(nn.Module):
    def __init__(self, c: int, heads: int, dropout: float):
        super().__init__()
        self.time_transformer = _TransformerBlock(c, heads, dropout)       # runs along frequency (see note)
        self.freq_transformer = _TransformerBlock(c, heads, dropout)       # runs along time

    def forward(self, x):                                                   # [B, C, T, F]
        b, c, t, f = x.shape
        x = x.permute(0, 2, 3, 1).reshape(b * t, f, c)
        x = self.time_transformer(x) + x
        x = x.view(b, t, f, c).permute(0, 2, 1, 3).reshape(b * f, t, c)
        x = self.freq_transformer(x) + x
        return x.view(b, f, t, c).permute(0, 3, 2, 1)


class MPNet(nn.Module):
    """Same interface as model.Generator: forward(mag, pha) [B, F, T] -> (mag, pha, complex)."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c = cfg.channels
        self.dense_encoder = _DenseEncoder(c)
        self.TSTransformer = nn.ModuleList(_TSTransformerBlock(c, cfg.heads, cfg.dropout)
                                           for _ in range(cfg.num_blocks))
        self.mask_decoder = _MaskDecoder(c, cfg.n_fft // 2 + 1, cfg.mask_beta)
        self.phase_decoder = _PhaseDecoder(c)

    def forward(self, mag: torch.Tensor, pha: torch.Tensor):
        x = torch.stack((mag, pha), dim=-1).permute(0, 3, 2, 1)            # [B, 2, T, F]
        x = self.dense_encoder(x)
        for block in self.TSTransformer:
            x = block(x)
        mag_g = mag * self.mask_decoder(x)
        pha_g = self.phase_decoder(x)
        com_g = torch.stack((mag_g * torch.cos(pha_g), mag_g * torch.sin(pha_g)), dim=-1)
        return mag_g, pha_g, com_g
