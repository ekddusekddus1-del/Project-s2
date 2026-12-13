"""Magnitude-phase parallel speech enhancement network with time-frequency conformers.

Architecture follows MP-SENet (Lu, Ai & Ling, Interspeech 2023) / CMGAN (Cao et al., 2022):
    [compressed magnitude, phase]  -> DenseEncoder (freq /2)
    -> N x TS-Conformer (time attention, then frequency attention)
    -> MaskDecoder  (bounded magnitude mask)  and  PhaseDecoder (parallel phase estimation)
The metric discriminator predicts normalised PESQ (MetricGAN, Fu et al., 2019).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import spectral_norm


@dataclass
class ModelConfig:
    n_fft: int = 400          # 25 ms
    hop: int = 100            # 6.25 ms
    win: int = 400
    compress: float = 0.3     # magnitude compression exponent
    channels: int = 64
    num_blocks: int = 4       # TS-Conformer blocks
    heads: int = 4
    conv_kernel: int = 31
    dropout: float = 0.1
    mask_beta: float = 2.0    # mask upper bound (LearnableSigmoid beta)
    arch: str = "conformer"   # "conformer" (Generator), "mpnet" (src/mpnet.py), "zipenhancer", "tflocoformer"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**{**cls().to_dict(), **d})    # checkpoints older than a field get its default


# ----------------------------------------------------------------------------- building blocks
class LearnableSigmoid1d(nn.Module):
    def __init__(self, features: int, beta: float = 1.0):
        super().__init__()
        self.beta = beta
        self.slope = nn.Parameter(torch.ones(features))

    def forward(self, x):
        return self.beta * torch.sigmoid(self.slope * x)


class LearnableSigmoid2d(nn.Module):
    """Per-frequency slope; input [B, F, T]."""

    def __init__(self, features: int, beta: float = 2.0):
        super().__init__()
        self.beta = beta
        self.slope = nn.Parameter(torch.ones(features, 1))

    def forward(self, x):
        return self.beta * torch.sigmoid(self.slope * x)


class SPConvTranspose2d(nn.Module):
    """Sub-pixel convolution that upsamples the frequency axis by r."""

    def __init__(self, cin: int, cout: int, kernel, r: int = 2):
        super().__init__()
        self.pad = nn.ConstantPad2d((1, 1, 0, 0), 0.0)
        self.r, self.cout = r, cout
        self.conv = nn.Conv2d(cin, cout * r, kernel)

    def forward(self, x):
        x = self.conv(self.pad(x))                       # [B, C*r, T, F]
        b, _, t, f = x.shape
        x = x.view(b, self.r, self.cout, t, f).permute(0, 2, 3, 4, 1)
        return x.reshape(b, self.cout, t, f * self.r)


class DenseBlock(nn.Module):
    """Densely connected 2D convs with time dilation 1, 2, 4, 8."""

    def __init__(self, c: int, kernel=(3, 3), depth: int = 4):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(depth):
            dil = 2 ** i
            pad = ((kernel[0] - 1) * dil // 2, (kernel[1] - 1) // 2)
            self.layers.append(nn.Sequential(
                nn.Conv2d(c * (i + 1), c, kernel, dilation=(dil, 1), padding=pad),
                nn.InstanceNorm2d(c, affine=True),
                nn.PReLU(c),
            ))

    def forward(self, x):
        skip = x
        for layer in self.layers:
            x = layer(skip)
            skip = torch.cat([x, skip], dim=1)
        return x


class DenseEncoder(nn.Module):
    def __init__(self, c: int, cin: int = 2):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(cin, c, (1, 1)), nn.InstanceNorm2d(c, affine=True), nn.PReLU(c))
        self.dense = DenseBlock(c)
        self.conv2 = nn.Sequential(nn.Conv2d(c, c, (1, 3), (1, 2), padding=(0, 1)),
                                   nn.InstanceNorm2d(c, affine=True), nn.PReLU(c))

    def forward(self, x):                                # [B, 2, T, F] -> [B, C, T, F/2]
        return self.conv2(self.dense(self.conv1(x)))


class MaskDecoder(nn.Module):
    def __init__(self, c: int, freq: int, beta: float):
        super().__init__()
        self.dense = DenseBlock(c)
        self.conv = nn.Sequential(
            SPConvTranspose2d(c, c, (1, 3), 2),
            nn.Conv2d(c, 1, (1, 2)),
            nn.InstanceNorm2d(1, affine=True),
            nn.PReLU(1),
            nn.Conv2d(1, 1, (1, 1)),
        )
        self.lsigmoid = LearnableSigmoid2d(freq, beta)

    def forward(self, x):
        x = self.conv(self.dense(x))                     # [B, 1, T, F]
        x = x.permute(0, 3, 2, 1).squeeze(-1)            # [B, F, T]
        return self.lsigmoid(x.float())


class PhaseDecoder(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.dense = DenseBlock(c)
        self.up = nn.Sequential(SPConvTranspose2d(c, c, (1, 3), 2), nn.InstanceNorm2d(c, affine=True), nn.PReLU(c))
        self.conv_r = nn.Conv2d(c, 1, (1, 2))
        self.conv_i = nn.Conv2d(c, 1, (1, 2))

    def forward(self, x):
        x = self.up(self.dense(x))
        r, i = self.conv_r(x).float(), self.conv_i(x).float()
        pha = torch.atan2(i, r)                          # [B, 1, T, F]
        return pha.permute(0, 3, 2, 1).squeeze(-1)       # [B, F, T]


# ----------------------------------------------------------------------------- conformer
class FeedForward(nn.Module):
    def __init__(self, dim: int, dropout: float, mult: int = 4):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * mult), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(dim * mult, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class SelfAttention(nn.Module):
    """Multi-head self-attention via scaled_dot_product_attention (memory-efficient kernels)."""

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.attn_dropout = dropout
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                                # [B, L, D]
        b, l, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, l, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_dropout if self.training else 0.0)
        y = y.transpose(1, 2).reshape(b, l, d)
        return self.drop(self.out(y))


class ConvModule(nn.Module):
    def __init__(self, dim: int, kernel: int, dropout: float, expansion: int = 2):
        super().__init__()
        inner = dim * expansion
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Conv1d(dim, inner * 2, 1),
            nn.GLU(dim=1),
            nn.Conv1d(inner, inner, kernel, padding=kernel // 2, groups=inner),
            nn.BatchNorm1d(inner),
            nn.SiLU(),
            nn.Conv1d(inner, dim, 1),
            nn.Dropout(dropout),
        )

    def forward(self, x):                                # [B, L, D]
        return self.net(self.norm(x).transpose(1, 2)).transpose(1, 2)


class ConformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, kernel: int, dropout: float):
        super().__init__()
        self.ff1 = FeedForward(dim, dropout)
        self.attn = SelfAttention(dim, heads, dropout)
        self.conv = ConvModule(dim, kernel, dropout)
        self.ff2 = FeedForward(dim, dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = x + 0.5 * self.ff1(x)
        x = x + self.attn(x)
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(x)
        return self.norm(x)


class TSConformerBlock(nn.Module):
    def __init__(self, c: int, heads: int, kernel: int, dropout: float):
        super().__init__()
        self.time = ConformerBlock(c, heads, kernel, dropout)
        self.freq = ConformerBlock(c, heads, kernel, dropout)

    def forward(self, x):                                # [B, C, T, F]
        b, c, t, f = x.shape
        x = x.permute(0, 3, 2, 1).reshape(b * f, t, c)
        x = self.time(x) + x
        x = x.view(b, f, t, c).permute(0, 2, 1, 3).reshape(b * t, f, c)
        x = self.freq(x) + x
        return x.view(b, t, f, c).permute(0, 3, 1, 2)


# ----------------------------------------------------------------------------- networks
class Generator(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        freq = cfg.n_fft // 2 + 1
        self.encoder = DenseEncoder(cfg.channels)
        self.blocks = nn.ModuleList(TSConformerBlock(cfg.channels, cfg.heads, cfg.conv_kernel, cfg.dropout)
                                    for _ in range(cfg.num_blocks))
        self.mask_decoder = MaskDecoder(cfg.channels, freq, cfg.mask_beta)
        self.phase_decoder = PhaseDecoder(cfg.channels)

    def forward(self, mag: torch.Tensor, pha: torch.Tensor):
        """mag, pha: [B, F, T] (compressed magnitude, noisy phase) -> enhanced mag, pha, complex."""
        x = torch.stack((mag, pha), dim=1).permute(0, 1, 3, 2)   # [B, 2, T, F]
        x = self.encoder(x)
        for block in self.blocks:
            x = block(x)
        mag_g = mag * self.mask_decoder(x)
        pha_g = self.phase_decoder(x)
        com_g = torch.stack((mag_g * torch.cos(pha_g), mag_g * torch.sin(pha_g)), dim=-1)
        return mag_g, pha_g, com_g


class MetricDiscriminator(nn.Module):
    """Predicts normalised PESQ of (clean, estimate) compressed magnitudes."""

    def __init__(self, dim: int = 16):
        super().__init__()
        def block(cin, cout):
            return [spectral_norm(nn.Conv2d(cin, cout, (4, 4), (2, 2), (1, 1), bias=False)),
                    nn.InstanceNorm2d(cout, affine=True), nn.PReLU(cout)]
        self.layers = nn.Sequential(
            *block(2, dim), *block(dim, dim * 2), *block(dim * 2, dim * 4), *block(dim * 4, dim * 8),
            nn.AdaptiveMaxPool2d(1), nn.Flatten(),
            spectral_norm(nn.Linear(dim * 8, dim * 4)), nn.Dropout(0.3), nn.PReLU(dim * 4),
            spectral_norm(nn.Linear(dim * 4, 1)), LearnableSigmoid1d(1),
        )

    def forward(self, x, y):                             # [B, F, T] each -> [B]
        return self.layers(torch.stack((x, y), dim=1)).flatten()


def build_generator(cfg: ModelConfig) -> nn.Module:
    if cfg.arch == "mpnet":
        from .mpnet import MPNet
        return MPNet(cfg)
    if cfg.arch == "conformer":
        return Generator(cfg)
    if cfg.arch == "zipenhancer":
        from .zipenhancer.model import ZipEnhancer
        gen = ZipEnhancer()
        gen.cfg = cfg                       # STFT settings for src/enhance.py (400/100/400, compress 0.3)
        return gen
    if cfg.arch == "tflocoformer":
        from .tflocoformer.model import TFLocoformer
        return TFLocoformer(cfg)            # STFT conversion inside (src/tflocoformer/model.py)
    raise ValueError(f"unknown arch {cfg.arch!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
