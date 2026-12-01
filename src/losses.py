"""Losses for magnitude-phase training (MP-SENet)."""
from __future__ import annotations

import math

import torch


def anti_wrapping(x: torch.Tensor) -> torch.Tensor:
    return torch.abs(x - torch.round(x / (2 * math.pi)) * 2 * math.pi)


def phase_losses(pha_r: torch.Tensor, pha_g: torch.Tensor):
    """Instantaneous phase, group delay (freq. derivative), instantaneous angular frequency (time derivative).
    pha_*: [B, F, T]."""
    ip = anti_wrapping(pha_r - pha_g).mean()
    gd = anti_wrapping(torch.diff(pha_r, dim=1) - torch.diff(pha_g, dim=1)).mean()
    iaf = anti_wrapping(torch.diff(pha_r, dim=2) - torch.diff(pha_g, dim=2)).mean()
    return ip, gd, iaf
