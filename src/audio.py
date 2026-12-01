"""STFT helpers: compressed magnitude + phase representation (MP-SENet style)."""
from __future__ import annotations

import torch

SAMPLE_RATE = 16_000


def _window(win_size: int, device) -> torch.Tensor:
    return torch.hann_window(win_size, device=device)


def mag_pha_stft(y: torch.Tensor, n_fft: int, hop: int, win: int, compress: float):
    """y [B, N] -> compressed magnitude [B, F, T], phase [B, F, T], compressed complex [B, F, T, 2]."""
    spec = torch.stft(y, n_fft, hop_length=hop, win_length=win, window=_window(win, y.device),
                      center=True, pad_mode="reflect", normalized=False, return_complex=True)
    spec = torch.view_as_real(spec)
    real, imag = spec[..., 0], spec[..., 1]
    mag = torch.sqrt(real ** 2 + imag ** 2 + 1e-9)
    pha = torch.atan2(imag + 1e-10, real + 1e-5)
    mag = mag ** compress
    com = torch.stack((mag * torch.cos(pha), mag * torch.sin(pha)), dim=-1)
    return mag, pha, com


def mag_pha_istft(mag: torch.Tensor, pha: torch.Tensor, n_fft: int, hop: int, win: int,
                  compress: float, length: int) -> torch.Tensor:
    """Inverse of mag_pha_stft. Returns waveform [B, length]."""
    mag = mag.clamp_min(0) ** (1.0 / compress)
    spec = torch.complex(mag * torch.cos(pha), mag * torch.sin(pha))
    return torch.istft(spec, n_fft, hop_length=hop, win_length=win, window=_window(win, mag.device),
                       center=True, length=length)


def rms_norm_factor(noisy: torch.Tensor) -> torch.Tensor:
    """Per-utterance scale so that the noisy input has unit RMS. noisy [B, N] -> [B, 1]."""
    return torch.sqrt(noisy.shape[-1] / (noisy.pow(2).sum(-1, keepdim=True) + 1e-8))
