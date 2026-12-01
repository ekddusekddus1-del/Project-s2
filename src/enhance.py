"""Inference helpers shared by main.py, evaluate.py and validation during training."""
from __future__ import annotations

from pathlib import Path

import torch

from .audio import mag_pha_istft, mag_pha_stft, rms_norm_factor
from .model import Generator, ModelConfig, build_generator


def load_generator(path: str | Path, device: torch.device) -> Generator:
    ckpt = torch.load(str(path), map_location=device, weights_only=True)
    gen = build_generator(ModelConfig.from_dict(ckpt["config"])).to(device)
    gen.load_state_dict(ckpt["generator"])
    gen.eval()
    return gen


def _run(gen: Generator, x: torch.Tensor) -> torch.Tensor:
    """x [B, N] already level-normalised -> enhanced [B, N]."""
    c = gen.cfg
    mag, pha, _ = mag_pha_stft(x, c.n_fft, c.hop, c.win, c.compress)
    mag_g, pha_g, _ = gen(mag, pha)
    return mag_pha_istft(mag_g, pha_g, c.n_fft, c.hop, c.win, c.compress, length=x.shape[-1])


@torch.inference_mode()
def enhance_batch(gen: Generator, noisy: torch.Tensor) -> torch.Tensor:
    """noisy [B, N] (equal lengths) -> enhanced [B, N] at the input level."""
    norm = rms_norm_factor(noisy)
    return _run(gen, noisy * norm) / norm


@torch.inference_mode()
def enhance_waveform(gen: Generator, wave: torch.Tensor, chunk_seconds: float = 4.0,
                     overlap_seconds: float = 0.5, sample_rate: int = 16_000) -> torch.Tensor:
    """Enhance a 1-D waveform of any length. Long inputs are processed in overlapping
    chunks with linear cross-fades (attention cost grows with length squared)."""
    n = wave.numel()
    chunk = int(chunk_seconds * sample_rate)
    overlap = int(overlap_seconds * sample_rate)
    norm = rms_norm_factor(wave[None])
    x = wave * norm[0]
    if n <= chunk + overlap:
        return _run(gen, x[None])[0] / norm[0]

    out = torch.zeros(n, device=wave.device)
    weight = torch.zeros(n, device=wave.device)
    fade = torch.linspace(0, 1, overlap + 2, device=wave.device)[1:-1]
    start, hop = 0, chunk - overlap
    while True:
        s = min(start, n - chunk)
        y = _run(gen, x[None, s:s + chunk])[0]
        w = torch.ones(chunk, device=wave.device)
        if s > 0:
            w[:overlap] = fade
        if s + chunk < n:
            w[-overlap:] = fade.flip(0)
        out[s:s + chunk] += y * w
        weight[s:s + chunk] += w
        if s + chunk >= n:
            break
        start += hop
    return out / weight.clamp_min(1e-8) / norm[0]
