"""Dataset loading and on-the-fly noise remixing augmentation.

The challenge data are additive mixtures (noisy = clean + noise), so the noise of every
training pair can be recovered exactly as noisy - clean. During training, each item is
either the original pair or a new mixture of a random clean crop with the noise of a
different file at a random SNR, which greatly increases the variety of training pairs.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from .audio import SAMPLE_RATE


def read_manifest(root: Path, split: str) -> list[dict]:
    with open(root / split / "samples.csv", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _read_mono(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz: {path} ({sr} Hz)")
    return x[:, 0]


def load_split(root: Path, split: str, limit: int | None = None):
    """Returns (manifest rows, noisy [N, L], clean [N, L]) as float32 arrays."""
    rows = read_manifest(root, split)
    if limit:
        rows = rows[:limit]
    noisy = [_read_mono(root / r["noisy_path"]) for r in rows]
    clean = [_read_mono(root / r["clean_path"]) for r in rows]
    length = min(min(len(x) for x in noisy), min(len(x) for x in clean))
    if any(len(x) != length for x in noisy + clean):
        print(f"[{split}] warning: unequal lengths, cropping all to {length} samples")
    return rows, np.stack([x[:length] for x in noisy]), np.stack([x[:length] for x in clean])


def load_noise_bank(path: str | Path) -> list[np.ndarray]:
    """External training noise: an .npz of 16 kHz int16 clips (tools/prepare_noise.py)
    or a folder of 16 kHz WAV files (searched recursively)."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as z:
            return [z[k].astype(np.float32) / 32768.0 for k in z.files]
    return [_read_mono(p) for p in sorted(path.rglob("*.wav"))]


class RemixDataset(Dataset):
    """Original pair, or the clean crop remixed with other noise at a random SNR.

    The other noise comes from a different training file (noisy - clean) or, with probability
    ext_prob, from the external noise bank."""

    def __init__(self, noisy: np.ndarray, clean: np.ndarray, segment: int,
                 remix_prob: float = 0.5, snr_range=(-5.0, 20.0),
                 ext_noise: list[np.ndarray] | None = None, ext_prob: float = 0.0):
        self.clean = torch.from_numpy(clean)
        self.noise = torch.from_numpy(noisy - clean)
        self.segment = min(segment, clean.shape[1])
        self.remix_prob = remix_prob
        self.snr_lo, self.snr_hi = snr_range
        self.ext = [torch.from_numpy(x) for x in (ext_noise or []) if len(x) >= self.segment]
        self.ext_prob = ext_prob if self.ext else 0.0
        if self.ext:
            lengths = torch.tensor([len(x) for x in self.ext], dtype=torch.float64)
            self.ext_weights = lengths / lengths.sum()      # pick clips in proportion to duration

    def __len__(self):
        return self.clean.shape[0]

    def _crop_start(self) -> int:
        return int(torch.randint(0, self.clean.shape[1] - self.segment + 1, ()).item())

    def _external_noise(self) -> torch.Tensor:
        seg = self.segment
        for _ in range(5):                                   # skip silent crops (padded clips)
            x = self.ext[int(torch.multinomial(self.ext_weights, 1).item())]
            s = int(torch.randint(0, len(x) - seg + 1, ()).item())
            crop = x[s:s + seg]
            if crop.pow(2).mean() > 1e-8:
                break
        return crop

    def __getitem__(self, i):
        seg = self.segment
        s = self._crop_start()
        clean = self.clean[i, s:s + seg]
        noise = self.noise[i, s:s + seg]
        if torch.rand(()) < self.remix_prob:
            if torch.rand(()) < self.ext_prob:
                other = self._external_noise()
            else:
                k = int(torch.randint(0, len(self), ()).item())
                s2 = self._crop_start()
                other = self.noise[k, s2:s2 + seg]
            clean_power = clean.pow(2).mean()
            noise_power = other.pow(2).mean()
            if clean_power > 1e-7 and noise_power > 1e-10:
                snr = self.snr_lo + (self.snr_hi - self.snr_lo) * torch.rand(())
                noise = other * torch.sqrt(clean_power / (noise_power * 10 ** (snr / 10)))
        return clean + noise, clean


class PairDataset(Dataset):
    def __init__(self, noisy: np.ndarray, clean: np.ndarray):
        self.noisy = torch.from_numpy(noisy)
        self.clean = torch.from_numpy(clean)

    def __len__(self):
        return self.noisy.shape[0]

    def __getitem__(self, i):
        return self.noisy[i], self.clean[i]
