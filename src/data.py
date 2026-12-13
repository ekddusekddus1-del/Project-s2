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
    """External training noise: an .npz of 16 kHz int16 clips (tools/prepare_noise.py; kept as int16
    to save memory, scaled when cropped) or a folder of 16 kHz WAV files (searched recursively)."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as z:
            return [z[k] for k in z.files]
    return [_read_mono(p) for p in sorted(path.rglob("*.wav"))]


class RemixDataset(Dataset):
    """Original pair, or the clean crop remixed with other noise at a random SNR.

    Noise sources for a remix (checked in this order):
      * babble_prob: synthetic babble = sum of 3-7 clean crops of *other* training speakers
      * ext_prob:    a clip from the external noise bank
      * otherwise:   the noise of a different training file (noisy - clean)
    With mix2_prob a second, independently drawn source is added at -10..+5 dB relative level
    (overlapping noise types), before the sum is scaled to the target SNR."""

    def __init__(self, noisy: np.ndarray, clean: np.ndarray, segment: int,
                 remix_prob: float = 0.5, snr_range=(-5.0, 20.0),
                 ext_noise: list[np.ndarray] | list[list[np.ndarray]] | None = None, ext_prob: float = 0.0,
                 mix2_prob: float = 0.0, babble_prob: float = 0.0, speakers: list[str] | None = None):
        self.clean = torch.from_numpy(clean)
        self.noise = torch.from_numpy(noisy - clean)
        self.segment = min(segment, clean.shape[1])
        self.remix_prob = remix_prob
        self.snr_lo, self.snr_hi = snr_range
        # ext_noise: one bank (list of clips) or several banks. Each bank gets the same share of the
        # draws; within a bank, clips are picked in proportion to their duration.
        banks = ext_noise or []
        if banks and isinstance(banks[0], np.ndarray):
            banks = [banks]
        self.ext, weights = [], []
        for bank in banks:
            bank = [x for x in bank if len(x) >= self.segment]
            total = float(sum(len(x) for x in bank))
            self.ext += [torch.from_numpy(x) for x in bank]
            weights += [len(x) / total / len(banks) for x in bank]
        self.ext_prob = ext_prob if self.ext else 0.0
        if self.ext:
            self.ext_weights = torch.tensor(weights, dtype=torch.float64)
        self.mix2_prob = mix2_prob
        self.babble_prob = babble_prob
        self.speakers = speakers if speakers is not None else [str(i) for i in range(len(clean))]
        if babble_prob > 0 and len(set(self.speakers)) < 4:
            raise ValueError("babble needs at least 4 training speakers")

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
            crop = crop.float() / 32768.0 if crop.dtype == torch.int16 else crop
            if crop.pow(2).mean() > 1e-8:
                break
        return crop

    def _babble(self, i: int) -> torch.Tensor:
        """3-7 clean crops from speakers other than item i's, each normalised, random +-3 dB."""
        seg, me = self.segment, self.speakers[i]
        out, n, tries = torch.zeros(seg), int(torch.randint(3, 8, ()).item()), 0
        while n > 0 and tries < 50:
            tries += 1
            k = int(torch.randint(0, len(self), ()).item())
            if self.speakers[k] == me:
                continue
            s = self._crop_start()
            x = self.clean[k, s:s + seg]
            p = x.pow(2).mean()
            if p > 1e-7:
                out += x / p.sqrt() * 10 ** ((torch.rand(()) * 6 - 3) / 20)
                n -= 1
        return out

    def _source(self, i: int) -> torch.Tensor:
        if self.babble_prob and torch.rand(()) < self.babble_prob:
            return self._babble(i)
        if torch.rand(()) < self.ext_prob:
            return self._external_noise()
        k = int(torch.randint(0, len(self), ()).item())
        s2 = self._crop_start()
        return self.noise[k, s2:s2 + self.segment]

    def __getitem__(self, i):
        seg = self.segment
        s = self._crop_start()
        clean = self.clean[i, s:s + seg]
        noise = self.noise[i, s:s + seg]
        if torch.rand(()) < self.remix_prob:
            other = self._source(i)
            if self.mix2_prob and torch.rand(()) < self.mix2_prob:
                second = self._source(i)
                p1, p2 = other.pow(2).mean(), second.pow(2).mean()
                if p1 > 1e-10 and p2 > 1e-10:
                    rel_db = torch.rand(()) * 15 - 10                # second source at -10..+5 dB
                    other = other / p1.sqrt() + second / p2.sqrt() * 10 ** (rel_db / 20)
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
