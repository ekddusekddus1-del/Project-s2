"""Submission entry point: denoise every WAV in an input folder with the trained model.

    python main.py                                  # ./input -> ./output, weights/best.pt
    python main.py --input IN --output OUT [--weights PATH] [--device cpu|cuda]

Each output WAV keeps the input's file name (and relative sub-path), sample rate,
channel count, sample count and sample format. Only the noisy input is used.
Runs on CPU when no GPU is available; nothing is downloaded at inference time.
"""
from __future__ import annotations

import argparse
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from src.audio import SAMPLE_RATE
from src.enhance import enhance_waveform, load_generator

ROOT = Path(__file__).resolve().parent
FLOAT_SUBTYPES = {"FLOAT", "DOUBLE"}
PCM_SUBTYPES = {"PCM_16", "PCM_24", "PCM_32", "PCM_U8", "PCM_S8"}


def enhance_channel(gen, x: np.ndarray, sr: int, device) -> np.ndarray:
    n = len(x)
    if sr != SAMPLE_RATE:  # the challenge data are 16 kHz; other rates are resampled and restored
        g = gcd(sr, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, sr // g)
    y = enhance_waveform(gen, torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device))
    y = y.cpu().numpy().astype(np.float64)
    if sr != SAMPLE_RATE:
        y = resample_poly(y, sr // g, SAMPLE_RATE // g)
    y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    return np.nan_to_num(y)


def process_file(gen, src: Path, dst: Path, device) -> None:
    info = sf.info(str(src))
    x, sr = sf.read(str(src), dtype="float64", always_2d=True)       # (n, channels)
    x = np.nan_to_num(x)
    y = np.stack([enhance_channel(gen, x[:, ch], sr, device) for ch in range(x.shape[1])], axis=1)
    subtype = info.subtype if info.subtype in FLOAT_SUBTYPES | PCM_SUBTYPES else "PCM_16"
    if subtype not in FLOAT_SUBTYPES:
        y = np.clip(y, -1.0, 1.0)
    if y.shape != x.shape:
        raise RuntimeError(f"shape mismatch for {src}: {x.shape} -> {y.shape}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), y[:, 0] if info.channels == 1 else y, sr, subtype=subtype, format="WAV")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Deep-learning speech denoiser (inference)")
    ap.add_argument("--input", default="input", help="input folder (default: ./input)")
    ap.add_argument("--output", default="output", help="output folder (default: ./output)")
    ap.add_argument("--weights", default=str(ROOT / "weights" / "best.pt"), help="model checkpoint")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for PyTorch")
    a = ap.parse_args(argv)

    in_dir, out_dir = Path(a.input), Path(a.output)
    if not in_dir.is_dir():
        print(f"input folder not found: {in_dir.resolve()}", file=sys.stderr)
        return 1
    files = sorted(p for p in in_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".wav")
    if not files:
        print(f"no WAV files in {in_dir.resolve()}", file=sys.stderr)
        return 1
    if a.threads:
        torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    gen = load_generator(a.weights, device)
    print(f"model {a.weights} on {device} | {len(files)} files", flush=True)

    t0 = time.perf_counter()
    failed = 0
    for i, src in enumerate(files, 1):
        dst = out_dir / src.relative_to(in_dir)
        try:
            process_file(gen, src, dst, device)
        except Exception as e:  # keep going; report at the end
            failed += 1
            print(f"[{i}/{len(files)}] FAILED {src}: {e}", file=sys.stderr)
            continue
        if i % 50 == 0 or i == len(files):
            print(f"[{i}/{len(files)}] {time.perf_counter() - t0:.1f}s", flush=True)
    print(f"done: {len(files) - failed}/{len(files)} files -> {out_dir.resolve()}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
