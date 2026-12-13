"""Submission entry point: denoise every WAV in an input folder.

    python main.py                                  # ./input -> ./output, 4-model ensemble
    python main.py --input IN --output OUT [--device cpu|cuda] [--threads N]
    python main.py --ensemble ours=1                # our fine-tuned MP-SENet only (fast)

Default = weighted waveform average of our fine-tuned MP-SENet (0.2), the pretrained TF-Locoformer (0.3),
our fine-tuned TF-Locoformer (0.4) and MossFormer2_SE_48K (0.1); ZipEnhancer and MossFormerGAN_SE_16K
are optional members. See src/ensemble.py and README.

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
from src.ensemble import DEFAULT_WEIGHTS, MEMBERS, Ensemble, parse_weights

ROOT = Path(__file__).resolve().parent
FLOAT_SUBTYPES = {"FLOAT", "DOUBLE"}
PCM_SUBTYPES = {"PCM_16", "PCM_24", "PCM_32", "PCM_U8", "PCM_S8"}


def enhance_channel(ens: Ensemble, x: np.ndarray, sr: int) -> np.ndarray:
    n = len(x)
    if sr != SAMPLE_RATE:  # the challenge data are 16 kHz; other rates are resampled and restored
        g = gcd(sr, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, sr // g)
    y = ens(np.ascontiguousarray(x, dtype=np.float64))
    if sr != SAMPLE_RATE:
        y = resample_poly(y, sr // g, SAMPLE_RATE // g)
    y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    return np.nan_to_num(y)


def process_file(ens: Ensemble, src: Path, dst: Path) -> None:
    info = sf.info(str(src))
    x, sr = sf.read(str(src), dtype="float64", always_2d=True)       # (n, channels)
    x = np.nan_to_num(x)
    y = np.stack([enhance_channel(ens, x[:, ch], sr) for ch in range(x.shape[1])], axis=1)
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
    ap.add_argument("--weights", default=str(ROOT / "weights" / "best.pt"), help="our MP-SENet checkpoint")
    ap.add_argument("--tl-weights", default=str(ROOT / "weights" / "pretrained_tflocoformer.pt"),
                    help="pretrained TF-Locoformer checkpoint (member tl)")
    ap.add_argument("--tlft-weights", default=str(ROOT / "weights" / "tflocoformer_ft.pt"),
                    help="fine-tuned TF-Locoformer checkpoint (member tlft)")
    ap.add_argument("--ensemble", default=",".join(f"{k}={v}" for k, v in DEFAULT_WEIGHTS.items()),
                    help=f"member=weight list (members: {', '.join(MEMBERS)}); weights are normalised")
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
    weights = parse_weights(a.ensemble)
    ens = Ensemble(weights, ROOT / "weights", device, threads=a.threads, ours_ckpt=Path(a.weights),
                   tl_ckpt=Path(a.tl_weights), tlft_ckpt=Path(a.tlft_weights))
    print(f"ensemble {weights} on {device} | {len(files)} files", flush=True)

    t0 = time.perf_counter()
    failed = 0
    for i, src in enumerate(files, 1):
        dst = out_dir / src.relative_to(in_dir)
        try:
            process_file(ens, src, dst)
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
