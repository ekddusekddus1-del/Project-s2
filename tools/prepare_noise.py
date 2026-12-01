"""Pack external training noise into one .npz (16 kHz int16 clips) for train.py --ext-noise.

Uses every DEMAND environment and ESC-50 class EXCEPT the ones held out for the unseen
evaluation set (HELDOUT_* in make_unseen_set.py), so the unseen score stays a fair estimate.

    python tools/prepare_noise.py --demand <dir with ENV/ch01.wav> --esc <ESC-50-master> --out train_noise.npz

Sources: DEMAND (Thiemann et al., 2013, CC BY 4.0, channel 1 of each environment),
         ESC-50 (Piczak, 2015, CC BY-NC 3.0, 5 s clips resampled 44.1 -> 16 kHz).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_unseen_set import HELDOUT_DEMAND, HELDOUT_ESC, SR  # noqa: E402


def to_int16(x: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(x))
    if peak > 0.999:
        x = x * (0.999 / peak)
    return np.round(x * 32767).astype(np.int16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demand", required=True)
    ap.add_argument("--esc", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    clips, seconds = {}, {"DEMAND": 0.0, "ESC-50": 0.0}
    for wav in sorted(Path(a.demand).glob("*/ch01.wav")):
        env = wav.parent.name
        if env in HELDOUT_DEMAND:
            continue
        x, sr = sf.read(str(wav), dtype="float64")
        assert sr == SR, wav
        clips[f"demand_{env}"] = to_int16(x)
        seconds["DEMAND"] += len(x) / SR

    with open(Path(a.esc) / "meta" / "esc50.csv", encoding="utf-8") as f:
        meta = [m for m in csv.DictReader(f) if m["category"] not in HELDOUT_ESC]
    for m in meta:
        x, sr = sf.read(str(Path(a.esc) / "audio" / m["filename"]), dtype="float64")
        x = resample_poly(x, SR, sr) if sr != SR else x
        if np.max(np.abs(x)) < 1e-4:                       # skip (near-)silent clips
            continue
        clips[f"esc_{m['category']}_{Path(m['filename']).stem}"] = to_int16(x)
        seconds["ESC-50"] += len(x) / SR

    np.savez(a.out, **clips)
    envs = sorted(k[7:] for k in clips if k.startswith("demand_"))
    classes = sorted({m["category"] for m in meta})
    print(f"{len(clips)} clips -> {a.out}")
    print(f"  DEMAND {len(envs)} environments, {seconds['DEMAND'] / 60:.1f} min: {', '.join(envs)}")
    print(f"  ESC-50 {len(classes)} classes, {seconds['ESC-50'] / 60:.1f} min")
    assert not set(envs) & set(HELDOUT_DEMAND) and not set(classes) & set(HELDOUT_ESC)


if __name__ == "__main__":
    main()
