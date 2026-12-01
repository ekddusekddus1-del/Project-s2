"""Build a generalisation test set: validation speakers x noise types never used for training.

The official validation noise overlaps heavily with train noise, so its score overestimates
performance on new data. This set mixes the 164 validation clean files with external noise
from *held-out* noise types (whole DEMAND environments / ESC-50 classes listed below). Those
types must never be used for training or augmentation; training may only use the others.

    python tools/make_unseen_set.py --data <challenge data root> --demand <dir with ENV/ch01.wav>
                                    --esc <ESC-50-master> --out <root>
    python evaluate.py --data <root> --split unseen --weights weights/best.pt

Output layout matches the challenge data (<root>/unseen/{clean,noisy}/*.wav + samples.csv),
16 kHz mono PCM_16, 3 s, SNR drawn from {-5, 0, 5, 10} dB (harder than validation's 0-15).
Sources: DEMAND (Thiemann et al., 2013, CC BY 4.0), ESC-50 (Piczak, 2015, CC BY-NC 3.0).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000
# Held out for evaluation only (one environment per DEMAND group, 12 ESC-50 classes).
HELDOUT_DEMAND = ["DKITCHEN", "NRIVER", "OMEETING", "PCAFETER", "STRAFFIC", "TMETRO"]
HELDOUT_ESC = ["dog", "rain", "crying_baby", "door_wood_knock", "helicopter", "chainsaw",
               "siren", "keyboard_typing", "vacuum_cleaner", "church_bells", "clapping", "engine"]
SNRS = [-5.0, 0.0, 5.0, 10.0]


def active_ratio(x, frame=320):
    """Fraction of 20 ms frames within 30 dB of the loudest frame."""
    n = len(x) // frame
    e = (x[:n * frame].reshape(n, frame) ** 2).mean(1) + 1e-12
    return float(np.mean(10 * np.log10(e / e.max()) > -30))


def best_window(x, n):
    """Start index of the n-sample window with the most energy (hop 50 ms)."""
    if len(x) <= n:
        return 0
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    starts = np.arange(0, len(x) - n + 1, 800)
    return int(starts[np.argmax(c[starts + n] - c[starts])])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="challenge data root (validation/samples.csv)")
    ap.add_argument("--demand", required=True, help="folder with <ENV>/ch01.wav")
    ap.add_argument("--esc", required=True, help="ESC-50-master folder (audio/, meta/esc50.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="unseen")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    root, out = Path(a.data), Path(a.out)

    with open(root / "validation" / "samples.csv", encoding="utf-8-sig") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["segment_id"])

    demand = {e: sf.read(str(Path(a.demand) / e / "ch01.wav"), dtype="float32")[0] for e in HELDOUT_DEMAND}
    with open(Path(a.esc) / "meta" / "esc50.csv", encoding="utf-8") as f:
        esc_meta = [m for m in csv.DictReader(f) if m["category"] in HELDOUT_ESC]
    assert {m["category"] for m in esc_meta} == set(HELDOUT_ESC), "ESC-50 class name mismatch"

    (out / a.split / "clean").mkdir(parents=True, exist_ok=True)
    (out / a.split / "noisy").mkdir(parents=True, exist_ok=True)
    written = []
    for i, r in enumerate(rows):
        clean, sr = sf.read(str(root / r["clean_path"]), dtype="float64")
        assert sr == SR and clean.ndim == 1
        n = len(clean)
        if i % 2 == 0:                                  # DEMAND: random 3 s from a held-out environment
            env = HELDOUT_DEMAND[(i // 2) % len(HELDOUT_DEMAND)]
            src = demand[env]
            s = int(rng.integers(0, len(src) - n))
            noise = src[s:s + n].astype(np.float64)
            cat, coll, code = f"demand_{env.lower()}", "DEMAND", env
        else:                                           # ESC-50: a clip with sustained activity
            cls = HELDOUT_ESC[(i // 2) % len(HELDOUT_ESC)]
            clips = [m for m in esc_meta if m["category"] == cls]
            for _ in range(50):
                m = clips[int(rng.integers(len(clips)))]
                x, esr = sf.read(str(Path(a.esc) / "audio" / m["filename"]), dtype="float64")
                x = resample_poly(x, SR, esr) if esr != SR else x
                s = best_window(x, n)
                seg = x[s:s + n]
                if len(seg) == n and active_ratio(seg) >= 0.4:
                    break
            else:
                raise RuntimeError(f"no active clip found for {cls}")
            noise = seg
            cat, coll, code = f"esc_{cls}", "ESC-50", Path(m["filename"]).stem
        snr = SNRS[int(rng.integers(len(SNRS)))]
        gain = np.sqrt(np.sum(clean ** 2) / (np.sum(noise ** 2) * 10 ** (snr / 10) + 1e-20))
        noisy = clean + gain * noise
        peak = np.max(np.abs(noisy))
        if peak > 0.99:                                 # rescale both so the pair stays consistent
            clean, noisy = clean * 0.99 / peak, noisy * 0.99 / peak

        stem = Path(r["clean_path"]).stem
        cpath, npath = f"{a.split}/clean/{stem}.wav", f"{a.split}/noisy/{stem}_noisy.wav"
        sf.write(str(out / cpath), clean, SR, "PCM_16")
        sf.write(str(out / npath), noisy, SR, "PCM_16")
        written.append({"segment_id": stem, "clean_path": cpath, "noisy_path": npath, "sample_rate_hz": SR,
                        "num_samples": n, "noise_category": cat, "noise_collection": coll, "noise_code": code,
                        "noise_difficulty": "unseen", "target_snr_db": snr, "split": a.split})

    with open(out / a.split / "samples.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(written[0]))
        w.writeheader(); w.writerows(written)
    print(f"{len(written)} pairs -> {out / a.split}")


if __name__ == "__main__":
    main()
