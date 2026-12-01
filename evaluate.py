"""Development-only evaluation: PESQ-WB and SNR on the validation (or train) split.

    python evaluate.py --data DATA                         # enhance with weights/best.pt and score
    python evaluate.py --data DATA --pred output_val       # score WAVs already written by main.py
    python evaluate.py --data DATA --noisy                 # score the unprocessed noisy input

Writes <out>/per_file.csv, <out>/by_noise.csv and <out>/summary.json (default out: results/validation).
Clean references are used only here, never at inference time.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from src.data import read_manifest
from src.enhance import enhance_waveform, load_generator

ROOT = Path(__file__).resolve().parent


def _score(args):
    from pesq import pesq
    clean, est = args
    try:
        p = float(pesq(16000, clean, est, "wb"))
    except Exception:
        p = float("nan")
    snr = float(10 * np.log10(np.sum(clean ** 2) / max(np.sum((clean - est) ** 2), 1e-20)))
    return p, snr


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder containing train/ and validation/")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--weights", default=str(ROOT / "weights" / "best.pt"))
    ap.add_argument("--pred", default=None, help="folder of enhanced WAVs named like the noisy files")
    ap.add_argument("--noisy", action="store_true", help="score the noisy input itself")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)

    root = Path(a.data)
    rows = read_manifest(root, a.split)
    out = Path(a.out) if a.out else ROOT / "results" / a.split
    gen = None
    if not a.pred and not a.noisy:
        device = torch.device(a.device)
        gen = load_generator(a.weights, device)

    pairs = []
    for i, r in enumerate(rows, 1):
        clean, _ = sf.read(str(root / r["clean_path"]), dtype="float64")
        if a.pred:
            est, _ = sf.read(str(Path(a.pred) / Path(r["noisy_path"]).name), dtype="float64")
        else:
            noisy, _ = sf.read(str(root / r["noisy_path"]), dtype="float32")
            if a.noisy:
                est = noisy.astype(np.float64)
            else:
                wave = torch.from_numpy(noisy).to(device)
                est = enhance_waveform(gen, wave).cpu().numpy().astype(np.float64)
                # same quantisation as the PCM_16 WAVs written by main.py
                est = np.round(np.clip(est, -1, 1) * 32767) / 32767
        if len(est) != len(clean):
            raise RuntimeError(f"length mismatch: {r['segment_id']} {len(est)} vs {len(clean)}")
        pairs.append((clean, est))
        if i % 50 == 0:
            print(f"  enhanced {i}/{len(rows)}", flush=True)

    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        scores = list(pool.map(_score, pairs, chunksize=8))

    out.mkdir(parents=True, exist_ok=True)
    per_file = [{"segment_id": r["segment_id"], "noise_category": r["noise_category"],
                 "target_snr_db": r["target_snr_db"], "pesq_wb": p, "snr_db": s}
                for r, (p, s) in zip(rows, scores)]
    with open(out / "per_file.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_file[0]))
        w.writeheader(); w.writerows(per_file)

    groups = defaultdict(list)
    for row in per_file:
        groups[row["noise_category"]].append(row)
    by_noise = sorted(({"noise_category": k, "files": len(v),
                        "pesq_wb": float(np.nanmean([x["pesq_wb"] for x in v])),
                        "snr_db": float(np.mean([x["snr_db"] for x in v]))} for k, v in groups.items()),
                      key=lambda x: x["pesq_wb"])
    with open(out / "by_noise.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(by_noise[0]))
        w.writeheader(); w.writerows(by_noise)

    pesq_values = np.array([x["pesq_wb"] for x in per_file])
    summary = {"split": a.split, "files": len(per_file),
               "source": "noisy" if a.noisy else (a.pred or a.weights),
               "pesq_wb": float(np.nanmean(pesq_values)), "pesq_failures": int(np.isnan(pesq_values).sum()),
               "snr_db": float(np.mean([x["snr_db"] for x in per_file]))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
