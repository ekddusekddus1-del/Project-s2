"""Choose ensemble members and weights (development only; uses clean references).

1. Enhance each evaluation set once per member, e.g. for the unseen set:
       python main.py --ensemble zip=1 --input <eval>/unseen/noisy --output preds/unseen/zip
   (members: ours, zip, mossgan, mf2, tl, tlft; any other system can be added as a folder of WAVs).
2. Search:
       python tools/ensemble_search.py --out results/ensemble/search.json \
           --set unseen <eval root> unseen preds/unseen --set val <data root> validation preds/val \
           ours zip mossgan mf2

Stage 1 scores every subset of the members with equal weights on every set. Stage 2 scores a weight
grid (step 0.1, every member >= 0.1) for the top-K subsets (ranked by the mean over sets). Mixtures are
quantised to 16-bit like a written WAV. The best weighting is reported per set, so weights picked on one
set can be checked on the other.

With --per-size "2:5,3:4,4:2,5:1" --rank unseen, stage 2 instead takes, for each subset size k, the top-n
subsets of that size by stage-1 score on the --rank set, scores their weight grid on that set only, and
scores the 3 best weightings of each subset on the other sets as a check (the final 2nd-round search).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf


def _pesq(args):
    from pesq import pesq
    clean, est = args
    try:
        return float(pesq(16000, clean, est, "wb"))
    except Exception:
        return float("nan")


def _load(root: str, split: str, pred: str, members: list[str]):
    rows = list(csv.DictReader(open(Path(root) / split / "samples.csv", encoding="utf-8-sig")))
    names = [Path(r["noisy_path"]).name for r in rows]
    clean = [sf.read(str(Path(root) / r["clean_path"]), dtype="float64")[0] for r in rows]
    est = {m: np.stack([sf.read(str(Path(pred) / m / n), dtype="float64")[0] for n in names]) for m in members}
    return clean, est


def _simplex(n: int, step: float):
    k = round(1 / step)
    for c in itertools.product(range(1, k + 1), repeat=n):
        if sum(c) == k:
            yield tuple(x * step for x in c)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("members", nargs="+")
    ap.add_argument("--set", action="append", nargs=4, required=True, metavar=("NAME", "ROOT", "SPLIT", "PRED"),
                    help="evaluation set: name, data root, split folder, folder with one sub-folder per member")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--per-size", default=None, help='e.g. "2:5,3:4,4:2,5:1" (subset size: subsets to grid)')
    ap.add_argument("--rank", default=None, help="set used to rank and select in --per-size mode")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.per_size and a.rank is None:
        ap.error("--per-size needs --rank")

    sets = {}
    for name, root, split, pred in a.set:
        sets[name] = _load(root, split, pred, a.members)
    pool = ProcessPoolExecutor(max_workers=a.workers)

    def score(name, ms, ws):
        clean, est = sets[name]
        mix = sum(w * est[m] for m, w in zip(ms, ws))
        mix = np.round(np.clip(mix, -1, 1) * 32767) / 32767
        return float(np.nanmean(list(pool.map(_pesq, zip(clean, mix), chunksize=8))))

    def row(stage, ms, ws, only=None):
        r = {"stage": stage, "members": list(ms), "weights": [round(w, 3) for w in ws]}
        r.update({n: score(n, ms, ws) if only in (None, n) else None for n in sets})
        print(f"  {'+'.join(ms):32s} {r['weights']} " + " ".join(f"{n} {r[n]:.4f}" for n in sets if r[n] is not None),
              flush=True)
        return r

    res = []
    print("stage 1: all subsets, equal weights", flush=True)
    for k in range(1, len(a.members) + 1):
        for ms in itertools.combinations(a.members, k):
            res.append(row(1, ms, [1 / k] * k))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.per_size:
        best = {}
        for spec in a.per_size.split(","):
            k, n_top = map(int, spec.split(":"))
            cand = sorted((r for r in res if r["stage"] == 1 and len(r["members"]) == k), key=lambda r: -r[a.rank])
            for t in cand[:n_top]:
                print(f"stage 2: {'+'.join(t['members'])}: weight grid on {a.rank}", flush=True)
                g = sorted((row(2, t["members"], ws, only=a.rank) for ws in _simplex(k, a.step)),
                           key=lambda r: -r[a.rank])
                for r in g[:3]:
                    r.update({n: score(n, r["members"], r["weights"]) for n in sets if r[n] is None})
                res.extend(g)
                if k not in best or g[0][a.rank] > best[k][a.rank]:
                    best[k] = g[0]
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"best per size (selected on {a.rank}):")
        for k in sorted(best):
            b = best[k]
            print(f"  {k}: {'+'.join(b['members'])} {b['weights']} " + " ".join(f"{m} {b[m]:.4f}" for m in sets))
        return
    top = sorted((r for r in res if len(r["members"]) > 1), key=lambda r: -np.mean([r[n] for n in sets]))[:a.top]
    print(f"stage 2: weight grid (step {a.step}) on the top {a.top} subsets", flush=True)
    for t in top:
        for ws in _simplex(len(t["members"]), a.step):
            res.append(row(2, t["members"], ws))
    json.dump(res, open(a.out, "w"), indent=1)
    for n in sets:
        b = max(res, key=lambda r: r[n])
        print(f"best on {n}: {'+'.join(b['members'])} {b['weights']} " + " ".join(f"{m} {b[m]:.4f}" for m in sets))


if __name__ == "__main__":
    main()
