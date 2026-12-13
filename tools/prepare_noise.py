"""Pack external training noise into one .npz (16 kHz int16 clips) for train.py --ext-noise.

Uses every DEMAND environment and ESC-50 class EXCEPT the ones held out for the unseen
evaluation set (HELDOUT_* in make_unseen_set.py), so the unseen score stays a fair estimate.

    python tools/prepare_noise.py --demand <dir with ENV/ch01.wav> --esc <ESC-50-master> --out train_noise.npz
        [--fsd <FSD50K root> --fsd-split eval]

Sources: DEMAND (Thiemann et al., 2013, CC BY 4.0, channel 1 of each environment),
         ESC-50 (Piczak, 2015, CC BY-NC 3.0, 5 s clips resampled 44.1 -> 16 kHz),
         FSD50K (Fonseca et al., 2022, Zenodo 4060432 v1.0, per-clip CC0 / CC BY / CC BY-NC / Sampling+;
                 optional, 44.1 -> 16 kHz). FSD50K clips are dropped when ANY of their labels is in
                 FSD_EXCLUDE: sound types of the unseen evaluation set, and human voice (which the
                 model must keep, not remove).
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


# FSD50K labels (AudioSet ontology names) that overlap the held-out unseen noise types or are speech.
FSD_EXCLUDE = {
    # ESC-50 held-out classes
    "Dog", "Bark", "Growling", "Rain", "Raindrop", "Thunderstorm", "Crying_and_sobbing", "Knock", "Door",
    "Aircraft", "Power_tool", "Sawing", "Siren", "Alarm", "Typing", "Computer_keyboard", "Typewriter",
    "Church_bell", "Clapping", "Applause", "Hands", "Engine", "Engine_starting", "Idling",
    "Accelerating_and_revving_and_vroom",
    # DEMAND held-out environments: kitchen, river, meeting, cafeteria, street traffic, metro
    "Dishes_and_pots_and_pans", "Cutlery_and_silverware", "Frying_(food)", "Stream", "Chatter", "Crowd",
    "Conversation", "Traffic_noise_and_roadway_noise", "Subway_and_metro_and_underground", "Rail_transport",
    "Train",
    # target-like sounds
    "Speech", "Male_speech_and_man_speaking", "Female_speech_and_woman_speaking",
    "Child_speech_and_kid_speaking", "Speech_synthesizer", "Whispering", "Human_voice", "Singing",
    "Male_singing", "Female_singing", "Shout", "Yell", "Screaming",
}
MAX_FSD_SECONDS = 30.0      # cap long clips so a few recordings do not dominate


def to_int16(x: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(x))
    if peak > 0.999:
        x = x * (0.999 / peak)
    return np.round(x * 32767).astype(np.int16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demand", default=None, help="omit to skip DEMAND")
    ap.add_argument("--esc", default=None, help="omit to skip ESC-50")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fsd", default=None, help="FSD50K root (FSD50K.ground_truth/, FSD50K.<split>_audio/)")
    ap.add_argument("--fsd-split", default="eval", choices=["eval", "dev"])
    a = ap.parse_args()

    clips, seconds = {}, {"DEMAND": 0.0, "ESC-50": 0.0, "FSD50K": 0.0}
    for wav in sorted(Path(a.demand).glob("*/ch01.wav")) if a.demand else []:
        env = wav.parent.name
        if env in HELDOUT_DEMAND:
            continue
        x, sr = sf.read(str(wav), dtype="float64")
        assert sr == SR, wav
        clips[f"demand_{env}"] = to_int16(x)
        seconds["DEMAND"] += len(x) / SR

    meta = []
    if a.esc:
        with open(Path(a.esc) / "meta" / "esc50.csv", encoding="utf-8") as f:
            meta = [m for m in csv.DictReader(f) if m["category"] not in HELDOUT_ESC]
    for m in meta:
        x, sr = sf.read(str(Path(a.esc) / "audio" / m["filename"]), dtype="float64")
        x = resample_poly(x, SR, sr) if sr != SR else x
        if np.max(np.abs(x)) < 1e-4:                       # skip (near-)silent clips
            continue
        clips[f"esc_{m['category']}_{Path(m['filename']).stem}"] = to_int16(x)
        seconds["ESC-50"] += len(x) / SR

    fsd_kept = fsd_dropped = 0
    if a.fsd:
        root = Path(a.fsd)
        with open(root / "FSD50K.ground_truth" / f"{a.fsd_split}.csv", encoding="utf-8") as f:
            gt = list(csv.DictReader(f))
        for m in gt:
            if set(m["labels"].split(",")) & FSD_EXCLUDE:
                fsd_dropped += 1
                continue
            x, sr = sf.read(str(root / f"FSD50K.{a.fsd_split}_audio" / f"{m['fname']}.wav"), dtype="float64",
                            always_2d=True)
            x = x.mean(axis=1)[:int(MAX_FSD_SECONDS * sr)]
            x = resample_poly(x, SR, sr) if sr != SR else x
            if len(x) < SR or np.sqrt(np.mean(x ** 2)) < 1e-4:     # skip short / (near-)silent clips
                fsd_dropped += 1
                continue
            clips[f"fsd_{m['fname']}"] = to_int16(x)
            seconds["FSD50K"] += len(x) / SR
            fsd_kept += 1

    np.savez(a.out, **clips)
    envs = sorted(k[7:] for k in clips if k.startswith("demand_"))
    classes = sorted({m["category"] for m in meta})
    print(f"{len(clips)} clips -> {a.out}")
    print(f"  DEMAND {len(envs)} environments, {seconds['DEMAND'] / 60:.1f} min: {', '.join(envs)}")
    print(f"  ESC-50 {len(classes)} classes, {seconds['ESC-50'] / 60:.1f} min")
    if a.fsd:
        print(f"  FSD50K {a.fsd_split}: kept {fsd_kept} clips ({seconds['FSD50K'] / 60:.1f} min), dropped {fsd_dropped}")
    assert not set(envs) & set(HELDOUT_DEMAND) and not set(classes) & set(HELDOUT_ESC)


if __name__ == "__main__":
    main()
