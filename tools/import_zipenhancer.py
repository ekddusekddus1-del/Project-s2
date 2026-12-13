"""Convert the ModelScope ZipEnhancer checkpoint into this repo's checkpoint format.

    # https://modelscope.cn/models/iic/speech_zipenhancer_ans_multiloss_16k_base (Apache-2.0)
    python tools/import_zipenhancer.py <model dir>/pytorch_model.bin weights/pretrained_zipenhancer.pt

The output loads with src.enhance.load_generator, evaluate.py --weights and train.py --init.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import ModelConfig, build_generator, count_parameters  # noqa: E402

# Same STFT front end as MP-SENet: hann 400 / hop 100 / n_fft 400, magnitude compression 0.3.
OFFICIAL = ModelConfig(n_fft=400, hop=100, win=400, compress=0.3, dropout=0.0, arch="zipenhancer")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="ModelScope pytorch_model.bin")
    ap.add_argument("dst", help="output .pt")
    a = ap.parse_args()
    state = torch.load(a.src, map_location="cpu", weights_only=True)["generator"]
    gen = build_generator(OFFICIAL)
    gen.load_state_dict(state, strict=True)
    Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": OFFICIAL.to_dict(), "generator": gen.state_dict(),
                "source": "ModelScope iic/speech_zipenhancer_ans_multiloss_16k_base pytorch_model.bin"}, a.dst)
    print(f"{a.src} -> {a.dst} ({count_parameters(gen) / 1e6:.2f}M params)")


if __name__ == "__main__":
    main()
