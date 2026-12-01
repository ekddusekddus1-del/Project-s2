"""Convert an official MP-SENet generator checkpoint into this repo's checkpoint format.

    git clone https://github.com/yxlu-0102/MP-SENet          # MIT License
    python tools/import_official_mpsenet.py MP-SENet/best_ckpt/g_best_dns weights/pretrained/mpsenet_dns.pt

The output loads with src.enhance.load_generator, main.py --weights, evaluate.py --weights,
and train.py --init (fine-tuning).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import ModelConfig, build_generator, count_parameters  # noqa: E402

# Official config.json: dense_channel 64, num_tsconformers 4, beta 2.0, n_fft/hop/win 400/100/400,
# compress_factor 0.3, 4 attention heads, dropout 0.
OFFICIAL = ModelConfig(n_fft=400, hop=100, win=400, compress=0.3, channels=64, num_blocks=4, heads=4,
                       dropout=0.0, mask_beta=2.0, arch="mpnet")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="official generator checkpoint (e.g. best_ckpt/g_best_dns)")
    ap.add_argument("dst", help="output .pt")
    a = ap.parse_args()

    state = torch.load(a.src, map_location="cpu", weights_only=True)["generator"]
    gen = build_generator(OFFICIAL)
    gen.load_state_dict(state, strict=True)            # names and shapes must match exactly
    Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": OFFICIAL.to_dict(), "generator": gen.state_dict(),
                "source": f"official MP-SENet {Path(a.src).name}"}, a.dst)
    print(f"{a.src} -> {a.dst} ({count_parameters(gen) / 1e6:.2f}M params)")


if __name__ == "__main__":
    main()
