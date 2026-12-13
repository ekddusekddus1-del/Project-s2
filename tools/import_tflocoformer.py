"""Convert the MERL TF-Locoformer DNS checkpoint into this repo's checkpoint format.

    # https://github.com/merlresearch/tf-locoformer (Apache-2.0), commit 7a615460d347ff7334a13dbb831d16280da72cdc
    # egs2/dns_ins20/enh1/exp/enh_train_enh_tflocoformer_raw/valid.loss.ave_5best.pth
    python tools/import_tflocoformer.py valid.loss.ave_5best.pth weights/pretrained_tflocoformer.pt

Only the ESPnet "separator.*" weights are used (the encoder/decoder are plain STFT/iSTFT without weights).
The output loads with src.enhance.load_generator, evaluate.py --weights and train.py --init.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import ModelConfig, build_generator, count_parameters  # noqa: E402

# The wrapper takes the MP-SENet STFT (400 / 100, compress 0.3) and converts to TF-Locoformer's own STFT inside.
OFFICIAL = ModelConfig(n_fft=400, hop=100, win=400, compress=0.3, dropout=0.0, arch="tflocoformer")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="ESPnet valid.loss.ave_5best.pth")
    ap.add_argument("dst", help="output .pt")
    a = ap.parse_args()
    state = torch.load(a.src, map_location="cpu", weights_only=True)
    other = sorted({k.split(".")[0] for k in state} - {"separator"})
    assert not other, f"unexpected weights outside the separator: {other}"
    sep = {"sep." + k[len("separator."):]: v for k, v in state.items()}
    gen = build_generator(OFFICIAL)
    gen.load_state_dict(sep, strict=True)
    Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": OFFICIAL.to_dict(), "generator": gen.state_dict(),
                "source": "merlresearch/tf-locoformer@7a61546 egs2/dns_ins20 valid.loss.ave_5best.pth"}, a.dst)
    print(f"{a.src} -> {a.dst} ({count_parameters(gen) / 1e6:.2f}M params)")


if __name__ == "__main__":
    main()
