"""TF-Locoformer in the generator interface of train.py / src/enhance.py.

The generator interface is (compressed magnitude, phase) of the MP-SENet STFT (400 / 100, compress 0.3) in,
(magnitude, phase, compressed complex) of the enhanced signal out. TF-Locoformer works on its own STFT
(hann 256 / 128) of the variance-normalised waveform (ESPnet normalize_variance), so the wrapper goes
input spectrum -> waveform -> TF-Locoformer -> waveform -> output spectrum. Both STFT round trips are
(near) exact, so every loss of train.py applies unchanged and gradients flow to the separator.

The DNS checkpoint's output is consistently ~0.66x too quiet on our data (median optimal gain 1.525),
so a fixed gain OUTPUT_GAIN is applied; fine-tuning then learns relative to that level.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..audio import mag_pha_istft, mag_pha_stft
from .separator import TFLocoformerSeparator

N_FFT, HOP = 256, 128
OUTPUT_GAIN = 1.5
SEPARATOR_KW = dict(num_spk=1, n_layers=6, emb_dim=128, norm_type="rmsgroupnorm", num_groups=4, tf_order="ft",
                    n_heads=4, flash_attention=False, attention_dim=128, pos_enc="rope",
                    ffn_type=["swiglu_conv1d"] * 2, ffn_hidden_dim=[384, 384], conv1d_kernel=4, conv1d_shift=1,
                    dropout=0.0, eps=1e-5)          # egs2/dns_ins20 config.yaml (separator_conf)


class TFLocoformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg                       # outer STFT settings (400 / 100 / 400, compress 0.3)
        self.sep = TFLocoformerSeparator(**SEPARATOR_KW)
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)
        # Activation checkpointing per block while training: one 2 s sample otherwise keeps ~8 GB (fp32) of
        # activations for backward. Set on the instance, so parameter names (state_dict) stay unchanged.
        for blk in self.sep.blocks:
            blk.forward = self._checkpointed(blk.forward)

    def _checkpointed(self, fn):
        def run(x):
            if self.training and torch.is_grad_enabled():
                return checkpoint(fn, x, use_reentrant=False)
            return fn(x)
        return run

    def enhance_wave(self, y: torch.Tensor) -> torch.Tensor:
        """y [B, N] float32 -> enhanced [B, N]. Separator runs under the caller's autocast setting."""
        std = y.std(dim=1, keepdim=True) + 1e-8
        spec = torch.stft(y / std, N_FFT, HOP, N_FFT, window=self.window, center=True, pad_mode="reflect",
                          return_complex=True)
        est = self.sep(spec.transpose(1, 2))[:, 0]                       # [B, T, F] complex
        est = est.transpose(1, 2).to(torch.complex64)
        wav = torch.istft(est, N_FFT, HOP, N_FFT, window=self.window, center=True, length=y.shape[1])
        return wav * std * OUTPUT_GAIN

    def forward(self, mag: torch.Tensor, pha: torch.Tensor):
        c = self.cfg
        with torch.autocast(mag.device.type, enabled=False):
            n = (mag.shape[-1] - 1) * c.hop
            y = mag_pha_istft(mag.float(), pha.float(), c.n_fft, c.hop, c.win, c.compress, length=n)
        wav = self.enhance_wave(y)
        with torch.autocast(mag.device.type, enabled=False):
            return mag_pha_stft(wav.float(), c.n_fft, c.hop, c.win, c.compress)
