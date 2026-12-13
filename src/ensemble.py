"""Waveform-average ensemble of speech enhancers (all inputs/outputs: 1-D float64, 16 kHz).

    ours    MP-SENet fine-tuned on the challenge data (weights/best.pt)
    zip     ZipEnhancer, ModelScope iic/speech_zipenhancer_ans_multiloss_16k_base (ONNX)
    mossgan MossFormerGAN_SE_16K, ClearerVoice-Studio
    mf2     MossFormer2_SE_48K, ClearerVoice-Studio (runs at 48 kHz internally)
    tl      TF-Locoformer, MERL DNS-Interspeech2020 checkpoint (weights/pretrained_tflocoformer.pt)
    tlft    the same TF-Locoformer fine-tuned on the challenge data (weights/tflocoformer_ft.pt)

zip / mossgan / mf2 / tl are used zero-shot with their official pre/post-processing, re-implemented
here so inference needs only torch / numpy / scipy / onnxruntime (no torchaudio, librosa or network).
Ensemble weights were chosen by an exhaustive search on the validation and held-out-noise sets
(see README); both sets picked the same weights.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from .enhance import enhance_waveform, load_generator

MEMBERS = ("ours", "zip", "mossgan", "mf2", "tl", "tlft")
DEFAULT_WEIGHTS = {"ours": 0.2, "tl": 0.3, "tlft": 0.4, "mf2": 0.1}
MF2_SHARDS = "mossformer2_se_48k.part*.pt"


def parse_weights(spec: str) -> dict[str, float]:
    """'ours=0.5,zip=0.3' -> {'ours': 0.5, 'zip': 0.3}, normalised to sum to 1."""
    w = {}
    for item in filter(None, (s.strip() for s in spec.split(","))):
        name, val = item.split("=")
        w[name.strip()] = float(val)
    unknown = set(w) - set(MEMBERS)
    if unknown or not w or min(w.values()) < 0 or sum(w.values()) <= 0:
        raise ValueError(f"bad ensemble spec {spec!r}; members are {list(MEMBERS)}")
    s = sum(w.values())
    return {k: v / s for k, v in w.items() if v > 0}


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def _chunked(fn, x: np.ndarray, sr: int, chunk_s: float = 10.0, overlap_s: float = 0.5) -> np.ndarray:
    """Run fn on overlapping chunks with linear cross-fades (bounds memory for long inputs)."""
    n, chunk, ov = len(x), int(chunk_s * sr), int(overlap_s * sr)
    if n <= chunk + ov:
        return _fit(fn(x), n)
    out, wsum = np.zeros(n), np.zeros(n)
    fade = np.linspace(0, 1, ov + 2)[1:-1]
    start = 0
    while True:
        s = min(start, n - chunk)
        y = _fit(fn(x[s:s + chunk]), chunk)
        w = np.ones(chunk)
        if s > 0:
            w[:ov] = fade
        if s + chunk < n:
            w[-ov:] = fade[::-1]
        out[s:s + chunk] += y * w
        wsum[s:s + chunk] += w
        if s + chunk >= n:
            return out / np.maximum(wsum, 1e-8)
        start += chunk - ov


def _rms_norm(x: np.ndarray) -> float:
    return math.sqrt(len(x) / max(float(np.sum(x ** 2)), 1e-10))


class Ours:
    def __init__(self, ckpt: Path, device):
        self.gen, self.device = load_generator(ckpt, device), device

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = enhance_waveform(self.gen, torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(self.device))
        return y.cpu().numpy().astype(np.float64)


class ZipEnhancer:
    """Model card ONNX recipe: RMS norm, hann 400/100 STFT, |X|^0.3 and phase in -> magnitude and phase out."""
    N_FFT, HOP, C = 400, 100, 0.3

    def __init__(self, weights_dir: Path, threads: int | None = None):
        import onnxruntime as ort
        opt = ort.SessionOptions()
        if threads:
            opt.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(weights_dir / "zipenhancer.onnx"), opt, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.sess.get_inputs()]
        self.win = torch.hann_window(self.N_FFT)

    def _one(self, x: np.ndarray) -> np.ndarray:
        norm = _rms_norm(x)
        y = torch.from_numpy((x * norm).astype(np.float32))[None]
        spec = torch.view_as_real(torch.stft(y, self.N_FFT, self.HOP, self.N_FFT, window=self.win, center=True,
                                             pad_mode="reflect", return_complex=True))
        mag = torch.sqrt(spec.pow(2).sum(-1) + 1e-9) ** self.C
        pha = torch.atan2(spec[..., 1], spec[..., 0] + 1e-5)
        amp, pha = self.sess.run(None, {self.inputs[0]: mag.numpy(), self.inputs[1]: pha.numpy()})
        amp, pha = torch.from_numpy(amp) ** (1 / self.C), torch.from_numpy(pha)
        wav = torch.istft(torch.complex(amp * torch.cos(pha), amp * torch.sin(pha)), self.N_FFT, self.HOP,
                          self.N_FFT, window=self.win, center=True)
        return wav[0].numpy().astype(np.float64) / norm

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return _chunked(self._one, x, 16000)


class MossGAN:
    """ClearerVoice decode_one_audio_mossformergan_se_16k: RMS norm, hamming 400/100, |X|^0.3 complex in/out."""
    WIN, HOP, NFFT = 400, 100, 400

    def __init__(self, weights_dir: Path, device):
        from .clearvoice.mossformer_gan_se.generator import SyncANet
        self.model = SyncANet(num_channel=64, num_features=self.NFFT // 2 + 1)
        self.model.load_state_dict(torch.load(str(weights_dir / "mossformergan_se_16k.pt"), map_location="cpu",
                                              weights_only=True))
        self.model.to(device).eval()
        self.device = device
        self.window = torch.hamming_window(self.WIN, periodic=True, device=device)

    @torch.inference_mode()
    def _one(self, x: np.ndarray) -> np.ndarray:
        n, norm = len(x), _rms_norm(x)
        inp = torch.from_numpy(x.astype(np.float32))[None].to(self.device)
        pad = int(np.ceil(n / self.HOP)) * self.HOP - n
        inp = torch.cat([inp, inp[:, :pad]], dim=-1) * norm
        spec = torch.stft(inp, self.NFFT, self.HOP, self.WIN, window=self.window, center=True, onesided=True,
                          return_complex=True)
        mag, pha = spec.abs() ** 0.3, spec.angle()
        feat = torch.stack([mag * torch.cos(pha), mag * torch.sin(pha)], 1).permute(0, 1, 3, 2)
        re, im = self.model(feat)
        c = torch.complex(re.permute(0, 1, 3, 2), im.permute(0, 1, 3, 2)).squeeze(1)
        c = torch.polar(c.abs() ** (1 / 0.3), c.angle())
        y = torch.istft(c, self.NFFT, self.HOP, self.WIN, window=self.window, center=True, onesided=True)
        return (y.squeeze(0) / norm)[:n].cpu().numpy().astype(np.float64)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return _chunked(self._one, x, 16000)


class TFLoco:
    """TF-Locoformer (ESPnet recipe: x / std, hann 256 / 128 STFT, complex spectrum out, iSTFT, * std).
    The DNS checkpoint's output is ~0.66x too quiet on our data, so src/tflocoformer applies a fixed gain 1.5."""

    def __init__(self, ckpt: Path, device):
        from .model import ModelConfig
        from .tflocoformer.model import TFLocoformer
        state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        self.model = TFLocoformer(ModelConfig.from_dict(state["config"]))
        self.model.load_state_dict(state["generator"])
        self.model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def _one(self, x: np.ndarray) -> np.ndarray:
        y = torch.from_numpy(x.astype(np.float32))[None].to(self.device)
        return self.model.enhance_wave(y)[0].cpu().numpy().astype(np.float64)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return _chunked(self._one, x, 16000)


# --- Kaldi fbank / deltas: re-implementation of torchaudio.compliance.kaldi.fbank (BSD-2-Clause) for the
#     settings ClearerVoice uses (hamming window, preemphasis 0.97, DC removal, power spectrum, log mel).
def _mel(f):
    return 1127.0 * torch.log(1.0 + f / 700.0) if torch.is_tensor(f) else 1127.0 * math.log(1.0 + f / 700.0)


def kaldi_fbank(wave: torch.Tensor, sr: int, win: int, hop: int, n_mels: int, dither: float,
                gen: torch.Generator | None = None, low_freq: float = 20.0) -> torch.Tensor:
    """wave [N] -> log mel energies [frames, n_mels] (snip_edges=True, round_to_power_of_two=True)."""
    padded = 1 << (win - 1).bit_length()
    m = 1 + (wave.numel() - win) // hop
    frames = wave.as_strided((m, win), (hop * wave.stride(0), wave.stride(0)))
    if dither:
        frames = frames + torch.randn(frames.shape, generator=gen, dtype=frames.dtype) * dither
    frames = frames - frames.mean(dim=1, keepdim=True)
    prev = torch.nn.functional.pad(frames.unsqueeze(0), (1, 0), mode="replicate").squeeze(0)[:, :-1]
    frames = (frames - 0.97 * prev) * torch.hamming_window(win, periodic=False, alpha=0.54, beta=0.46,
                                                           dtype=frames.dtype)
    frames = torch.nn.functional.pad(frames, (0, padded - win))
    power = torch.fft.rfft(frames).abs().pow(2.0)
    lo, hi = _mel(low_freq), _mel(0.5 * sr)
    delta = (hi - lo) / (n_mels + 1)
    b = torch.arange(n_mels).unsqueeze(1)
    left, center, right = lo + b * delta, lo + (b + 1.0) * delta, lo + (b + 2.0) * delta
    mel = _mel(sr / padded * torch.arange(padded // 2)).unsqueeze(0)
    banks = torch.clamp(torch.min((mel - left) / (center - left), (right - mel) / (right - center)), min=0)
    banks = torch.nn.functional.pad(banks, (0, 1)).to(frames.dtype)
    eps = torch.tensor(torch.finfo(torch.float).eps, dtype=frames.dtype)
    return torch.max(power @ banks.T, eps).log()


def compute_deltas(spec: torch.Tensor, win_length: int = 5) -> torch.Tensor:
    """torchaudio.functional.compute_deltas for spec [C, T] (replicate padding)."""
    n = (win_length - 1) // 2
    denom = n * (n + 1) * (2 * n + 1) / 3
    x = torch.nn.functional.pad(spec[None], (n, n), mode="replicate")
    k = torch.arange(-n, n + 1, dtype=spec.dtype).repeat(spec.shape[0], 1, 1)
    return torch.nn.functional.conv1d(x, k, groups=spec.shape[0])[0] / denom


class MossFormer2SE48K:
    """ClearerVoice decode_one_audio_mossformer2_se_48k (one-pass branch): 16k->48k, x*32768,
    fbank(60)+deltas -> mask, mask * STFT (hamming 1920/384, center=False), iSTFT, /32768, 48k->16k."""
    SR, WIN, HOP, NFFT, MELS, MAXV = 48000, 1920, 384, 1920, 60, 32768.0

    def __init__(self, weights_dir: Path, device):
        from .clearvoice.mossformer2_se.mossformer2_se_wrapper import TestNet
        shards = sorted(weights_dir.glob(MF2_SHARDS))
        if not shards:
            raise FileNotFoundError(f"no {MF2_SHARDS} in {weights_dir}")
        state = {}
        for p in shards:
            state.update(torch.load(str(p), map_location="cpu", weights_only=True))
        self.model = TestNet()
        self.model.load_state_dict(state)
        self.model.to(device).eval()
        self.device = device
        self.window = torch.hamming_window(self.WIN, periodic=False)

    @torch.inference_mode()
    def _one(self, x16: np.ndarray) -> np.ndarray:
        x = resample_poly(x16, 3, 1)
        audio = torch.from_numpy(x * self.MAXV).float()
        gen = torch.Generator().manual_seed(0)        # Kaldi dither is random; fix it for reproducibility
        fb = kaldi_fbank(audio, self.SR, self.WIN, self.HOP, self.MELS, dither=1.0, gen=gen)
        d1 = compute_deltas(fb.T)
        d2 = compute_deltas(d1)
        feats = torch.cat([fb, d1.T, d2.T], dim=1)[None].to(self.device)
        mask = self.model(feats)[-1].permute(2, 1, 0).cpu()
        spec = torch.stft(audio, self.NFFT, self.HOP, self.WIN, window=self.window, center=False,
                          return_complex=True)
        y = torch.istft(spec * mask[..., 0], self.NFFT, self.HOP, self.WIN, window=self.window, center=False,
                        length=len(audio))
        return resample_poly((y / self.MAXV).numpy().astype(np.float64), 1, 3)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return _chunked(self._one, x, 16000)


class Ensemble:
    def __init__(self, weights: dict[str, float], weights_dir: Path, device, threads: int | None = None,
                 ours_ckpt: Path | None = None, tl_ckpt: Path | None = None, tlft_ckpt: Path | None = None):
        build = {"ours": lambda: Ours(ours_ckpt or weights_dir / "best.pt", device), "zip": lambda: ZipEnhancer(weights_dir, threads),
                 "mossgan": lambda: MossGAN(weights_dir, device), "mf2": lambda: MossFormer2SE48K(weights_dir, device),
                 "tl": lambda: TFLoco(tl_ckpt or weights_dir / "pretrained_tflocoformer.pt", device),
                 "tlft": lambda: TFLoco(tlft_ckpt or weights_dir / "tflocoformer_ft.pt", device)}
        self.weights = weights
        self.members = {k: build[k]() for k in weights}

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """x: 1-D float64 at 16 kHz -> weighted average of member outputs (same length)."""
        out = np.zeros(len(x))
        for k, w in self.weights.items():
            out += w * _fit(np.nan_to_num(self.members[k](x)), len(x))
        return out
