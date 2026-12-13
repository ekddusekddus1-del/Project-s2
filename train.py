"""Train the MP-SENet-style enhancer (run on a GPU, e.g. Colab T4).

    python train.py --data /content --out /content/runs/mpsenet_v1
    python train.py --data /content --out /content/drive/MyDrive/runs/mpsenet_v1   # survives runtime resets

`--data` is the folder that contains train/ and validation/ (each with samples.csv).
Re-running the same command resumes from <out>/last.pt. The weights with the highest
validation PESQ-WB are written to <out>/best.pt; copy that file to weights/best.pt.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.audio import SAMPLE_RATE, mag_pha_istft, mag_pha_stft, rms_norm_factor
from src.data import PairDataset, RemixDataset, load_noise_bank, load_split
from src.enhance import enhance_batch
from src.losses import phase_losses
from src.model import MetricDiscriminator, ModelConfig, build_generator, count_parameters


# ----------------------------------------------------------------------------- PESQ helpers
def _pesq_one(pair):
    from pesq import pesq
    ref, deg = pair
    try:
        return float(pesq(SAMPLE_RATE, ref, deg, "wb"))
    except Exception:
        return -1.0


def pesq_many(pool, refs, degs):
    return list(pool.map(_pesq_one, zip(refs, degs), chunksize=4))


def snr_db(clean, est):
    return float(10 * np.log10(np.sum(clean ** 2) / max(np.sum((clean - est) ** 2), 1e-20)))


def quantize_pcm16(x):
    return np.round(np.clip(x, -1.0, 1.0) * 32767.0) / 32767.0


# ----------------------------------------------------------------------------- validation
def validate(gen, loader, device, pool):
    gen.eval()
    refs, degs, futures = [], [], []
    for noisy, clean in loader:
        enhanced = enhance_batch(gen, noisy.to(device)).cpu().numpy().astype(np.float64)
        for r, e in zip(clean.numpy().astype(np.float64), enhanced):
            refs.append(r)
            degs.append(quantize_pcm16(e))
            futures.append(pool.submit(_pesq_one, (refs[-1], degs[-1])))  # overlaps with GPU inference
    scores = [f.result() for f in futures]
    gen.train()
    bad = sum(s < 0 for s in scores)
    if bad:
        print(f"  warning: PESQ failed on {bad} validation files (counted as 1.0)", flush=True)
    scores = [s if s >= 0 else 1.0 for s in scores]
    snrs = [snr_db(r, d) for r, d in zip(refs, degs)]
    return float(np.mean(scores)), float(np.mean(snrs)), scores


# ----------------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder containing train/ and validation/")
    ap.add_argument("--out", required=True, help="run directory (checkpoints, logs)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--val-batch", type=int, default=8,
                    help="validation / unseen batch size (lower it for attention-heavy models)")
    ap.add_argument("--segment", type=float, default=2.0, help="training crop length in seconds")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr-decay", type=float, default=0.99, help="per-epoch exponential decay")
    ap.add_argument("--remix-prob", type=float, default=0.5, help="probability of remixing noise")
    ap.add_argument("--snr-min", type=float, default=-5.0)
    ap.add_argument("--snr-max", type=float, default=20.0)
    ap.add_argument("--ext-noise", default=None, nargs="+",
                    help="external noise bank(s): .npz from tools/prepare_noise.py or folders of 16 kHz WAVs")
    ap.add_argument("--ext-prob", type=float, default=0.5, help="share of remixes that use external noise")
    ap.add_argument("--babble-prob", type=float, default=0.0,
                    help="share of remix sources that are synthetic babble from other train speakers")
    ap.add_argument("--mix2-prob", type=float, default=0.0,
                    help="share of remixes that overlap a second noise source")
    ap.add_argument("--unseen-data", default=None,
                    help="folder containing <unseen-split>/samples.csv (tools/make_unseen_set.py)")
    ap.add_argument("--unseen-split", default="unseen")
    ap.add_argument("--select", choices=["auto", "val", "unseen", "mean"], default="auto",
                    help="metric that picks best.pt (auto: unseen if --unseen-data is given, else val)")
    ap.add_argument("--metric-weight", type=float, default=0.05, help="MetricGAN loss weight (0 = off)")
    ap.add_argument("--gan-start-epoch", type=int, default=1, help="enable MetricGAN from this epoch on")
    ap.add_argument("--val-every", type=int, default=1, help="validate every N epochs (and at the end)")
    ap.add_argument("--grad-clip", type=float, default=10.0)
    ap.add_argument("--arch", choices=["conformer", "mpnet"], default="conformer")
    ap.add_argument("--init", default=None,
                    help="start from this generator checkpoint (fine-tuning); its model config is used")
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=None, help="default: 0.1, or the --init checkpoint's")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--workers", type=int, default=2 if os.name != "nt" else 0)
    ap.add_argument("--pesq-workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    ap.add_argument("--no-amp", action="store_true", help="disable fp16 mixed precision")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--fresh", action="store_true", help="ignore an existing last.pt")
    ap.add_argument("--limit-train", type=int, default=None, help="debug: use first N train pairs")
    ap.add_argument("--limit-val", type=int, default=None, help="debug: use first N validation pairs")
    ap.add_argument("--max-steps", type=int, default=None, help="debug: steps per epoch cap")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Start the PESQ worker processes before CUDA is initialised (safe with fork).
    pool = ProcessPoolExecutor(max_workers=args.pesq_workers)
    pool.submit(int, 0).result()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    use_gan = args.metric_weight > 0
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    init_state = None
    if args.init:
        init_ckpt = torch.load(args.init, map_location="cpu", weights_only=True)
        cfg = ModelConfig.from_dict(init_ckpt["config"])
        init_state = init_ckpt["generator"]
        if args.dropout is not None:
            cfg.dropout = args.dropout
    else:
        cfg = ModelConfig(channels=args.channels, num_blocks=args.blocks, arch=args.arch,
                          dropout=0.1 if args.dropout is None else args.dropout)
    root = Path(args.data)
    t0 = time.perf_counter()
    tr_rows, tr_noisy, tr_clean = load_split(root, "train", args.limit_train)
    _, va_noisy, va_clean = load_split(root, "validation", args.limit_val)
    un_loader = None
    if args.unseen_data:
        _, un_noisy, un_clean = load_split(Path(args.unseen_data), args.unseen_split, args.limit_val)
        un_loader = DataLoader(PairDataset(un_noisy, un_clean), batch_size=args.val_batch, shuffle=False)
    ext_noise = [load_noise_bank(p) for p in args.ext_noise] if args.ext_noise else None   # one list per bank
    print(f"data: train {len(tr_noisy)} / validation {len(va_noisy)} pairs"
          + (f" / unseen {len(un_loader.dataset)} pairs" if un_loader else "")
          + "".join(f" / noise bank {i}: {len(b)} clips, {sum(map(len, b)) / SAMPLE_RATE / 60:.0f} min"
                    for i, b in enumerate(ext_noise or []))
          + f" ({time.perf_counter() - t0:.1f}s)", flush=True)
    select = args.select if args.select != "auto" else ("unseen" if un_loader else "val")
    if select in ("unseen", "mean") and un_loader is None:
        sys.exit(f"--select {select} needs --unseen-data")

    train_set = RemixDataset(tr_noisy, tr_clean, int(args.segment * SAMPLE_RATE),
                             args.remix_prob, (args.snr_min, args.snr_max),
                             ext_noise=ext_noise, ext_prob=args.ext_prob,
                             mix2_prob=args.mix2_prob, babble_prob=args.babble_prob,
                             speakers=[r["segment_id"].split("_")[0] for r in tr_rows])
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True, drop_last=True,
                              num_workers=args.workers, pin_memory=device.type == "cuda",
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(PairDataset(va_noisy, va_clean), batch_size=args.val_batch, shuffle=False)

    gen = build_generator(cfg).to(device)
    if init_state is not None:
        gen.load_state_dict(init_state)
        print(f"initialised generator from {args.init}", flush=True)
    disc = MetricDiscriminator().to(device)
    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr, betas=(0.8, 0.99))
    sched_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, gamma=args.lr_decay)
    sched_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, gamma=args.lr_decay)
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_amp)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"device {device} | amp {use_amp} | metricGAN {use_gan} | arch {cfg.arch} | best by {select} | "
          f"generator {count_parameters(gen) / 1e6:.2f}M params", flush=True)

    start_epoch, best_pesq, best_epoch = 1, -math.inf, 0
    last_path, best_path = out / "last.pt", out / "best.pt"
    if last_path.is_file() and not args.fresh:
        state = torch.load(last_path, map_location=device, weights_only=False)
        if ModelConfig.from_dict(state["config"]).to_dict() != cfg.to_dict():
            sys.exit(f"{last_path} was trained with a different model config; use --fresh or another --out")
        gen.load_state_dict(state["generator"])
        disc.load_state_dict(state["discriminator"])
        for obj, key in ((opt_g, "opt_g"), (opt_d, "opt_d"), (sched_g, "sched_g"), (sched_d, "sched_d"),
                         (scaler_g, "scaler_g"), (scaler_d, "scaler_d")):
            obj.load_state_dict(state[key])
        start_epoch = state["epoch"] + 1
        best_pesq, best_epoch = state["best_pesq"], state["best_epoch"]
        print(f"resumed from epoch {state['epoch']} (best PESQ {best_pesq:.4f} @ {best_epoch})", flush=True)
    (out / "config.json").write_text(json.dumps({"model": cfg.to_dict(), "args": vars(args)}, indent=2))

    c = cfg
    stft = lambda y: mag_pha_stft(y, c.n_fft, c.hop, c.win, c.compress)
    istft = lambda m, p, n: mag_pha_istft(m, p, c.n_fft, c.hop, c.win, c.compress, length=n)
    history_path = out / "history.csv"
    train_keys = ["g", "d", "mag", "pha", "com", "time", "metric"]
    nan = float("nan")

    def run_validation():
        m = {"val_pesq_wb": nan, "val_snr_db": nan, "unseen_pesq_wb": nan, "unseen_snr_db": nan}
        m["val_pesq_wb"], m["val_snr_db"], _ = validate(gen, val_loader, device, pool)
        if un_loader is not None:
            m["unseen_pesq_wb"], m["unseen_snr_db"], _ = validate(gen, un_loader, device, pool)
        m["score"] = {"val": m["val_pesq_wb"], "unseen": m["unseen_pesq_wb"],
                      "mean": (m["val_pesq_wb"] + m["unseen_pesq_wb"]) / 2}[select]
        return m

    def save_best(epoch, m):
        tmp = best_path.with_suffix(".tmp")
        torch.save({"config": cfg.to_dict(), "generator": gen.state_dict(), "epoch": epoch,
                    "val_pesq": m["val_pesq_wb"], "val_snr": m["val_snr_db"],
                    "unseen_pesq": m["unseen_pesq_wb"], "unseen_snr": m["unseen_snr_db"],
                    "select": select, "init": args.init}, tmp)
        tmp.replace(best_path)

    def log_epoch(epoch, lr, train_means, m, skipped, train_seconds, val_seconds, improved):
        row = {"epoch": epoch, "lr": lr, **{f"train_{k}": train_means.get(k, nan) for k in train_keys},
               **{k: m[k] for k in ("val_pesq_wb", "val_snr_db", "unseen_pesq_wb", "unseen_snr_db")},
               "score": m["score"], "best_epoch": best_epoch, "best_score": best_pesq, "skipped_steps": skipped,
               "train_seconds": round(train_seconds, 1), "val_seconds": round(val_seconds, 1)}
        new_file = not history_path.is_file()
        with open(history_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        unseen = f" | unseen {m['unseen_pesq_wb']:.4f}" if un_loader is not None else ""
        print(f"epoch {epoch:3d} | train {train_seconds:.0f}s | val PESQ {m['val_pesq_wb']:.4f} "
              f"SNR {m['val_snr_db']:.2f} dB{unseen} ({val_seconds:.0f}s) | best {select} {best_pesq:.4f} "
              f"@ {best_epoch}{' *' if improved else ''} | lr {lr:.2e}" + (f" | skipped {skipped}" if skipped else ""),
              flush=True)

    if start_epoch == 1 and args.init:
        # Score the starting weights first, so best.pt can never end up worse than them.
        t_val = time.perf_counter()
        m0 = run_validation()
        best_pesq, best_epoch = m0["score"], 0
        save_best(0, m0)
        log_epoch(0, nan, {}, m0, 0, 0.0, time.perf_counter() - t_val, True)

    for epoch in range(start_epoch, args.epochs + 1):
        gen.train(); disc.train()
        gan_on = use_gan and epoch >= args.gan_start_epoch
        t_epoch = time.perf_counter()
        sums, count, skipped = {}, 0, 0
        t_data = t_wait = 0.0
        pending = None   # PESQ of the previous step's estimate, computed on CPU while the GPU works
        t_fetch = time.perf_counter()
        for step, (noisy, clean) in enumerate(train_loader, 1):
            t_data += time.perf_counter() - t_fetch
            if args.max_steps and step > args.max_steps:
                break
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)
            norm = rms_norm_factor(noisy)
            noisy, clean = noisy * norm, clean * norm
            n = clean.shape[-1]
            clean_mag, clean_pha, clean_com = stft(clean)
            noisy_mag, noisy_pha, _ = stft(noisy)

            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                mag_g, pha_g, com_g = gen(noisy_mag, noisy_pha)
            mag_g, pha_g, com_g = mag_g.float(), pha_g.float(), com_g.float()
            audio_g = istft(mag_g, pha_g, n)
            _, _, com_g_hat = stft(audio_g)
            ones = torch.ones(clean.shape[0], device=device)

            # --- discriminator: learn to predict normalised PESQ.
            # PESQ of this step's estimate is submitted to CPU workers now and used at the next
            # step (one-step-old samples), so the GPU never waits for PESQ.
            loss_d = torch.zeros((), device=device)
            if gan_on:
                refs = clean.detach().cpu().numpy().astype(np.float64)
                degs = audio_g.detach().cpu().numpy().astype(np.float64)
                futures = [pool.submit(_pesq_one, pair) for pair in zip(refs, degs)]
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    metric_r = disc(clean_mag, clean_mag).float()
                loss_d = F.mse_loss(metric_r, ones)
                if pending is not None:
                    prev_futures, prev_clean_mag, prev_mag_g = pending
                    t_w = time.perf_counter()
                    scores = [f.result() for f in prev_futures]
                    t_wait += time.perf_counter() - t_w
                    if min(scores) >= 0:
                        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                            metric_g = disc(prev_clean_mag, prev_mag_g).float()
                        target = (torch.tensor(scores, device=device, dtype=torch.float32) - 1.0) / 3.5
                        loss_d = loss_d + F.mse_loss(metric_g, target)
                pending = (futures, clean_mag.detach(), mag_g.detach())
                opt_d.zero_grad(set_to_none=True)
                scaler_d.scale(loss_d).backward()
                scaler_d.step(opt_d)
                scaler_d.update()

            # --- generator
            loss_mag = F.mse_loss(mag_g, clean_mag)
            ip, gd, iaf = phase_losses(clean_pha, pha_g)
            loss_pha = ip + gd + iaf
            loss_com = F.mse_loss(com_g, clean_com) * 2
            loss_stft = F.mse_loss(com_g, com_g_hat) * 2
            loss_time = F.l1_loss(audio_g, clean)
            loss_metric = torch.zeros((), device=device)
            if gan_on:
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    loss_metric = F.mse_loss(disc(clean_mag, mag_g).float(), ones)
            loss_g = (args.metric_weight * loss_metric + 0.9 * loss_mag + 0.3 * loss_pha
                      + 0.1 * loss_com + 0.1 * loss_stft + 0.2 * loss_time)
            opt_g.zero_grad(set_to_none=True)
            scaler_g.scale(loss_g).backward()
            scaler_g.unscale_(opt_g)
            grad_norm = torch.nn.utils.clip_grad_norm_(gen.parameters(), args.grad_clip)
            if bool(torch.isfinite(loss_g)) and bool(torch.isfinite(grad_norm)):
                scaler_g.step(opt_g)
            else:
                skipped += 1                       # fp16 overflow or NaN: skip, scaler lowers its scale
            scaler_g.update()

            parts = {"g": loss_g, "d": loss_d, "mag": loss_mag, "pha": loss_pha, "com": loss_com,
                     "time": loss_time, "metric": loss_metric}
            for k, v in parts.items():                 # accumulate on device; sync only when logging
                sums[k] = sums.get(k, 0.0) + v.detach()
            count += 1
            if step % args.log_every == 0:
                avg = " ".join(f"{k} {float(v) / count:.4f}" for k, v in sums.items())
                elapsed = time.perf_counter() - t_epoch
                print(f"  epoch {epoch} step {step}/{len(train_loader)} | {avg} | {step / elapsed:.2f} it/s "
                      f"(data {t_data / elapsed:.0%}, PESQ wait {t_wait / elapsed:.0%})", flush=True)
            t_fetch = time.perf_counter()

        sums = {k: float(v) for k, v in sums.items()}
        train_seconds = time.perf_counter() - t_epoch
        lr = opt_g.param_groups[0]["lr"]
        sched_g.step(); sched_d.step()

        t_val = time.perf_counter()
        m = {"val_pesq_wb": nan, "val_snr_db": nan, "unseen_pesq_wb": nan, "unseen_snr_db": nan, "score": nan}
        if epoch % args.val_every == 0 or epoch == args.epochs:
            m = run_validation()
        val_seconds = time.perf_counter() - t_val
        improved = m["score"] > best_pesq        # False for skipped validation (NaN)
        if improved:
            best_pesq, best_epoch = m["score"], epoch
            save_best(epoch, m)

        tmp = last_path.with_suffix(".tmp")
        torch.save({"config": cfg.to_dict(), "generator": gen.state_dict(), "discriminator": disc.state_dict(),
                    "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                    "sched_g": sched_g.state_dict(), "sched_d": sched_d.state_dict(),
                    "scaler_g": scaler_g.state_dict(), "scaler_d": scaler_d.state_dict(),
                    "epoch": epoch, "best_pesq": best_pesq, "best_epoch": best_epoch}, tmp)
        tmp.replace(last_path)

        log_epoch(epoch, lr, {k: v / max(count, 1) for k, v in sums.items()}, m, skipped,
                  train_seconds, val_seconds, improved)

    pool.shutdown()
    summary = {"best_epoch": best_epoch, "best_score": best_pesq, "select": select, "epochs": args.epochs,
               "model": cfg.to_dict(), "args": vars(args), "torch": torch.__version__,
               "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"done. best {select} PESQ-WB {best_pesq:.4f} at epoch {best_epoch} -> {best_path}")


if __name__ == "__main__":
    main()
