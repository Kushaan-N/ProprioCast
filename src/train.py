"""Train one run (config x seed), then evaluate on val (threshold calibration) and test.

usage: python src/train.py --config configs/runs/C.yaml --seed 0 [--steps N] [--out DIR]

Loss: Poisson negative log-likelihood of per-pixel event counts (the model outputs a log
rate). Counts are the natural target for binned events; the likelihood weights each pixel
by its own statistics, so sparse pixels are handled without an arbitrary active-pixel
weight. Inputs are log1p(counts).

Outputs in the run dir: config.json, norm.json, model.pt, log.csv, eval_val.npz, eval_test.npz
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, RandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import TOK_F, WIN, EventWindows, Seq, compute_norm, cond_dim, load_norm, save_norm  # noqa: E402
from model import SimVPFiLM, count_params  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("PROPRIO_CACHE", "/scratch4/workspace/knaskar_umass_edu-proprio/cache"))
RUNS = Path(os.environ.get("PROPRIO_RUNS", "/scratch4/workspace/knaskar_umass_edu-proprio/runs"))
TAUS = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5], np.float32)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def get_norm(split, path):
    if path.exists():
        return load_norm(path)
    norm = compute_norm([Seq(CACHE / n) for n in split["train"]])
    save_norm(norm, path)
    return norm


@torch.no_grad()
def evaluate(predict, ds, device, batch=32, workers=6):
    """predict(batch) -> rate (B,5,2,H,W) tensor. Returns dict of per-(window,horizon) arrays."""
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True)
    taus = torch.tensor(TAUS, device=device)
    rec = {k: [] for k in ["seq", "start", "h", "strike_dt", "gait", "nll", "mse", "mae",
                           "n_true", "n_events", "inter", "union"]}
    for bt in dl:
        y = bt["y"].to(device, non_blocking=True).float()
        lam = predict(bt).float().clamp_min(1e-6)
        B, T = y.shape[:2]
        nll = (lam - y * torch.log(lam) + torch.lgamma(y + 1)).mean((2, 3, 4))
        mse = ((lam - y) ** 2).mean((2, 3, 4))
        mae = (lam - y).abs().mean((2, 3, 4))
        true = (y > 0)
        lamf, truef = lam.flatten(2), true.flatten(2)
        inter, union = [], []
        for t in taus:
            p = lamf > t
            inter.append((p & truef).sum(-1))
            union.append((p | truef).sum(-1))
        rec["inter"].append(torch.stack(inter, -1).cpu())
        rec["union"].append(torch.stack(union, -1).cpu())
        rec["nll"].append(nll.cpu())
        rec["mse"].append(mse.cpu())
        rec["mae"].append(mae.cpu())
        rec["n_true"].append(truef.sum(-1).cpu())
        rec["n_events"].append(y.flatten(2).sum(-1).cpu())
        rec["strike_dt"].append(bt["strike_dt"])
        rec["gait"].append(bt["gait"])
        rec["seq"].append(bt["seq"][:, None].expand(B, T))
        rec["start"].append(bt["start"][:, None].expand(B, T))
        rec["h"].append(torch.arange(1, T + 1)[None].expand(B, T))
    return {k: torch.cat(v).numpy() for k, v in rec.items()}


def best_tau(ev):
    """Threshold maximizing mean per-bin IoU on this (validation) set."""
    iou = ev["inter"] / np.maximum(ev["union"], 1)
    return int(np.argmax(iou.reshape(-1, len(TAUS)).mean(0)))


def make_model(cfg):
    kw = dict(cfg.get("model", {}))
    if cfg.get("cond_format", "flat") == "tokens":
        kw["cond_tokens"] = (WIN, TOK_F)
    return SimVPFiLM(cond_dim(cfg["cond"]), **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.steps:
        cfg["steps"] = a.steps
    split = json.load(open(ROOT / cfg["split"]))
    run = Path(a.out) if a.out else RUNS / f"{cfg['name']}_s{a.seed}"
    run.mkdir(parents=True, exist_ok=True)
    json.dump({**cfg, "seed": a.seed}, open(run / "config.json", "w"), indent=1)
    seed_all(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("host", os.uname().nodename, "device", dev, torch.cuda.get_device_name() if dev.type == "cuda" else "")
    # bf16 autocast on Ampere+, fp16 + GradScaler on older GPUs (e.g. 2080 Ti)
    amp_dtype = torch.bfloat16 if dev.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    use_amp = dev.type == "cuda"
    print("amp dtype", amp_dtype)

    norm = get_norm(split, CACHE / f"norm_{Path(cfg['split']).stem}.json")
    save_norm(norm, run / "norm.json")
    train_ds = EventWindows(CACHE, split["train"], norm, cfg["cond"], stride=1, seed=a.seed,
                            cond_format=cfg.get("cond_format", "flat"))
    val_ds = EventWindows(CACHE, split["val"], norm, cfg["cond"], stride=5, seed=1000,
                          max_windows=cfg.get("max_val_windows", 4000),
                          cond_format=cfg.get("cond_format", "flat"))
    test_ds = EventWindows(CACHE, split["test"], norm, cfg["cond"], stride=5, seed=2000,
                           cond_format=cfg.get("cond_format", "flat"))
    print(f"windows train {len(train_ds)} val {len(val_ds)} test {len(test_ds)}")

    model = make_model(cfg).to(dev)
    n_par = count_params(model)
    n_film = count_params(model.film) + sum(count_params(m) for m in (getattr(model, "cenc", None),
                                                                    getattr(model, "xattn", None)) if m is not None)
    print(f"params total {n_par / 1e6:.2f}M, FiLM {n_film / 1e6:.3f}M ({100 * n_film / n_par:.1f}%)")
    bs, steps = cfg["batch"], cfg["steps"]

    if not a.eval_only and not (run / "model.pt").exists():
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 0.05))
        warm = cfg.get("warmup", 500)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
        start = 0
        ck = run / "ckpt.pt"
        if ck.exists():  # resume after preemption
            st = torch.load(ck, map_location=dev)
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            start = st["step"]
            print("resumed at step", start)
        # sampler stream depends only on (seed, resume step) -> reproducible without preemption
        g = torch.Generator().manual_seed(a.seed * 1_000_003 + start)
        dl = DataLoader(train_ds, batch_size=bs,
                        sampler=RandomSampler(train_ds, True, (steps - start) * bs, generator=g),
                        num_workers=cfg.get("workers", 8), pin_memory=True, drop_last=True,
                        persistent_workers=True, prefetch_factor=4)
        log = open(run / "log.csv", "a")
        if start == 0:
            log.write("step,loss,lr,sec\n")
        model.train()
        t0, run_loss = time.time(), 0.0
        for step, bt in enumerate(dl, start=start):
            x = torch.log1p(bt["x"].to(dev, non_blocking=True).float())
            y = bt["y"].to(dev, non_blocking=True).float()
            c = bt["c"].to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logr = model(x, c)
            logr = logr.float().clamp(-12, 8)
            loss = (torch.exp(logr) - y * logr).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item()
            if (step + 1) % 100 == 0:
                log.write(f"{step + 1},{run_loss / 100:.5f},{sched.get_last_lr()[0]:.2e},{time.time() - t0:.0f}\n")
                log.flush()
                if (step + 1) % 1000 == 0:
                    print(f"step {step + 1} loss {run_loss / 100:.5f} {time.time() - t0:.0f}s", flush=True)
                run_loss = 0.0
            if (step + 1) % 2000 == 0 and step + 1 < steps:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "step": step + 1}, ck)
        torch.save(model.state_dict(), run / "model.pt")
        ck.unlink(missing_ok=True)
    else:
        model.load_state_dict(torch.load(run / "model.pt", map_location=dev))

    model.eval()

    def predict(bt):
        x = torch.log1p(bt["x"].to(dev, non_blocking=True).float())
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            return torch.exp(model(x, bt["c"].to(dev)).float().clamp(-12, 8))

    ev_val = evaluate(predict, val_ds, dev)
    ti = best_tau(ev_val)
    ev_test = evaluate(predict, test_ds, dev)
    np.savez_compressed(run / "eval_val.npz", **ev_val, tau_idx=ti, taus=TAUS)
    np.savez_compressed(run / "eval_test.npz", **ev_test, tau_idx=ti, taus=TAUS,
                        seq_names=np.array(split["test"]))
    iou = (ev_test["inter"][..., ti] / np.maximum(ev_test["union"][..., ti], 1)).mean()
    summ = {"run": run.name, "params": n_par, "film_params": n_film, "tau": float(TAUS[ti]),
            "test_iou": float(iou), "test_mse": float(ev_test["mse"].mean()),
            "test_nll": float(ev_test["nll"].mean())}
    json.dump(summ, open(run / "summary.json", "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
