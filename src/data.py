"""Windowed dataset over the per-sequence cache (see preprocess.py).

A window starting at bin s uses bins s..s+9 as input (100 ms) and s+10..s+14 as target (50 ms).
Conditioning variants (cond=...):
  none   : zeros of C's width (run A; identical architecture/params, FiLM sees a constant)
  imu    : past IMU (10 bins x 4 samples x 6)                               (run B)
  imu_jt : past IMU + past joint angles and velocities (10 x 24)            (run C)
  future : imu_jt + joint ANGLES ONLY for the 5 target bins (5 x 12)        (run D)
  shuf   : imu_jt features taken from a random other window (>=1 s away)    (run E)
Token format (cond_format="tokens", conditioning v2): the same information as a (15, 48) array,
one row per bin of the window: rows 0-9 = [imu 4x6 | q 12 | dq 12] of the input bins, rows 10-14 =
[0 | future q 12 | 0] (run D only). Fields a run does not get are zeros, so every run has the
same shape and the model the same parameters.
The past proprio of window s ends at the end of bin s+9, the same instant as the last input
event bin, so nothing from the target period leaks in, except run D's future joint angles.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

IN_BINS, OUT_BINS = 10, 5
WIN = IN_BINS + OUT_BINS
COND_DIMS = {"none": IN_BINS * 48, "imu": IN_BINS * 24, "imu_jt": IN_BINS * 48, "shuf": IN_BINS * 48,
             "future": IN_BINS * 48 + OUT_BINS * 12}


TOK_F = 48


def cond_dim(cond):
    return COND_DIMS[cond]


class Seq:
    def __init__(self, root: Path):
        self.root = root
        self.meta = json.loads((root / "meta.json").read_text())
        self.ev = np.load(root / "events.npy", mmap_mode="r")
        p = np.load(root / "proprio.npz")
        self.imu, self.q, self.dq = p["imu"], p["q"], p["dq"]
        self.strike_dt, self.gait = p["strike_dt"], p["gait"]
        self.T = self.ev.shape[0]


def compute_norm(seqs):
    """Per-channel mean/std over the given (training) sequences only."""
    imu = np.concatenate([s.imu.reshape(-1, 6) for s in seqs])
    q = np.concatenate([s.q for s in seqs])
    dq = np.concatenate([s.dq for s in seqs])
    f = lambda a: (a.mean(0).astype(np.float32), (a.std(0) + 1e-6).astype(np.float32))  # noqa: E731
    return {"imu": f(imu), "q": f(q), "dq": f(dq)}


def save_norm(norm, path):
    json.dump({k: [v[0].tolist(), v[1].tolist()] for k, v in norm.items()}, open(path, "w"))


def load_norm(path):
    d = json.load(open(path))
    return {k: (np.array(v[0], np.float32), np.array(v[1], np.float32)) for k, v in d.items()}


class EventWindows(Dataset):
    def __init__(self, cache_root, names, norm, cond="none", stride=5, seed=0, max_windows=None,
                 cond_format="flat"):
        self.seqs = [Seq(Path(cache_root) / n) for n in names]
        self.norm, self.cond, self.seed, self.cond_format = norm, cond, seed, cond_format
        idx = []
        for si, s in enumerate(self.seqs):
            for st in range(0, s.T - WIN + 1, stride):
                idx.append((si, st))
        self.idx = np.array(idx, dtype=np.int64)
        if max_windows and len(self.idx) > max_windows:
            r = np.random.default_rng(seed).choice(len(self.idx), max_windows, replace=False)
            self.idx = self.idx[np.sort(r)]
        # run E: fixed random partner window per index (same sequence, >= 1 s away)
        rng = np.random.default_rng(seed + 12345)
        part = np.empty(len(self.idx), np.int64)
        for i, (si, st) in enumerate(self.idx):
            T = self.seqs[si].T
            for _ in range(100):
                o = int(rng.integers(0, T - WIN + 1))
                if abs(o - st) >= 100:
                    break
            part[i] = o
        self.partner = part

    def __len__(self):
        return len(self.idx)

    def _past(self, s, st):
        n = self.norm
        imu = (s.imu[st:st + IN_BINS] - n["imu"][0]) / n["imu"][1]  # (10,4,6)
        q = (s.q[st:st + IN_BINS] - n["q"][0]) / n["q"][1]
        dq = (s.dq[st:st + IN_BINS] - n["dq"][0]) / n["dq"][1]
        return imu.reshape(-1), np.concatenate([q, dq], 1).reshape(-1)

    def cond_vec(self, i):
        si, st = self.idx[i]
        s = self.seqs[si]
        c = self.cond
        if c == "none":
            return np.zeros(COND_DIMS["none"], np.float32)  # same width as C/E: identical params
        if c == "shuf":
            st = self.partner[i]
        imu, jt = self._past(s, st)
        if c == "imu":
            return imu.astype(np.float32)
        v = np.concatenate([imu, jt])
        if c == "future":
            qf = (s.q[st + IN_BINS:st + WIN] - self.norm["q"][0]) / self.norm["q"][1]  # angles only
            v = np.concatenate([v, qf.reshape(-1)])
        return v.astype(np.float32)

    def cond_tokens(self, i):
        si, st = self.idx[i]
        s, c, n = self.seqs[si], self.cond, self.norm
        tok = np.zeros((WIN, TOK_F), np.float32)
        if c == "none":
            return tok
        src = self.partner[i] if c == "shuf" else st
        tok[:IN_BINS, :24] = ((s.imu[src:src + IN_BINS] - n["imu"][0]) / n["imu"][1]).reshape(IN_BINS, 24)
        if c == "imu":
            return tok
        tok[:IN_BINS, 24:36] = (s.q[src:src + IN_BINS] - n["q"][0]) / n["q"][1]
        tok[:IN_BINS, 36:48] = (s.dq[src:src + IN_BINS] - n["dq"][0]) / n["dq"][1]
        if c == "future":  # joint ANGLES only for the target bins; never future IMU, velocities or events
            tok[IN_BINS:, 24:36] = (s.q[st + IN_BINS:st + WIN] - n["q"][0]) / n["q"][1]
        return tok

    def __getitem__(self, i):
        si, st = self.idx[i]
        s = self.seqs[si]
        ev = torch.from_numpy(np.array(s.ev[st:st + WIN]))  # copy out of read-only memmap
        return {"x": ev[:IN_BINS], "y": ev[IN_BINS:],
                "c": torch.from_numpy(self.cond_tokens(i) if self.cond_format == "tokens" else self.cond_vec(i)),
                "strike_dt": torch.from_numpy(s.strike_dt[st + IN_BINS:st + WIN].copy()),
                "gait": torch.from_numpy(s.gait[st + IN_BINS:st + WIN].astype(np.int64)),
                "seq": int(si), "start": int(st)}
