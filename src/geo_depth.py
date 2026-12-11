"""Phase 5: full geometric baseline: rotation (gyro) + translation (leg odometry) + depth (RealSense).

Like src/geo_baseline.py, each input bin is warped to each target bin's time and the warped bins are
averaged, but the warp now models the camera's translation and per-pixel depth:
    X_src = R(src<-tgt) X_tgt + s_T * d(src->tgt),   X_tgt = Z(pixel) * ray(pixel)
- R: integrated VectorNav gyro (as in geo_baseline.py).
- d: integrated camera-frame velocity from leg odometry. Body velocity = minus the velocity of the stance
  feet (the two lowest feet by sagittal forward kinematics) relative to the body, including the
  omega x r term; rotated into the camera frame with the CEAR extrinsics.
- Z: CEAR's RealSense depth registered to the event camera (depth/*_depth_event.png, mm), the frame
  nearest the end of the input window (downloaded at ~5 Hz by scripts/download_cear.py --depth-every 6),
  pooled to 160x120 by the median of valid pixels; holes are filled with the nearest valid depth.
Variants: causal (velocity and angular rate held at their last past values) and oracle (true future).
The translation sign s_T is checked on val like the rotation sign.

usage: python src/geo_depth.py      -> runs/baseline_geodepth_{causal,oracle}_split/
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt, uniform_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cear_io import DATA_ROOT, OFFSET_US, load_imu, load_joints  # noqa: E402
from data import IN_BINS, OUT_BINS, WIN  # noqa: E402
from footstrike import leg_fk_sagittal  # noqa: E402
from geo_baseline import DT, SUB, GeoPredictor, GyroWindows, camera, distort, rodrigues  # noqa: E402
from preprocess import H, W  # noqa: E402
from train import CACHE, ROOT, RUNS, TAUS, best_tau, evaluate, get_norm  # noqa: E402

HIP_X = np.array([0.19, 0.19, -0.19, -0.19])  # FR FL HR HL hip x offsets from body centre (m), Mini Cheetah


def leg_odometry(seq):
    """Camera-frame velocity (m/s) at the 2.5 ms IMU sub-sample grid of the cached bins: centred and causal."""
    jt, imu = load_joints(DATA_ROOT / seq), load_imu(DATA_ROOT / seq)
    feet = leg_fk_sagittal(jt["q"])  # (N,4,2) x fwd, z up, relative to hip
    t = jt["t"].astype(np.float64)
    px = feet[..., 0] + HIP_X
    pz = feet[..., 1]
    stance = np.argsort(pz, 1)[:, :2]  # two lowest feet
    r = np.arange(len(t))[:, None]
    # body-frame angular rate (x fwd, y left, z up) from the IMU (x fwd, y right, z down)
    g = np.stack([np.interp(t, imu["t"], imu["gyro"][:, k]) for k in range(3)], 1)
    wy = -g[:, 1][:, None]

    def body_vel(dpx, dpz, dtt):
        """Per-leg body velocity if that leg is in stance, averaged over the two stance legs."""
        vx = -dpx / dtt[:, None] - wy * pz
        vz = -dpz / dtt[:, None] + wy * px
        vx, vz = vx[r, stance].mean(1), vz[r, stance].mean(1)
        return np.stack([vx, np.zeros_like(vx), vz], 1)  # body frame

    sec = t / 1e6
    v_c = uniform_filter1d(body_vel(np.gradient(px, axis=0), np.gradient(pz, axis=0), np.gradient(sec)), 5, axis=0)
    dtb = np.r_[1e-2, np.diff(sec)]
    vb = body_vel(np.r_[np.zeros((1, 4)), np.diff(px, axis=0)], np.r_[np.zeros((1, 4)), np.diff(pz, axis=0)], dtb)
    v_b = np.zeros_like(vb)
    a = 0.3  # causal EMA (~30 ms)
    for i in range(len(vb)):
        v_b[i] = vb[i] if i == 0 else a * vb[i] + (1 - a) * v_b[i - 1]
    # body (x fwd, y left, z up) -> IMU (x fwd, y right, z down) -> camera
    flip = np.array([1.0, -1.0, -1.0])
    _, R_ei = camera()
    to_cam = lambda v: (v * flip) @ R_ei.T  # noqa: E731
    p = np.load(CACHE / seq / "proprio.npz")
    sub = (p["t_bins"][:, None] + np.array([2500, 5000, 7500, 10000])[None]).ravel()
    i_c = np.clip(np.searchsorted(t, sub), 0, len(t) - 1)  # nearest-after for centred
    i_b = np.clip(np.searchsorted(t, sub, side="right") - 1, 0, len(t) - 1)  # last past sample for causal
    T = len(p["t_bins"])
    return to_cam(v_c[i_c]).reshape(T, SUB, 3).astype(np.float32), to_cam(v_b[i_b]).reshape(T, SUB, 3).astype(np.float32)


@lru_cache(maxsize=4096)
def depth_map(path):
    d = np.asarray(Image.open(path), np.float32) / 1000.0  # mm -> m
    if d.ndim == 3:
        d = d[..., 0]
    h, w = d.shape
    d = d.reshape(H, h // H, W, w // W).transpose(0, 2, 1, 3).reshape(H, W, -1)
    d = np.where(d > 0.1, d, np.nan)
    z = np.nanmedian(d, -1)
    bad = ~np.isfinite(z)
    if bad.all():
        return None
    if bad.any():
        idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
        z = z[tuple(idx)]
    return z.astype(np.float32)


class DepthWindows(GyroWindows):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.vel, self.dep = {}, {}
        for si, s in enumerate(self.seqs):
            name = s.root.name
            self.vel[si] = leg_odometry(name)
            files = sorted((DATA_ROOT / name / "depth_event").glob("*_depth_event.png"))
            ts = np.array([int(f.name.split("_")[0]) for f in files], np.int64) + OFFSET_US["joint"]  # RealSense clock
            self.dep[si] = (ts, files)
        self.t_bins = [np.load(CACHE / s.root.name / "proprio.npz")["t_bins"] for s in self.seqs]

    def __getitem__(self, i):
        d = super().__getitem__(i)
        si, st = self.idx[i]
        vc, vb = self.vel[si]
        d["vel_c"] = torch.from_numpy(vc[st:st + WIN])
        d["vel_b"] = torch.from_numpy(vb[st:st + WIN])
        ts, files = self.dep[si]
        z = None
        if len(ts):
            t_end = self.t_bins[si][st + IN_BINS]
            j = int(np.argmin(np.abs(ts - t_end)))
            if abs(ts[j] - t_end) < 300_000:
                z = depth_map(str(files[j]))
        d["depth"] = torch.from_numpy(z if z is not None else np.full((H, W), np.nan, np.float32))
        return d


class GeoDepthPredictor(GeoPredictor):
    def __init__(self, dev, mode="causal", sign=1.0, tsign=1.0, use_trans=True):
        super().__init__(dev, mode, sign)
        self.tsign, self.use_trans = tsign, use_trans

    def __call__(self, bt):
        x = bt["x"].to(self.dev).float()
        g = bt["gyro"].to(self.dev)
        B = x.shape[0]
        w = g.reshape(B, WIN * SUB, 3) @ self.R_ei.T
        v = (bt["vel_b"] if self.mode == "causal" else bt["vel_c"]).to(self.dev).reshape(B, WIN * SUB, 3)
        if self.mode == "causal":
            w[:, IN_BINS * SUB:] = w[:, IN_BINS * SUB - 1:IN_BINS * SUB]
            v = v.clone()
            v[:, IN_BINS * SUB:] = v[:, IN_BINS * SUB - 1:IN_BINS * SUB]
        z0 = torch.zeros(B, 1, 3, device=self.dev)
        cw = torch.cat([z0, torch.cumsum(w * DT, 1)], 1)
        cv = torch.cat([z0, torch.cumsum(v * DT, 1)], 1)
        ctr = lambda c, b: c[:, b * SUB + SUB // 2]  # noqa: E731
        th = self.sign * (torch.stack([ctr(cw, IN_BINS + h) for h in range(OUT_BINS)], 1)[:, :, None]
                          - torch.stack([ctr(cw, i) for i in range(IN_BINS)], 1)[:, None])
        dd = (torch.stack([ctr(cv, IN_BINS + h) for h in range(OUT_BINS)], 1)[:, :, None]
              - torch.stack([ctr(cv, i) for i in range(IN_BINS)], 1)[:, None])  # (B,5,10,3) metres moved
        R = rodrigues(th)
        Z = bt["depth"].to(self.dev)
        Z = torch.where(torch.isfinite(Z), Z, torch.full_like(Z, 3.0))[:, None, None, :, :, None]  # 3 m fallback
        X = torch.einsum("bhiac,yxc->bhiyxa", R, self.rays * 1.0)[:, :, :, :, :] * Z
        if self.use_trans:
            X = X + self.tsign * dd[:, :, :, None, None, :]
        z = X[..., 2].clamp_min(1e-3)
        fx, fy, cx, cy, k1, k2, p1, p2 = self.cam
        xd, yd = distort(X[..., 0] / z, X[..., 1] / z, k1, k2, p1, p2)
        u, vv = xd * fx + cx, yd * fy + cy
        grid = torch.stack([(u + 0.5) / 320 * 2 - 1, (vv + 0.5) / 240 * 2 - 1], -1).reshape(B * OUT_BINS * IN_BINS, H, W, 2)
        src = x[:, None].expand(B, OUT_BINS, IN_BINS, 2, H, W).reshape(-1, 2, H, W)
        warped = F.grid_sample(src, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        valid = F.grid_sample(torch.ones_like(src[:, :1]), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        warped = warped.reshape(B, OUT_BINS, IN_BINS, 2, H, W)
        valid = valid.reshape(B, OUT_BINS, IN_BINS, 1, H, W)
        pred = warped.sum(2) / valid.sum(2).clamp_min(1e-3)
        return torch.where(valid.sum(2) > 0.5, pred, x.mean(1, keepdim=True).expand_as(pred))


def main():
    split = json.load(open(ROOT / "configs/split.json"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm = get_norm(split, CACHE / "norm_split.json")
    val_ds = DepthWindows(CACHE, split["val"], norm, "none", stride=5, seed=1000, max_windows=4000)
    test_ds = DepthWindows(CACHE, split["test"], norm, "none", stride=5, seed=2000)
    cov = np.mean([np.isfinite(test_ds[int(i)]["depth"].numpy()).any() for i in range(0, len(test_ds), 50)])
    print(f"test windows with depth: {cov:.2f}", flush=True)
    for mode in ("causal", "oracle"):
        best = None
        for tsign in (1.0, -1.0):
            ev = evaluate(GeoDepthPredictor(dev, mode, 1.0, tsign), val_ds, dev, workers=4)
            nll = float(ev["nll"].mean())
            print(f"{mode} tsign {tsign:+.0f}: val NLL {nll:.4f} MSE {ev['mse'].mean():.4f}", flush=True)
            if best is None or nll < best[0]:
                best = (nll, tsign, ev)
        ev0 = evaluate(GeoDepthPredictor(dev, mode, 1.0, 1.0, use_trans=False), val_ds, dev, workers=4)
        print(f"{mode} rotation-only with same pipeline: val NLL {ev0['nll'].mean():.4f}", flush=True)
        _, tsign, ev_val = best
        run = RUNS / f"baseline_geodepth_{mode}_split"
        run.mkdir(parents=True, exist_ok=True)
        ti = best_tau(ev_val)
        ev = evaluate(GeoDepthPredictor(dev, mode, 1.0, tsign), test_ds, dev, workers=4)
        np.savez_compressed(run / "eval_val.npz", **ev_val, tau_idx=ti, taus=TAUS)
        np.savez_compressed(run / "eval_test.npz", **ev, tau_idx=ti, taus=TAUS, seq_names=np.array(split["test"]))
        iou = (ev["inter"][..., ti] / np.maximum(ev["union"][..., ti], 1)).mean()
        s = {"run": run.name, "tsign": tsign, "tau": float(TAUS[ti]), "test_iou": float(iou),
             "test_mse": float(ev["mse"].mean()), "test_nll": float(ev["nll"].mean()), "depth_coverage": float(cov)}
        json.dump(s, open(run / "summary.json", "w"), indent=1)
        print(json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
