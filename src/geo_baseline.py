"""Phase 5a: geometric (no learning) baseline from IMU rotation.

Each of the 10 input event bins is warped to each target bin's time with the pure-rotation homography
(K R K^-1, with the DVXplorer radtan distortion undone and re-applied), and the warped bins are averaged.
This is a motion-compensated version of the 'mean of inputs' baseline. Rotation = integral of the
VectorNav gyro, rotated into the event-camera frame with the CEAR extrinsics (configs/calib/).
No depth: translation is ignored (RealSense depth not downloaded; over <=150 ms the robot moves a few cm).

  geo_causal : future angular velocity = last gyro sample (uses only past IMU, like run B)
  geo_oracle : true future gyro (upper bound; uses future IMU, which no learned run gets)

The rotation sign convention is checked on the validation split (both signs evaluated, best NLL kept).

usage: python src/geo_baseline.py --split configs/split.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import IN_BINS, OUT_BINS, WIN, EventWindows  # noqa: E402
from preprocess import H, W  # noqa: E402
from train import CACHE, ROOT, RUNS, TAUS, best_tau, evaluate, get_norm  # noqa: E402

CAL = ROOT / "configs" / "calib"
SUB = 4  # IMU samples per 10 ms bin, at 2.5/5/7.5/10 ms (previous-sample hold, see preprocess.py)
DT = 0.0025


class GyroWindows(EventWindows):
    def __getitem__(self, i):
        d = super().__getitem__(i)
        si, st = self.idx[i]
        d["gyro"] = torch.from_numpy(self.seqs[si].imu[st:st + WIN, :, :3].astype(np.float32))  # (15,4,3) rad/s
        return d


def camera():
    c = yaml.safe_load(open(CAL / "dvxplorer_lite.yaml"))["cam"]
    fx, fy, cx, cy = c["intrinsics"]
    k1, k2, p1, p2 = c["distortion_coeffs"][:4]
    R_ei = np.array(yaml.safe_load(open(CAL / "event_imu.yaml"))["T_event_imu"])[:3, :3]
    return (fx, fy, cx, cy, k1, k2, p1, p2), R_ei


def distort(x, y, k1, k2, p1, p2):
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 * r2
    return x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y


def target_rays(cam):
    """Undistorted unit-depth rays of the 160x120 pooled pixel centres (full-res coordinates)."""
    fx, fy, cx, cy, k1, k2, p1, p2 = cam
    sx, sy = 320 / W, 240 / H
    u, v = np.meshgrid((np.arange(W) + 0.5) * sx - 0.5, (np.arange(H) + 0.5) * sy - 0.5)
    xd, yd = (u - cx) / fx, (v - cy) / fy
    x, y = xd.copy(), yd.copy()
    for _ in range(30):  # fixed-point undistortion
        dx, dy = distort(x, y, k1, k2, p1, p2)
        x, y = x + (xd - dx), y + (yd - dy)
    return np.stack([x, y, np.ones_like(x)], -1)  # (H,W,3)


def rodrigues(th):
    """th (...,3) rotation vectors -> (...,3,3)."""
    a = th.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    k = th / a
    K = torch.zeros(*th.shape[:-1], 3, 3, device=th.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - K.transpose(-1, -2)
    a = a[..., None]
    return torch.eye(3, device=th.device) + torch.sin(a) * K + (1 - torch.cos(a)) * K @ K


class GeoPredictor:
    def __init__(self, dev, mode="causal", sign=1.0):
        cam, R_ei = camera()
        self.cam, self.dev, self.mode, self.sign = cam, dev, mode, sign
        self.R_ei = torch.tensor(R_ei, dtype=torch.float32, device=dev)
        self.rays = torch.tensor(target_rays(cam), dtype=torch.float32, device=dev)

    def __call__(self, bt):
        x = bt["x"].to(self.dev).float()  # (B,10,2,H,W) counts
        g = bt["gyro"].to(self.dev)  # (B,15,4,3), imu frame
        B = x.shape[0]
        w = g.reshape(B, WIN * SUB, 3) @ self.R_ei.T  # camera-frame angular velocity per 2.5 ms
        if self.mode == "causal":
            w[:, IN_BINS * SUB:] = w[:, IN_BINS * SUB - 1:IN_BINS * SUB]  # hold last past sample
        # cumulative angle at sub-sample boundaries; sample k covers (k*DT, (k+1)*DT]
        cum = torch.cat([torch.zeros(B, 1, 3, device=self.dev), torch.cumsum(w * DT, 1)], 1)
        centre = lambda b: cum[:, b * SUB + SUB // 2]  # noqa: E731  bin centre
        src_t = torch.stack([centre(i) for i in range(IN_BINS)], 1)  # (B,10,3)
        tgt_t = torch.stack([centre(IN_BINS + h) for h in range(OUT_BINS)], 1)  # (B,5,3)
        th = self.sign * (tgt_t[:, :, None] - src_t[:, None])  # (B,5,10,3) small-angle rotation src<-tgt
        R = rodrigues(th)  # (B,5,10,3,3)
        r = torch.einsum("bhiac,yxc->bhiyxa", R, self.rays)  # source rays (B,5,10,H,W,3)
        z = r[..., 2].clamp_min(1e-3)
        fx, fy, cx, cy, k1, k2, p1, p2 = self.cam
        xd, yd = distort(r[..., 0] / z, r[..., 1] / z, k1, k2, p1, p2)
        u, v = xd * fx + cx, yd * fy + cy  # full-res pixel coords
        gx, gy = (u + 0.5) / 320 * 2 - 1, (v + 0.5) / 240 * 2 - 1  # align_corners=False normalised
        grid = torch.stack([gx, gy], -1).reshape(B * OUT_BINS * IN_BINS, H, W, 2)
        src = x[:, None].expand(B, OUT_BINS, IN_BINS, 2, H, W).reshape(-1, 2, H, W)
        warped = F.grid_sample(src, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        valid = F.grid_sample(torch.ones_like(src[:, :1]), grid, mode="bilinear", padding_mode="zeros",
                              align_corners=False)
        warped = warped.reshape(B, OUT_BINS, IN_BINS, 2, H, W)
        valid = valid.reshape(B, OUT_BINS, IN_BINS, 1, H, W)
        pred = warped.sum(2) / valid.sum(2).clamp_min(1e-3)  # mean over inputs that land in the image
        fallback = x.mean(1, keepdim=True).expand_as(pred)  # nothing lands: plain mean baseline
        return torch.where(valid.sum(2) > 0.5, pred, fallback)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="configs/split.json")
    a = ap.parse_args()
    split = json.load(open(ROOT / a.split))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm = get_norm(split, CACHE / f"norm_{Path(a.split).stem}.json")
    val_ds = GyroWindows(CACHE, split["val"], norm, "none", stride=5, seed=1000, max_windows=4000)
    test_ds = GyroWindows(CACHE, split["test"], norm, "none", stride=5, seed=2000)
    for mode in ("causal", "oracle"):
        best = None
        for sign in (1.0, -1.0):
            ev_val = evaluate(GeoPredictor(dev, mode, sign), val_ds, dev)
            nll = float(ev_val["nll"].mean())
            print(f"{mode} sign {sign:+.0f}: val NLL {nll:.4f}  MSE {ev_val['mse'].mean():.4f}", flush=True)
            if best is None or nll < best[0]:
                best = (nll, sign, ev_val)
        _, sign, ev_val = best
        run = RUNS / f"baseline_geo_{mode}_{Path(a.split).stem}"
        run.mkdir(parents=True, exist_ok=True)
        ti = best_tau(ev_val)
        ev = evaluate(GeoPredictor(dev, mode, sign), test_ds, dev)
        np.savez_compressed(run / "eval_val.npz", **ev_val, tau_idx=ti, taus=TAUS)
        np.savez_compressed(run / "eval_test.npz", **ev, tau_idx=ti, taus=TAUS,
                            seq_names=np.array(split["test"]))
        iou = (ev["inter"][..., ti] / np.maximum(ev["union"][..., ti], 1)).mean()
        s = {"run": run.name, "sign": sign, "tau": float(TAUS[ti]), "test_iou": float(iou),
             "test_mse": float(ev["mse"].mean()), "test_nll": float(ev["nll"].mean())}
        json.dump(s, open(run / "summary.json", "w"), indent=1)
        print(json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
