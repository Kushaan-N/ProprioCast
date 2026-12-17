"""Phase 6 fix for weakness 3: score feature tracks against ground-truth camera motion, and test cleaners aimed at
impact events only.

Ground truth: CEAR's published Faster-LIO poses (FasterLIO.txt, 10 Hz;
downloaded from the CEAR website's GT_pose folders into $W/gt/). They exist for 9 of the 14 test sequences
(none for home2_well-lit_{comb,trot}, kitchen_hdr_comb, kitchen_well-lit_{comb,trot}).

For each pair of consecutive GT poses (about 100 ms apart) and each track alive at the first pose:
  - the tracker's position at both pose times is taken from the frame whose centre time is nearest (frames are the
    30 ms accumulations of src/p6_tracking.py; centre = middle of the 3 bins); poses are interpolated to that
    centre time (slerp / linear, < 5 ms),
  - depth at the start pixel comes from the nearest RealSense depth frame registered to the event camera
    (depth_event, within 60 ms; 3x3 median, valid > 0.1 m),
  - the point is back-projected, moved with the GT relative pose and re-projected (DVXplorer intrinsics and radtan
    distortion). Frame and timing were checked against the gyro (scratch diagnostic, logged in LOG.md): the poses
    are T_world_imu of the VectorNav frame (not the LiDAR frame), so the camera pose is T_world_imu @ inv(T_event_imu);
    the pose timestamps lag the IMU-aligned clock by tens of ms, so each sequence's lag is estimated as the shift in
    [-60, +20] ms (5 ms grid) that best matches GT relative rotations over each interval to the integrated gyro,
    and written to gt_lag.json. Both pose conventions (pose and its inverse) are stored;
    the analysis keeps the one with the lower median error on raw-event tracks.
Error = distance (px, 160x120 grid) between the tracked and the GT-predicted end position. Static scene assumed.

Conditions per predictor (thresholds from results/phase6/tracking/val_choice.json; nothing tuned on test):
  raw, sub, mask@thr, keep@thr (as in src/p6_tracking.py), and two impact-targeted cleaners for B and C:
  gate      : mask@thr applied only in bins 0-30 ms after an IMU footstrike, raw events elsewhere
  bodydiff  : max(y - max(lam_X - lam_A, 0), 0) with A the same-seed events-only model: remove only the events the
              body signal adds to the events-only prediction
Output: results/phase6/tracking_gt/<pred>.npz with one row per (track, GT interval).

usage: python src/p6_tracking_gt.py --pred raw|A_s0|...|geo_causal
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import IN_BINS  # noqa: E402
from p6_tracking import FB_MAX, LK, MAXF, MINF, PRED, clean  # noqa: E402
from train import CACHE  # noqa: E402

W_ = Path("/scratch4/workspace/knaskar_umass_edu-proprio")
GT, CAL, RAW = W_ / "gt", W_ / "calib", W_ / "raw"
OUT = ROOT / "results/phase6/tracking_gt"
VAL = json.load(open(ROOT / "results/phase6/tracking/val_choice.json"))


def thr(fam, kind):
    return float(VAL[f"{fam}:{kind}"]["chosen"].split("@")[1])


def frames(counts):
    T = len(counts)
    acc = np.zeros_like(counts)
    for k in range(3):
        acc[k:] += counts[:T - k] if k else counts
    img = np.clip(np.log1p(acc) / np.log1p(6.0), 0, 1)
    return np.stack([cv2.GaussianBlur((f * 255).astype(np.uint8), (5, 5), 1.0) for f in img])


def track_ids(counts, want):
    """Same tracker as p6_tracking.track, with track ids. Returns {frame: (ids, xy)} for frames in `want`."""
    img = frames(counts)
    T, H, W = img.shape
    pts, ids, nid, out = np.zeros((0, 1, 2), np.float32), np.zeros(0, np.int64), 0, {}
    for t in range(1, T):
        prev, cur = img[t - 1], img[t]
        if len(pts) < MINF:
            mask = np.full((H, W), 255, np.uint8)
            for p in pts[:, 0]:
                cv2.circle(mask, (int(p[0]), int(p[1])), 6, 0, -1)
            new = cv2.goodFeaturesToTrack(prev, MAXF - len(pts), 0.05, 6, mask=mask, blockSize=5)
            if new is not None:
                pts = np.concatenate([pts, new.astype(np.float32)])
                ids = np.r_[ids, nid + np.arange(len(new))]
                nid += len(new)
        if t - 1 in want:  # positions in frame t-1 (before this step), after top-up
            out[t - 1] = (ids.copy(), pts[:, 0].copy())
        if len(pts) == 0:
            continue
        nxt, s1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, **LK)
        back, s2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, nxt, None, **LK)
        fb = np.linalg.norm((back - pts)[:, 0], axis=1)
        inside = (nxt[:, 0, 0] >= 0) & (nxt[:, 0, 0] < W) & (nxt[:, 0, 1] >= 0) & (nxt[:, 0, 1] < H)
        ok = (s1[:, 0] == 1) & (s2[:, 0] == 1) & (fb < FB_MAX) & inside
        pts, ids = nxt[ok], ids[ok]
    if T - 1 in want:
        out[T - 1] = (ids.copy(), pts[:, 0].copy())
    return out


def camera():
    c = yaml.safe_load(open(CAL / "dvxplorer_lite.yaml"))["cam"]
    fx, fy, cx, cy = c["intrinsics"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
    dist = np.array(c["distortion_coeffs"], np.float64)
    T_ei = np.array(yaml.safe_load(open(CAL / "event_imu.yaml"))["T_event_imu"], np.float64)
    return K, dist, T_ei


LAGS_US = np.arange(-60_000, 20_001, 5_000)


def gt_lag(seq, t, R):
    """Shift (us) to ADD to GT timestamps so GT relative rotations best match the integrated gyro (IMU frame)."""
    from cear_io import DATA_ROOT, load_imu
    imu = load_imu(DATA_ROOT / seq)
    ti, g = imu["t"].astype(np.int64), imu["gyro"].astype(np.float64)
    dt = np.r_[np.diff(ti), 0] / 1e6
    cs = np.r_[np.zeros((1, 3)), np.cumsum(g * dt[:, None], 0)]  # small-angle integral of omega
    rel = np.array([(R[i].inv() * R[i + 1]).as_rotvec() for i in range(len(t) - 1)])
    good = np.diff(t) < 150_000
    err = []
    for lag in LAGS_US:
        a = np.searchsorted(ti, t[:-1] - lag)
        b = np.searchsorted(ti, t[1:] - lag)
        v = cs[np.clip(b, 0, len(cs) - 1)] - cs[np.clip(a, 0, len(cs) - 1)]
        err.append(np.sqrt(((v - rel)[good] ** 2).sum(1).mean()))
    k = int(np.argmin(err))
    return int(-LAGS_US[k]), float(np.degrees(err[k])), float(np.degrees(err[list(LAGS_US).index(0)]))


def load_gt(seq):
    a = np.loadtxt(GT / f"{seq}__FasterLIO.txt", comments="#")
    t = (a[:, 0] * 1e6).round().astype(np.int64)
    o = np.argsort(t)
    t, p, R = t[o], a[o, 1:4], Rotation.from_quat(a[o, 4:8])
    lag, e_best, e0 = gt_lag(seq, t, R)
    f = GT / "gt_lag.json"
    try:
        d = json.load(open(f))
    except (FileNotFoundError, json.JSONDecodeError):
        d = {}
    d[seq] = {"shift_added_to_gt_us": lag, "rot_rmse_deg_at_shift": e_best, "rot_rmse_deg_unshifted": e0}
    try:
        json.dump(d, open(f, "w"), indent=1)
    except OSError:
        pass
    return t + lag, p, R


def pose_at(gt, tq):
    t, p, R = gt
    sl = Slerp(t.astype(np.float64), R)
    tq = np.clip(tq, t[0], t[-1]).astype(np.float64)
    T = np.tile(np.eye(4), (len(tq), 1, 1))
    T[:, :3, :3] = sl(tq).as_matrix()
    T[:, :3, 3] = np.stack([np.interp(tq, t, p[:, k]) for k in range(3)], 1)
    return T


def depth_index(seq):
    fs = sorted((RAW / seq / "depth_event").glob("*_depth_event.png"))
    return np.array([int(f.name.split("_")[0]) for f in fs], np.int64), fs


def run_seq(seq, conds, K, dist, T_ei):
    gt = load_gt(seq)
    z = np.load(CACHE / seq / "proprio.npz")
    tb = z["t_bins"].astype(np.int64)
    b0 = IN_BINS
    T = len(tb) - b0
    centre = tb[b0:] - 5_000  # frame t (bins t-2..t) centre = middle of bin t-1 = t_bins[t] - 5 ms
    j = np.searchsorted(centre, gt[0])
    j = np.clip(j, 1, T - 1)
    j = np.where(np.abs(centre[j - 1] - gt[0]) < np.abs(centre[j] - gt[0]), j - 1, j)
    good = np.abs(centre[j] - gt[0]) <= 5_000
    fr = j[good]
    pairs = [(a, b) for a, b in zip(fr[:-1], fr[1:]) if 0 < centre[b] - centre[a] <= 150_000 and a >= 3]
    want = {f for pr in pairs for f in pr}
    Tw = pose_at(gt, centre[sorted(want)])
    Tw = dict(zip(sorted(want), Tw))
    T_le = np.linalg.inv(T_ei)  # imu <- event camera (name kept for the code below)
    dt_idx, dfiles = depth_index(seq)
    strikes = np.sort(z["strikes"].astype(np.int64))
    rows = []
    cache_d = {}
    for name, counts in conds:
        pos = track_ids(counts, want)
        for a, b in pairs:
            ia, xa = pos.get(a, (np.zeros(0, np.int64), np.zeros((0, 2))))
            ib, xb = pos.get(b, (np.zeros(0, np.int64), np.zeros((0, 2))))
            if len(ia) == 0:
                continue
            k = np.argmin(np.abs(dt_idx - centre[a]))
            if abs(dt_idx[k] - centre[a]) > 60_000:
                continue
            if k not in cache_d:
                d = np.asarray(Image.open(dfiles[k]), np.float32)
                cache_d[k] = (d[..., 0] if d.ndim == 3 else d) / 1000.0
            D = cache_d[k]
            h, w = D.shape
            full = 2.0 * xa + 0.5  # 160x120 grid -> full-res pixel coords
            u = np.clip(full[:, 0].round().astype(int), 1, w - 2)
            v = np.clip(full[:, 1].round().astype(int), 1, h - 2)
            nb = np.stack([D[v + dv, u + du] for dv in (-1, 0, 1) for du in (-1, 0, 1)], 1)
            nb = np.where(nb > 0.1, nb, np.nan)
            with np.errstate(all="ignore"):
                zz = np.nanmedian(nb, 1)
            ok = np.isfinite(zz)
            if not ok.any():
                continue
            und = cv2.undistortPoints(full[ok].reshape(-1, 1, 2), K, dist)[:, 0]
            X = np.c_[und * zz[ok, None], zz[ok]]
            Ta, Tb = Tw[a] @ T_le, Tw[b] @ T_le  # world <- camera under convention 1 (pose = T_world_imu)
            Ta2, Tb2 = np.linalg.inv(Tw[a]) @ T_le, np.linalg.inv(Tw[b]) @ T_le  # convention 2 (pose inverted)
            preds = []
            for A_, B_ in ((Ta, Tb), (Ta2, Tb2)):
                M = np.linalg.inv(B_) @ A_
                Xb = X @ M[:3, :3].T + M[:3, 3]
                front = Xb[:, 2] > 0.05
                pp, _ = cv2.projectPoints(Xb.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
                pp = (pp[:, 0] - 0.5) / 2.0
                pp[~front] = np.nan
                preds.append(pp)
            idx_b = {i: n for n, i in enumerate(ib)}
            end = np.full((ok.sum(), 2), np.nan)
            for n, i in enumerate(ia[ok]):
                if i in idx_b:
                    end[n] = xb[idx_b[i]]
            ns = int(((strikes >= centre[a]) & (strikes < centre[b])).sum())
            rows.append(np.c_[np.full(ok.sum(), a), np.full(ok.sum(), b), np.full(ok.sum(), ns), zz[ok],
                              xa[ok], end, preds[0], preds[1]])
        print(seq, name, "done", flush=True)
        yield name, rows
        rows = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--seqs", nargs="*", default=None, help="smoke test: subset of sequences")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out = Path(a.out) if a.out else OUT / f"{a.pred}.npz"
    if out.exists():
        print("exists", out)
        return
    K, dist, T_ei = camera()
    names = json.load(open(ROOT / "configs/split.json"))["test"]
    seqs = [n for n in names if (GT / f"{n}__FasterLIO.txt").exists() and (a.seqs is None or n in a.seqs)]
    fam = a.pred.split("_s")[0] if a.pred != "geo_causal" else "geo"
    res = {}
    for seq in seqs:
        y = np.asarray(np.load(CACHE / seq / "events.npy", mmap_mode="r")[IN_BINS:], np.float32)
        conds = []
        if a.pred == "raw":
            conds.append(("raw", y.sum(1).astype(np.float16)))
        else:
            lam = np.nan_to_num(np.load(PRED / f"{a.pred}_test" / f"{seq}.npy")[IN_BINS:].astype(np.float32))
            conds += [("sub", clean(y, lam, "sub", None).sum(1).astype(np.float16)),
                      ("mask", clean(y, lam, "mask", thr(fam, "mask")).sum(1).astype(np.float16)),
                      ("keep", clean(y, lam, "keep", thr(fam, "keep")).sum(1).astype(np.float16))]
            if fam in ("B", "C"):
                sdt = np.load(CACHE / seq / "proprio.npz")["strike_dt"][IN_BINS:]
                near = ((sdt >= 0) & (sdt < 0.03))[:, None, None, None]
                m = clean(y, lam, "mask", thr(fam, "mask"))
                conds.append(("gate", np.where(near, m, y).sum(1).astype(np.float16)))
                seed = a.pred.split("_s")[1]
                lamA = np.nan_to_num(np.load(PRED / f"A_s{seed}_test" / f"{seq}.npy")[IN_BINS:].astype(np.float32))
                conds.append(("bodydiff", np.clip(y - np.clip(lam - lamA, 0, None), 0, None).sum(1).astype(np.float16)))
                del lamA
            del lam
        del y
        si = names.index(seq)
        for name, rows in run_seq(seq, conds, K, dist, T_ei):
            if rows:
                r = np.concatenate(rows)
                res.setdefault(name, []).append(np.c_[np.full(len(r), si), r])
    cols = ["seq", "fa", "fb", "n_strikes", "depth", "xa", "ya", "xb", "yb", "gt1x", "gt1y", "gt2x", "gt2y"]
    np.savez_compressed(out, cols=np.array(cols), names=np.array(names),
                        **{k: np.concatenate(v).astype(np.float32) for k, v in res.items()})


if __name__ == "__main__":
    main()
