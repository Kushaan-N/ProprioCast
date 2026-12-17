"""Phase 6 fix for weakness 2: an independent, automatic moving-object labeller that does not use the event stream,
the forecasters, or my manual labels, and that works while the robot walks.

Per test sequence with Faster-LIO ground truth (9 of 14) and every-15th-frame RealSense RGB (~4 Hz):
 1. Detect objects in RGB with torchvision Faster R-CNN ResNet-50 FPN v2 (COCO weights), score >= 0.7.
 2. Attach 3D: the nearest depth frame registered to the event camera (depth_event, within 60 ms) gives a 3D
    point per event pixel; the points are mapped into the RGB image (CEAR T_event_rgb, RealSense intrinsics). Points
    in the central half of a box, within 0.5 m of their median depth, are the object; their median is its position
    and their event-pixel extent is its box on the 160x120 event grid.
 3. Move positions into the world frame with the Faster-LIO pose (T_world_imu, time-shifted as in src/p6_tracking_gt.py; CEAR T_event_imu) and link detections of the
    same class across consecutive RGB frames (<= 0.6 s apart, nearest within 1.5 m).
 4. Links must be unambiguous: mutual nearest neighbours, and the second-nearest same-class candidate at least
    twice as far (cluttered scenes, e.g. rows of chairs, otherwise mislink). A linked pair is MOVING if the world
    displacement is >= 0.25 m and the speed >= 0.5 m/s; STATIC if the displacement is < 0.10 m; else ambiguous.
 5. Only classes that move by themselves or are thrown (DYNAMIC, fixed a priori) can make a positive. Links of
    every other class (furniture, appliances, ...) are kept as a control: the fraction of them called MOVING is the
    motion test's false-mover rate (rgbdet_control.csv).
Window labels (same windows as the IMO scoring: stride 5, seed 2000), using the RGB pair that brackets the middle of
the window's 50 ms output:
  positive  : a MOVING pair inside the event view; boxes = union of its two event boxes, for all 5 output bins
  negative  : bracketing pair <= 0.6 s apart, no MOVING or ambiguous object
  (windows with an ambiguous object or without a bracketing pair are not labelled)
Each label also records the robot's GT speed (m/s) so results can be split into standing vs walking.
Thresholds were set from the physics of the setup before looking at any score, not tuned.

Outputs: results/phase6/real_imo/labels_rgbdet.json (same schema as labels.json),
         results/phase6/real_imo/rgbdet_tracks.csv (every linked pair), rgbdet_agreement.csv (vs my labels)

usage: python src/p6_imo_rgb_labels.py [smoke_seq ...]   (GPU job; a smoke run writes to $W/smoke/; PYTHONPATH must include $W/p6libs for torchvision, TORCH_HOME)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import IN_BINS, OUT_BINS  # noqa: E402
from geo_baseline import GyroWindows  # noqa: E402
from p6_tracking_gt import GT, load_gt, pose_at  # noqa: E402
from train import CACHE, get_norm  # noqa: E402

W_ = Path("/scratch4/workspace/knaskar_umass_edu-proprio")
CAL, RAW = W_ / "calib", W_ / "raw"
OUT = ROOT / "results/phase6/real_imo"
RS_OFFSET_US = 4611  # CEAR calibration page: Time_event = Time_RealSense + 0.004611 s
SCORE, MAXGAP, LINK = 0.7, 600_000, 1.5
MOVE_D, MOVE_V, STATIC_D = 0.25, 0.5, 0.10
DYNAMIC = {"person", "bicycle", "car", "motorcycle", "bus", "truck", "bird", "cat", "dog", "horse", "sports ball",
           "frisbee", "kite", "skateboard", "skis", "snowboard", "surfboard", "tennis racket", "baseball bat"}
COCO = ["__bg__", "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "N/A", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
        "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "N/A", "backpack", "umbrella", "N/A", "N/A",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
        "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "N/A", "wine glass", "cup", "fork",
        "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
        "donut", "cake", "chair", "couch", "potted plant", "bed", "N/A", "dining table", "N/A", "N/A", "toilet",
        "N/A", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "N/A", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]


def calib():
    e = yaml.safe_load(open(CAL / "dvxplorer_lite.yaml"))["cam"]
    r = yaml.safe_load(open(CAL / "rgbd_intrinsics.yaml"))["RGB_cam"]
    K = lambda c: np.array([[c[0], 0, c[2]], [0, c[1], c[3]], [0, 0, 1]], np.float64)  # noqa: E731
    T_er = np.array(yaml.safe_load(open(CAL / "event_rgb.yaml"))["T_event_rgb"], np.float64)
    T_ei = np.array(yaml.safe_load(open(CAL / "event_imu.yaml"))["T_event_imu"], np.float64)
    return (K(e["intrinsics"]), np.array(e["distortion_coeffs"]), K(r["intrinsics"]),
            np.array(r["distortion_coeffs"]), T_er, T_ei)


def event_points(dpath, Ke, de):
    """3D points (event frame) and their event-pixel coords from a depth_event frame (320x240, mm)."""
    d = np.asarray(Image.open(dpath), np.float32)
    d = (d[..., 0] if d.ndim == 3 else d) / 1000.0
    v, u = np.nonzero(d > 0.1)
    z = d[v, u]
    und = cv2.undistortPoints(np.c_[u, v].astype(np.float64).reshape(-1, 1, 2), Ke, de)[:, 0]
    return np.c_[und * z[:, None], z], np.c_[u, v]


def detect(model, files, dev):
    out = []
    with torch.no_grad():
        for k in range(0, len(files), 8):
            ims = [torch.from_numpy(np.asarray(Image.open(f).convert("RGB"), np.float32) / 255.0).permute(2, 0, 1).to(dev)
                   for f in files[k:k + 8]]
            for r in model(ims):
                m = r["scores"] >= SCORE
                out.append((r["boxes"][m].cpu().numpy(), r["labels"][m].cpu().numpy(), r["scores"][m].cpu().numpy()))
    return out


def objects_in_frame(dets, X, uv, cal):
    Ke, de, Kr, dr, T_er, _ = cal
    T_re = np.linalg.inv(T_er)
    Xr = X @ T_re[:3, :3].T + T_re[:3, 3]
    front = Xr[:, 2] > 0.1
    pr, _ = cv2.projectPoints(Xr[front].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), Kr, dr)
    pr = pr[:, 0]
    Xf, uvf = X[front], uv[front]
    objs = []
    for (x0, y0, x1, y1), lab, sc in zip(*dets):
        cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 4, (y1 - y0) / 4
        m = (np.abs(pr[:, 0] - cx) <= hw) & (np.abs(pr[:, 1] - cy) <= hh)
        if m.sum() < 15:
            continue
        zmed = np.median(Xf[m, 2])
        m &= np.abs(Xf[:, 2] - zmed) < 0.5
        if m.sum() < 15 or zmed > 6.0:
            continue
        p = np.median(Xf[m], 0)
        u, v = uvf[m, 0] / 2.0, uvf[m, 1] / 2.0
        box = [int(np.floor(np.percentile(u, 2))), int(np.floor(np.percentile(v, 2))),
               int(np.ceil(np.percentile(u, 98))), int(np.ceil(np.percentile(v, 98)))]
        objs.append({"cls": COCO[int(lab)], "score": float(sc), "p_event": p, "box": box, "n_pts": int(m.sum())})
    return objs


def main():
    global OUT
    only = sys.argv[1:]
    if only:
        OUT = W_ / "smoke"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import torchvision
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(W_ / "torch_home/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth", map_location=dev))
    model.to(dev).eval()
    cal = calib()
    T_le = np.linalg.inv(cal[5])  # imu <- event camera
    split = json.load(open(ROOT / "configs/split.json"))
    names = split["test"]
    norm = get_norm(split, CACHE / "norm_split.json")
    ds = GyroWindows(CACHE, names, norm, "none", stride=5, seed=2000)
    labels, pairs_rows = [], []
    for si, seq in enumerate(names):
        if not (GT / f"{seq}__FasterLIO.txt").exists() or (only and seq not in only):
            continue
        gt = load_gt(seq)
        rgbf = sorted((RAW / seq / "rgb").glob("*_rgb.png"))
        t_rgb = np.array([int(f.name.split("_")[0]) for f in rgbf], np.int64) + RS_OFFSET_US
        inside = (t_rgb >= gt[0][0]) & (t_rgb <= gt[0][-1])
        rgbf, t_rgb = [f for f, k in zip(rgbf, inside) if k], t_rgb[inside]
        dfs = sorted((RAW / seq / "depth_event").glob("*_depth_event.png"))
        t_d = np.array([int(f.name.split("_")[0]) for f in dfs], np.int64)
        dets = detect(model, rgbf, dev)
        Tw = pose_at(gt, t_rgb) @ T_le  # world <- event camera
        frames = []
        for k, (t, dt_) in enumerate(zip(t_rgb, dets)):
            j = np.argmin(np.abs(t_d - t))
            if abs(t_d[j] - t) > 60_000 or len(dt_[0]) == 0:
                frames.append([])
                continue
            X, uv = event_points(dfs[j], cal[0], cal[1])
            objs = objects_in_frame(dt_, X, uv, cal)
            for o in objs:
                o["p_world"] = Tw[k, :3, :3] @ o["p_event"] + Tw[k, :3, 3]
            frames.append(objs)
        # link consecutive frames
        pair_state = {}  # k -> list of (state, boxes)
        for k in range(len(frames) - 1):
            if t_rgb[k + 1] - t_rgb[k] > MAXGAP:
                continue
            st = []
            A, B = frames[k], frames[k + 1]
            D = np.full((len(A), len(B)), np.inf)
            for i, o in enumerate(A):
                for n, q in enumerate(B):
                    if q["cls"] == o["cls"]:
                        D[i, n] = np.linalg.norm(o["p_world"] - q["p_world"])
            for i, o in enumerate(A):
                if not len(B) or not np.isfinite(D[i]).any():
                    continue
                n = int(np.argmin(D[i]))
                dist = D[i, n]
                if dist > LINK or int(np.argmin(D[:, n])) != i:
                    continue
                second = np.partition(np.r_[D[i], np.inf], 1)[1] if len(B) > 1 else np.inf
                sec_col = np.partition(np.r_[D[:, n], np.inf], 1)[1] if len(A) > 1 else np.inf
                if min(second, sec_col) < 2 * dist:
                    continue
                q = B[n]
                speed = dist / ((t_rgb[k + 1] - t_rgb[k]) / 1e6)
                state = "moving" if dist >= MOVE_D and speed >= MOVE_V else ("static" if dist < STATIC_D else "ambiguous")
                box = [min(o["box"][0], q["box"][0]), min(o["box"][1], q["box"][1]),
                       max(o["box"][2], q["box"][2]), max(o["box"][3], q["box"][3])]
                box = [max(box[0], 0), max(box[1], 0), min(box[2], 159), min(box[3], 119)]
                dyn = o["cls"] in DYNAMIC
                if dyn:
                    st.append((state, box))
                pairs_rows.append({"seq": seq, "t0": int(t_rgb[k]), "t1": int(t_rgb[k + 1]), "cls": o["cls"],
                                   "dynamic_class": dyn, "score": min(o["score"], q["score"]), "disp_m": dist,
                                   "speed_mps": speed, "state": state, "depth_m": float(o["p_event"][2]), "box": box})
            pair_state[k] = st
        # window labels
        s = ds.seqs[si]
        tb = np.load(CACHE / seq / "proprio.npz")["t_bins"]
        for (wsi, st) in ds.idx:
            if wsi != si:
                continue
            t_mid = tb[st + IN_BINS + OUT_BINS // 2] + 5_000
            k = np.searchsorted(t_rgb, t_mid) - 1
            if k < 0 or k + 1 >= len(t_rgb) or k not in pair_state:
                continue
            states = pair_state[k]
            if any(x[0] == "ambiguous" for x in states):
                continue
            mv = [b for x, b in states if x == "moving" and b[2] > b[0] and b[3] > b[1]]
            p0, p1 = pose_at(gt, np.array([t_mid - 50_000, t_mid + 50_000]))[:, :3, 3]
            rob_speed = float(np.linalg.norm(p1 - p0) / 0.1)
            L = {"seq": seq, "start": int(st), "robot_speed_mps": rob_speed,
                 "kind": "positive" if mv else "negative"}
            if mv:
                L["boxes"] = {str(h): mv for h in range(OUT_BINS)}
            labels.append(L)
        print(seq, "rgb frames", len(rgbf), "labelled windows", sum(L["seq"] == seq for L in labels),
              "positive", sum(L["seq"] == seq and L["kind"] == "positive" for L in labels), flush=True)
        del s
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(labels, open(OUT / "labels_rgbdet.json", "w"))
    pr = pd.DataFrame(pairs_rows)
    pr.to_csv(OUT / "rgbdet_tracks.csv", index=False)
    if len(pr):
        ctl = pr[~pr.dynamic_class]
        pd.DataFrame([{"n_control_links": len(ctl), "n_called_moving": int((ctl.state == "moving").sum()),
                       "false_mover_rate": float((ctl.state == "moving").mean()) if len(ctl) else np.nan,
                       "n_dynamic_links": int(pr.dynamic_class.sum()),
                       "n_dynamic_moving": int((pr.dynamic_class & (pr.state == "moving")).sum())}]).to_csv(
            OUT / "rgbdet_control.csv", index=False)
    # agreement with my manual labels on windows both label
    mine = {(L["seq"], int(L["start"])): L["kind"] for L in json.load(open(ROOT / "results/phase6/real_imo/labels.json"))}
    rows = []
    for L in labels:
        k = (L["seq"], L["start"])
        if k in mine:
            rows.append({"seq": k[0], "start": k[1], "manual": mine[k], "auto": L["kind"],
                         "robot_speed_mps": L["robot_speed_mps"]})
    pd.DataFrame(rows).to_csv(OUT / "rgbdet_agreement.csv", index=False)


if __name__ == "__main__":
    main()
