"""Readers for raw CEAR sequences.

All timestamps are returned in microseconds on the EVENT CAMERA clock.
CEAR calibration page: t_event = t_sensor + offset, with
    VectorNav  -0.004012 s
    Joint      +0.004611 s
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

OFFSET_US = {"vectornav": -4012, "joint": 4611}

IMU_COLS = ["gx", "gy", "gz", "ax", "ay", "az", "mx", "my", "mz", "qw", "qx", "qy", "qz"]
JOINT_NAMES = [f"{leg}_{j}" for leg in ("FR", "FL", "HR", "HL") for j in ("abd", "hip", "knee")]

DATA_ROOT = Path(os.environ.get("CEAR_ROOT", "/scratch4/workspace/knaskar_umass_edu-proprio/raw"))


def seq_dir(name: str) -> Path:
    return DATA_ROOT / name


def event_file(d: Path) -> Path:
    fs = sorted(Path(d).glob("*.aedat4"))  # indoor: event_*.aedat4, backflip: dvxplorerlite320.aedat4
    if not fs:
        raise FileNotFoundError(f"no aedat4 in {d}")
    return fs[0]


def load_events(d: Path):
    """Return dict with t (int64 us), x, y (int16), p (int8), and resolution (W, H)."""
    import dv_processing as dv

    r = dv.io.MonoCameraRecording(str(event_file(d)))
    res = r.getEventResolution()
    chunks = []
    while True:
        b = r.getNextEventBatch()
        if b is None:
            break
        if b.size():
            chunks.append(b.numpy())
    a = np.concatenate(chunks)
    return {"t": a["timestamp"].astype(np.int64), "x": a["x"], "y": a["y"],
            "p": a["polarity"].astype(np.int8), "res": tuple(res)}


def event_time_range(d: Path):
    import dv_processing as dv

    r = dv.io.MonoCameraRecording(str(event_file(d)))
    t0, t1 = r.getTimeRange()
    return int(t0), int(t1), tuple(r.getEventResolution())


def iter_events(d: Path, chunk=20_000_000):
    """Stream events in time order as dicts of arrays (~chunk events each); bounded memory."""
    import dv_processing as dv

    r = dv.io.MonoCameraRecording(str(event_file(d)))
    buf, n = [], 0
    while True:
        b = r.getNextEventBatch()
        if b is not None and b.size():
            a = b.numpy()
            buf.append(a)
            n += len(a)
        if (b is None and buf) or n >= chunk:
            a = np.concatenate(buf)
            buf, n = [], 0
            yield {"t": a["timestamp"], "x": a["x"], "y": a["y"], "p": a["polarity"]}
        if b is None:
            break


def load_cam_imu(d: Path):
    """Event camera's internal IMU (already on the event clock). acc in g? -> returned raw."""
    import dv_processing as dv

    r = dv.io.MonoCameraRecording(str(event_file(d)))
    if not r.isImuStreamAvailable():
        return None
    rows = []
    while True:
        b = r.getNextImuBatch()
        if b is None:
            break
        for s in b:
            rows.append((s.timestamp, s.accelerometerX, s.accelerometerY, s.accelerometerZ,
                         s.gyroscopeX, s.gyroscopeY, s.gyroscopeZ))
    if not rows:  # CEAR files declare an 'imu' stream but it is empty
        return None
    a = np.array(rows, dtype=np.float64)
    return {"t": a[:, 0].astype(np.int64), "acc": a[:, 1:4], "gyro": a[:, 4:7]}


def _load_txt(path: Path, ncols: int):
    a = np.loadtxt(path, ndmin=2)
    assert a.shape[1] >= ncols, (path, a.shape)
    return a[:, :ncols]


def load_imu(d: Path):
    a = _load_txt(Path(d) / "vectornav.txt", 14)
    t = a[:, 0].astype(np.int64) + OFFSET_US["vectornav"]
    return {"t": t, "gyro": a[:, 1:4], "acc": a[:, 4:7], "mag": a[:, 7:10], "quat_wxyz": a[:, 10:14]}


def load_joints(d: Path):
    a = _load_txt(Path(d) / "mini_cheetah_joint.txt", 13)
    t = a[:, 0].astype(np.int64) + OFFSET_US["joint"]
    return {"t": t, "q": a[:, 1:13]}


# ---------------------------------------------------------------- sequence metadata
def parse_name(name: str):
    """-> dict(env, light, gait, kind). gait in {trot, comb, backflip}."""
    m = re.match(r"(env\d+)_backflip(\d)", name)
    if m:
        return {"env": m.group(1) + "_bf", "light": "na", "gait": "backflip", "kind": "backflip"}
    parts = name.split("_")
    return {"env": parts[0], "light": parts[1], "gait": parts[2], "kind": "indoor"}
