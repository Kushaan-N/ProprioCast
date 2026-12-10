"""Footstrike detection from IMU, plus a kinematic touchdown estimate from joint angles.

IMU detector: vertical specific force = projection of accelerometer onto a slowly varying
gravity direction (low-passed accelerometer). This avoids depending on the quaternion
column order, which in vectornav.txt does not match the documented (qw qx qy qz).
Footstrikes are peaks of |a_vert| - g with a minimum spacing and an adaptive prominence.

Kinematic touchdown (validation only, no contact sensor in CEAR): with sagittal FK of each
leg, touchdown is the anterior extreme position (foot x max in body frame), where the foot
switches from swinging forward to being dragged backward in stance.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

G = 9.80665
L_THIGH, L_SHANK = 0.209, 0.195  # Mini Cheetah link lengths (m)


def resample_uniform(t_us, x, fs):
    """Linear interpolation onto a uniform grid at fs Hz. Returns (tg_us, xg)."""
    dt = 1e6 / fs
    tg = np.arange(t_us[0], t_us[-1], dt)
    x = np.atleast_2d(x.T).T
    xg = np.stack([np.interp(tg, t_us, x[:, i]) for i in range(x.shape[1])], 1)
    return tg.astype(np.int64), xg


def vertical_accel(t_us, acc, fs=400.0, lp_hz=0.5):
    """Return (t_grid, a_vert_dynamic) in m/s^2; positive = upward push on the body."""
    tg, a = resample_uniform(t_us, acc, fs)
    b, aa = butter(2, lp_hz / (fs / 2))
    g_dir = filtfilt(b, aa, a, axis=0)
    g_dir /= np.linalg.norm(g_dir, axis=1, keepdims=True)
    av = (a * g_dir).sum(1)  # specific force along the "up" (reaction) direction
    return tg, av - np.median(av)


def detect_footstrikes(t_us, acc, fs=400.0, min_gap_s=0.12, k_mad=2.0, hp_hz=2.0):
    """Peaks of high-passed vertical accel. Returns (strike_times_us, tg, a_vert_hp)."""
    tg, av = vertical_accel(t_us, acc, fs)
    b, a = butter(2, hp_hz / (fs / 2), "high")
    avh = filtfilt(b, a, av)
    mad = np.median(np.abs(avh - np.median(avh))) + 1e-9
    pk, _ = find_peaks(avh, distance=int(min_gap_s * fs), prominence=k_mad * 1.4826 * mad,
                       height=k_mad * 1.4826 * mad)
    return tg[pk], tg, avh


def joint_impact_lag_ms(strikes_us, t_us, q, half_ms=100):
    """Strike-triggered average of |joint accel| (2nd difference of encoder angles).

    Returns (lag of |accel| peak in [-50,50] ms, lag of |vel| peak) relative to IMU strikes.
    A peak near 0 means the encoder sees the impact when the IMU does (clock sanity check).
    """
    q = q.astype(float)
    dt = np.diff(t_us) / 1e6
    v = np.diff(q, axis=0) / dt[:, None]
    tv = (t_us[1:] + t_us[:-1]) / 2
    a = np.diff(v, axis=0) / (np.diff(tv) / 1e6)[:, None]
    ta = (tv[1:] + tv[:-1]) / 2
    grid = np.arange(-half_ms, half_ms + 1) * 1000
    s = np.asarray(strikes_us)
    s = s[(s > t_us[0] + 2e5) & (s < t_us[-1] - 2e5)]
    A = np.array([np.interp(si + grid, ta, np.abs(a).sum(1)) for si in s]).mean(0)
    V = np.array([np.interp(si + grid, tv, np.abs(v).sum(1)) for si in s]).mean(0)
    w = slice(half_ms - 50, half_ms + 51)
    return float(grid[w][np.argmax(A[w])] / 1e3), float(grid[w][np.argmax(V[w])] / 1e3)


def leg_fk_sagittal(q):
    """q: (N,12) joint angles [FR,FL,HR,HL]x[abd,hip,knee]. Returns foot (x,z) per leg: (N,4,2)."""
    q = q.reshape(-1, 4, 3)
    h, k = q[..., 1], q[..., 2]
    x = -L_THIGH * np.sin(h) - L_SHANK * np.sin(h + k)
    z = -L_THIGH * np.cos(h) - L_SHANK * np.cos(h + k)
    return np.stack([x, z], -1)


def kinematic_touchdowns(t_us, q, min_gap_s=0.15, min_stroke_m=0.03):
    """Touchdown times (us) per leg from anterior extreme positions of the foot.

    Returns list of 4 arrays. Strides with a fore-aft stroke < min_stroke_m are ignored
    (robot standing still or stepping in place).
    """
    fs = 1e6 / np.median(np.diff(t_us))
    feet = leg_fk_sagittal(q)
    out = []
    for leg in range(4):
        x = feet[:, leg, 0]
        pk, _ = find_peaks(x, distance=max(1, int(min_gap_s * fs)), prominence=min_stroke_m)
        out.append(t_us[pk])
    return out


def signed_time_to_nearest(t_query_us, events_us):
    """Signed time (s) from each query to the nearest event: query - event (positive = after)."""
    ev = np.sort(np.asarray(events_us))
    if len(ev) == 0:
        return np.full(len(t_query_us), np.nan)
    idx = np.searchsorted(ev, t_query_us)
    lo = ev[np.clip(idx - 1, 0, len(ev) - 1)]
    hi = ev[np.clip(idx, 0, len(ev) - 1)]
    dlo, dhi = t_query_us - lo, t_query_us - hi
    d = np.where(np.abs(dlo) <= np.abs(dhi), dlo, dhi)
    return d / 1e6
