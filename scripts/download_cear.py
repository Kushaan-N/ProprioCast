"""Download only the files we need from each CEAR sequence zip on Google Drive.

Each sequence is one large zip (RGB-D, LiDAR, events, IMU, joints). We read the zip's
central directory through HTTP Range requests and extract only:
    *.aedat4, vectornav.txt, mini_cheetah_joint.txt, realsense_timestamp.txt
which skips most of the archive's bytes.

Google Drive returns a "Quota exceeded" HTML page when the owner's download quota is
exhausted; we then sleep and retry (quota resets within ~24 h).

With --depth-every N, instead extract every N-th RealSense depth frame registered to the event camera
(depth/*_depth_event.png, ~30 Hz) into OUT_DIR/<seq>/depth_event/ (small range reads, marker .depth_done).

usage: python scripts/download_cear.py configs/cear_manifest.csv OUT_DIR [--only name1,name2] [--depth-every N]
"""
import argparse
import csv
import io
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import requests

URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
WANT = ("vectornav.txt", "mini_cheetah_joint.txt", "realsense_timestamp.txt")
CHUNK = 32 << 20


class QuotaError(RuntimeError):
    pass


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests with a single read-ahead buffer."""

    def __init__(self, url, session):
        self.url, self.s, self.pos = url, session, 0
        r = self._get(0, 0)
        cr = r.headers.get("Content-Range")
        if r.status_code != 206 or not cr:
            raise QuotaError(r.text[:200] if "text/html" in r.headers.get("Content-Type", "") else f"no range support ({r.status_code})")
        self.size = int(cr.split("/")[-1])
        self.buf_start, self.buf = -1, b""

    def _get(self, a, b):
        for attempt in range(6):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
                if "text/html" in r.headers.get("Content-Type", ""):
                    raise QuotaError(r.text[:300])
                return r
            except requests.RequestException as e:
                time.sleep(10 * (attempt + 1))
                last = e
        raise last

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        if not (self.buf_start <= self.pos and self.pos + n <= self.buf_start + len(self.buf)):
            end = min(self.size - 1, self.pos + max(n, CHUNK) - 1)
            r = self._get(self.pos, end)
            self.buf_start, self.buf = self.pos, r.content
        o = self.pos - self.buf_start
        n = min(n, len(self.buf) - o)
        b[:n] = self.buf[o:o + n]
        self.pos += n
        return n


def fetch_depth(name, fid, out_dir, session, every, kind="depth_event"):
    global CHUNK
    CHUNK = 256 << 10  # one small range request per depth frame instead of a 32 MB read-ahead
    dst = out_dir / name / kind
    marker = out_dir / name / (".depth_done" if kind == "depth_event" else f".{kind}_done")
    if marker.exists():
        return "skip"
    f = io.BufferedReader(HttpRangeFile(URL.format(id=fid), session), buffer_size=1 << 18)
    zf = zipfile.ZipFile(f)
    deps = sorted((i for i in zf.infolist() if Path(i.filename).parent.name == kind.split("_")[0]  # depth/*_depth_event.png, rgb/*_rgb.png
                   and i.filename.endswith(f"_{kind}.png")),
                  key=lambda i: i.filename)[::every]
    dst.mkdir(parents=True, exist_ok=True)
    for k, m in enumerate(deps):
        target = dst / Path(m.filename).name
        if target.exists() and target.stat().st_size == m.file_size:
            continue
        with zf.open(m) as src:
            data = src.read()
        target.write_bytes(data)
        if k % 500 == 0:
            print(f"  {name}: {kind} {k}/{len(deps)}", flush=True)
    marker.write_text(f"every {every}, {len(deps)} frames")
    return "ok"


def fetch_sequence(name, fid, out_dir, session):
    dst = out_dir / name
    if (dst / ".done").exists():
        return "skip"
    f = io.BufferedReader(HttpRangeFile(URL.format(id=fid), session), buffer_size=1 << 20)
    zf = zipfile.ZipFile(f)
    members = [i for i in zf.infolist()
               if i.filename.endswith(".aedat4") or Path(i.filename).name in WANT]
    dst.mkdir(parents=True, exist_ok=True)
    listing = "\n".join(f"{i.file_size}\t{i.filename}" for i in zf.infolist())
    (dst / "zip_listing.txt").write_text(listing)
    for m in members:
        target = dst / Path(m.filename).name
        if target.exists() and target.stat().st_size == m.file_size:
            continue
        tmp = target.with_suffix(target.suffix + ".part")
        with zf.open(m) as src, open(tmp, "wb") as out:
            shutil.copyfileobj(src, out, CHUNK)
        tmp.rename(target)
        print(f"  {name}: {target.name} {m.file_size / 1e6:.1f} MB", flush=True)
    (dst / ".done").write_text("ok")
    return "ok"


def ordered(rows):
    """Interleave environments so partial downloads still cover many scenes: trot first."""
    by_env = defaultdict(list)
    for r in rows:
        by_env[r["name"].split("_")[0]].append(r)
    for v in by_env.values():
        v.sort(key=lambda r: (("comb" in r["name"]) + ("backflip" in r["name"]), float(r["size_gb"])))
    out, i = [], 0
    while any(i < len(v) for v in by_env.values()):
        out += [v[i] for v in by_env.values() if i < len(v)]
        i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("out")
    ap.add_argument("--only", default="")
    ap.add_argument("--max-hours", type=float, default=46)
    ap.add_argument("--retry-min", type=float, default=20)
    ap.add_argument("--depth-every", type=int, default=0)
    ap.add_argument("--kind", default="depth_event", help="with --depth-every: depth_event or rgb frames")
    a = ap.parse_args()
    out = Path(a.out)
    rows = list(csv.DictReader(open(a.manifest)))
    if a.only:
        keep = set(a.only.split(","))
        rows = [r for r in rows if r["name"] in keep]
    rows = ordered(rows)
    t_end = time.time() + a.max_hours * 3600
    s = requests.Session()
    marker = (".depth_done" if a.kind == "depth_event" else f".{a.kind}_done") if a.depth_every else ".done"
    pending = [r for r in rows if not (out / r["name"] / marker).exists()]
    while pending and time.time() < t_end:
        blocked = []
        for r in pending:
            try:
                st = (fetch_depth(r["name"], r["drive_id"], out, s, a.depth_every, a.kind) if a.depth_every
                      else fetch_sequence(r["name"], r["drive_id"], out, s))
                print(time.strftime("%H:%M:%S"), r["name"], st, flush=True)
            except QuotaError as e:
                print(time.strftime("%H:%M:%S"), r["name"], "QUOTA", str(e)[:80].replace("\n", " "), flush=True)
                blocked.append(r)
            except Exception as e:  # noqa: BLE001
                print(time.strftime("%H:%M:%S"), r["name"], "ERROR", repr(e)[:200], flush=True)
                blocked.append(r)
        pending = blocked
        if pending:
            print(f"{len(pending)} pending; sleeping {a.retry_min} min", flush=True)
            time.sleep(a.retry_min * 60)
    print("remaining:", [r["name"] for r in pending])
    sys.exit(0)


if __name__ == "__main__":
    main()
