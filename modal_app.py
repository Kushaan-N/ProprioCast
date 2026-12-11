"""Run src/train.py (unchanged) on Modal GPUs, many runs in parallel.

Volumes: proprio-cache (the per-sequence cache of the 40 split sequences + norm_split.json, uploaded
from $PROPRIO_CACHE) and proprio-runs (run directories, same layout as on the cluster).
Each container copies the cache to local disk (random memmap reads over the network volume would
starve the data loader), trains, and commits the runs volume every 5 min so a preempted/retried
container resumes from the last 2000-step checkpoint.

usage (from the repo root, with the modal client):
  modal run modal_app.py --runs C2:0,D2:1 [--gpu L40S] [--steps 300] [--out-suffix _smoke]
  bash jobs/modal_fetch.sh C2_s0 D2_s1      # copy finished run dirs back to $PROPRIO_RUNS
"""
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import modal

app = modal.App("proprio-cast")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.8.0", "numpy==2.4.6", "pyyaml", "scipy==1.17.1")
         .add_local_dir("src", "/root/proj/src")
         .add_local_dir("configs", "/root/proj/configs"))
cache_vol = modal.Volume.from_name("proprio-cache")
runs_vol = modal.Volume.from_name("proprio-runs")


@app.function(image=image, gpu="L40S", cpu=8.0, memory=49152, timeout=4 * 3600,
              volumes={"/cache": cache_vol, "/runs": runs_vol}, retries=modal.Retries(max_retries=2))
def train(config: str, seed: int, steps: int = 0, out_suffix: str = ""):
    proj = Path("/root/proj")
    split = json.load(open(proj / "configs/split.json"))
    local = Path("/tmp/cache")
    t0 = time.time()
    local.mkdir(exist_ok=True)
    shutil.copy("/cache/norm_split.json", local / "norm_split.json")
    for s in split["train"] + split["val"] + split["test"]:
        if not (local / s / "meta.json").exists():
            shutil.copytree(f"/cache/{s}", local / s, dirs_exist_ok=True)
    print(f"cache copied in {time.time() - t0:.0f}s", flush=True)

    stop = threading.Event()

    def committer():
        while not stop.wait(300):
            runs_vol.commit()

    threading.Thread(target=committer, daemon=True).start()
    name = Path(config).stem
    cmd = ["python", "-u", "src/train.py", "--config", config, "--seed", str(seed)]
    if steps:
        cmd += ["--steps", str(steps)]
    if out_suffix:
        cmd += ["--out", f"/runs/{name}{out_suffix}_s{seed}"]
    env = {**os.environ, "PROPRIO_CACHE": str(local), "PROPRIO_RUNS": "/runs"}
    try:
        subprocess.run(cmd, cwd=proj, env=env, check=True)
    finally:
        stop.set()
        runs_vol.commit()
    return f"{name}{out_suffix}_s{seed}"


@app.local_entrypoint()
def main(runs: str, gpu: str = "L40S", steps: int = 0, out_suffix: str = ""):
    jobs = [(f"configs/runs/{r.split(':')[0]}.yaml", int(r.split(":")[1])) for r in runs.split(",")]
    fn = train.with_options(gpu=gpu)
    calls = [fn.spawn(c, s, steps, out_suffix) for c, s in jobs]
    for c in calls:
        print("finished", c.get())
