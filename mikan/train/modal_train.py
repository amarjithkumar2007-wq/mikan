"""Run a Kaggle run grid (SFT / GRPO / score configs) on Modal instead, one GPU container per queue.

The same bundle as ``kaggle_job push`` (code, data dirs, configs) goes up with the call, and each run is executed by
the same flag conversion as the Kaggle runner (``kaggle_runner.to_flags``), with the same Unsloth version. Each
``gpu`` value in the grid becomes its own container, so a GRPO run still finds the SFT adapter made earlier in its
queue (``"@runs/<sft run>/best_adapter"``). Outputs go to the ``mikan-runs`` Volume as ``<job>/runs/<name>/``,
committed after every run, so a detached job survives the laptop going away:

    uv run modal run --detach -m mikan.train.modal_train --configs configs/fewnerd_phase7_b.json \\
        --job fewnerd-smollm2 --data fewnerd,fewnerd-teacher --background
    uv run modal run -m mikan.train.modal_train --collect --job fewnerd-smollm2   # to runs/modal/<job>/

``--smoke`` shrinks every run (64 training items, 1 epoch, 16 eval items, 2 GRPO steps) to test the image and the
grid cheaply before the real run.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal
import modal.exception

UNSLOTH = "unsloth==2026.11.12"  # same as mikan/train/kaggle_runner.py
GPU = "L4"  # 24 GB: room for SmolLM2's 32 KV heads at eval time, which overflowed a 16 GB T4
RUNS_MOUNT = "/runs"
JOBS_DIR = Path("runs/modal-jobs")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")  # Triton compiles kernels at run time and needs a C compiler
    .uv_pip_install(UNSLOTH)
    .env({"HF_HOME": "/root/.cache/huggingface", "HF_XET_HIGH_PERFORMANCE": "1"})
)
app = modal.App("mikan-train", image=image)
runs_volume = modal.Volume.from_name("mikan-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("mikan-hf-cache", create_if_missing=True)

SMOKE = {"sft": {"n_train": 64, "epochs": 1, "eval_limit": 16},
         "grpo": {"n_prompts": 16, "steps": 2, "eval_every": 2, "eval_limit": 16},
         "score": {"limit": 16}}


@app.function(gpu=GPU, volumes={RUNS_MOUNT: runs_volume, "/root/.cache/huggingface": hf_cache},
              timeout=6 * 60 * 60, max_containers=4)  # 6 h caps a stuck queue at ~$6
def run_queue(job: str, bundle: bytes, queue: list[dict]) -> list[dict]:
    """Unpack the bundle and run one GPU queue in order; every run's folder is committed to the Volume when done."""
    import io
    import os
    import subprocess
    import sys
    import tarfile

    root = Path("/tmp/mikan-bundle")
    with tarfile.open(fileobj=io.BytesIO(bundle)) as tar:
        tar.extractall(root, filter="data")
    sys.path.insert(0, str(root))
    from mikan.train import kaggle_runner

    work = Path(RUNS_MOUNT) / job
    kaggle_runner.WORK = work  # "@runs/<name>/..." values resolve inside this job's Volume folder
    env = {**os.environ, "PYTHONPATH": str(root)}
    results = []
    for cfg in queue:
        out = work / "runs" / cfg["name"]
        out.mkdir(parents=True, exist_ok=True)
        script = cfg.get("script", "sft")
        cmd = [sys.executable, "-m", kaggle_runner.SCRIPTS[script], "--data", str(root / "data"), "--out", str(out),
               *kaggle_runner.to_flags(cfg, root)]
        t0 = time.time()
        print(f"start {cfg['name']}: {' '.join(cmd[2:])}", flush=True)
        with open(out / "log.txt", "w") as log:
            code = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd="/tmp").returncode
        res = {"name": cfg["name"], "gpu": cfg.get("gpu", 0), "returncode": code, "seconds": round(time.time() - t0)}
        results.append(res)
        tail = (out / "log.txt").read_text(errors="replace").splitlines()[-3:]
        print(f"done {cfg['name']} rc={code} in {res['seconds']}s | " + " | ".join(tail), flush=True)
        (out / "result.json").write_text(json.dumps(res) + "\n")
        runs_volume.commit()
    return results


def shrink(cfg: dict) -> dict:
    return {**cfg, **SMOKE[cfg.get("script", "sft")]}


@app.local_entrypoint()
def main(configs: str = "", job: str = "", data: str = "", background: bool = False, smoke: bool = False,
         collect: bool = False):
    if not job:
        raise SystemExit("--job is required")
    if collect:
        return _collect(job)
    import tempfile

    from mikan.train.kaggle_job import build_bundle

    grid = json.loads(Path(configs).read_text())
    runs = grid if isinstance(grid, list) else grid["runs"]
    if smoke:
        runs = [shrink(c) for c in runs]
        job += "-smoke"
    queues: dict[int, list[dict]] = {}
    for cfg in runs:
        queues.setdefault(int(cfg.get("gpu", 0)), []).append(cfg)
    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / Path(configs).name
        cfg_path.write_text(json.dumps(runs, indent=2))
        bundle = build_bundle(cfg_path, Path(tmp) / "b", tuple(d for d in data.split(",") if d),
                              with_teacher=False).read_bytes()
    print(f"{job}: {len(runs)} runs in {len(queues)} {GPU} container(s), bundle {len(bundle) / 2**20:.1f} MB: "
          + json.dumps({g: [c["name"] for c in q] for g, q in queues.items()}))
    if background:
        calls = {g: run_queue.spawn(job, bundle, q).object_id for g, q in queues.items()}
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        (JOBS_DIR / f"{job}.json").write_text(json.dumps({
            "kind": "train", "job": job, "configs": configs, "smoke": smoke, "calls": calls,
            "runs": [c["name"] for c in runs], "spawned": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }, indent=2) + "\n")
        print(f"spawned {calls}; collect with: uv run modal run -m mikan.train.modal_train --collect --job {job}")
        return
    results = [r for rs in run_queue.starmap([(job, bundle, q) for q in queues.values()]) for r in rs]
    print(json.dumps(results, indent=2))
    _collect(job)


def _collect(job: str) -> None:
    """Report each queue's state; download the job folder from the Volume once every queue has finished."""
    import subprocess

    rec_path = JOBS_DIR / f"{job}.json"
    if rec_path.exists():
        rec = json.loads(rec_path.read_text())
        running = []
        for g, call_id in rec["calls"].items():
            try:
                modal.FunctionCall.from_id(call_id).get(timeout=0)
            except TimeoutError:
                running.append(g)
            except Exception as e:  # a failed queue still leaves its finished runs in the Volume
                print(f"queue {g} failed: {e!r}")
        if running:
            print(f"{job}: queue(s) {running} still running (spawned {rec['spawned']}); not downloading yet")
            return
    dest = Path("runs/modal") / job
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["modal", "volume", "get", "--force", "mikan-runs", f"/{job}", str(dest.parent)], check=True)
    for res in sorted(dest.glob("runs/*/result.json")):
        r = json.loads(res.read_text())
        print(f"  {r['name']:45s} rc={r['returncode']:>3}  {r['seconds']:>6}s")
    print(f"downloaded to {dest}/")
