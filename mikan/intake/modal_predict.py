"""Run the teacher (L40S) or a student (L4) on Modal with vLLM.

Run from the repo root in module mode, so the local ``mikan`` package is found:

    uv run modal run -m mikan.intake.modal_predict --splits smoke
    uv run modal run -m mikan.intake.modal_predict --splits pilot --shots 5
    uv run modal run -m mikan.intake.modal_predict --splits train,val,golden
    uv run modal run -m mikan.intake.modal_predict --role student \
        --model Qwen/Qwen3-1.7B --splits val,golden --shots 0
    uv run modal run -m mikan.intake.modal_predict --data-dir data/massive --splits pilot --shots 1

A data dir with ``intents.txt`` and ``slot_types.txt`` is a frames task: the prompt lists both
and decoding is constrained to the frame JSON schema instead of a label choice.

Per-item retrieved examples (``--retrieved 8``, frames and json tasks) and detached runs use a batch job:
the task's data files go up with the call, prompts are built remotely by the same code as the Kaggle runner
(``vllm_predict.build_job``), and the raw result is written to the ``mikan-runs`` Volume. With ``--background``
the call is spawned and the command returns, so the laptop can be shut down; run under ``modal run --detach``.
Collect later (scores against gold and writes the run folder locally; says so if still running). ``--model`` picks another
teacher build (e.g. the GPTQ one used on Kaggle, with ``--dtype float16`` to match it):

    uv run modal run --detach -m mikan.intake.modal_predict --data-dir data/fewnerd --retrieved 8 \
        --splits train,val,golden --out-dir runs/fewnerd-teacher-modal-knn8 --background
    uv run modal run -m mikan.intake.modal_predict --collect --out-dir runs/fewnerd-teacher-modal-knn8

All requested splits go to one remote call, so the model loads once. Outputs go to
``runs/<role>-<model>-<prompt>/{split}_preds.jsonl`` plus ``{split}_meta.json``.
Model weights are cached in the ``mikan-hf-cache`` Volume, so they download once.
"""

from __future__ import annotations

import time
from pathlib import Path

import modal
import modal.exception

TEACHER_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"
GPU = {"teacher": "L40S", "student": "L4"}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.13.0", "huggingface-hub==0.36.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("mikan")
)
volumes = {
    "/root/.cache/huggingface": modal.Volume.from_name("mikan-hf-cache", create_if_missing=True),
    "/root/.cache/vllm": modal.Volume.from_name("mikan-vllm-cache", create_if_missing=True),
}
app = modal.App("mikan-predict", image=image)
runs_volume = modal.Volume.from_name("mikan-runs", create_if_missing=True)
RUNS_MOUNT = "/runs"
JOBS_DIR = Path("runs/modal-jobs")  # local record of spawned calls, one JSON per run folder name

_fn_kwargs = dict(volumes=volumes, timeout=60 * 60, scaledown_window=10, max_containers=1)


@app.function(cpu=4, memory=8192, volumes=volumes, timeout=60 * 60)
def download_model(model: str) -> float:
    """Fill the weights cache on a cheap CPU container, so GPUs never bill for downloads."""
    from huggingface_hub import snapshot_download

    t0 = time.time()
    snapshot_download(model, ignore_patterns=["*.pt", "*.bin", "original/*"])
    volumes["/root/.cache/huggingface"].commit()
    return time.time() - t0


@app.function(gpu=GPU["teacher"], **_fn_kwargs)
def generate_teacher(model: str, system: str, texts: list[str], choices: list[str] | None, max_model_len: int,
                    json_schema: dict | None = None, max_tokens: int = 24) -> dict:
    from mikan.intake.vllm_predict import predict

    return predict(model, system, texts, choices, max_model_len=max_model_len, json_schema=json_schema,
                   max_tokens=max_tokens)


@app.function(gpu=GPU["student"], **_fn_kwargs)
def generate_student(model: str, system: str, texts: list[str], choices: list[str] | None, max_model_len: int,
                    json_schema: dict | None = None, max_tokens: int = 24) -> dict:
    from mikan.intake.vllm_predict import predict

    return predict(model, system, texts, choices, max_model_len=max_model_len, json_schema=json_schema,
                   max_tokens=max_tokens)


@app.function(gpu=GPU["teacher"], volumes={**volumes, RUNS_MOUNT: runs_volume}, timeout=4 * 60 * 60,  # caps a stuck run at ~$11
              scaledown_window=10, max_containers=1)
def teacher_batch(job: dict) -> dict:
    """Build prompts from the shipped data files, predict, and save the raw result to the runs Volume.

    The result lands in the Volume before the call returns, so a detached run survives the client going away."""
    import json
    import tempfile

    from mikan.intake.vllm_predict import build_job, predict

    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / job["data_name"]
        data.mkdir()
        for name, blob in job["files"].items():
            (data / name).write_bytes(blob)
        built = build_job(data, job["splits"], job["shots"], job["retrieved"], job["constrained"])
    setup = built["setup"]
    result = predict(job["model"], built["system"], built["texts"], setup["choices"],
                     max_model_len=built["max_len"], json_schema=setup["json_schema"],
                     max_tokens=job["max_tokens"] or setup["max_tokens"], dtype=job.get("dtype", "auto"))
    record = {
        "meta": {"role": "teacher", "model": job["model"], "gpu": GPU["teacher"], "shots": job["shots"],
                 "retrieved_k": job["retrieved"], "constrained": job["constrained"], "kind": setup["kind"],
                 "prompt_sha256": built["prompt_sha256"], "max_model_len": built["max_len"], "dtype": job.get("dtype", "auto"),
                 **{k: v for k, v in result.items() if k != "preds"}},
        "splits": {s: [r["id"] for r in built["rows"][s]] for s in job["splits"]},
        "preds": result["preds"],
    }
    out = Path(RUNS_MOUNT) / job["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    runs_volume.commit()
    return {"name": job["name"], "n": len(result["preds"]), "gen_seconds": result["gen_seconds"]}


def ship_files(data: Path, limit_mb: int = 64) -> dict[str, bytes]:
    """The task's top-level data files, sent with the call (the remote side has no copy of data/)."""
    files = {p.name: p.read_bytes() for p in sorted(data.iterdir()) if p.is_file()}
    size = sum(map(len, files.values())) / 2**20
    if size > limit_mb:
        raise SystemExit(f"{data} holds {size:.0f} MB of files; above the {limit_mb} MB a call should carry")
    return files


def save_result(record: dict, data: Path, out: Path, splits: list[str]) -> None:
    """Score a batch result against gold and write ``{split}_preds.jsonl`` / ``{split}_meta.json`` locally."""
    from mikan.intake.runs import load_split, write_run
    from mikan.prompts import task_setup

    schema = task_setup(data, 0, True).get("schema")
    start = 0
    for s in splits:
        rows = load_split(data, s)
        ids = [r["id"] for r in rows]
        if ids != record["splits"][s]:
            raise SystemExit(f"{s}: the local split differs from the one the run labelled; is {data} the same data?")
        preds = record["preds"][start : start + len(rows)]
        start += len(rows)
        score = write_run(out, s, rows, preds, record["meta"], schema=schema)
        print(f"  {s:>12}: n={len(rows):5d}  exact match vs gold = {score:.4f}")
    m = record["meta"]
    print(f"load {m['load_seconds']:.0f}s, generate {m['gen_seconds']:.0f}s; "
          f"prompt tokens {m['prompt_tokens']}, output tokens {m['output_tokens']}")
    print(f"wrote {out}/")


def context_length(system: str) -> int:
    """Smallest power of two (at least 4096) that fits the shared prompt plus a query and answer."""
    need = len(system) // 3 + 1024  # ~3 characters per token is a safe overestimate here
    n = 4096
    while n < need:
        n *= 2
    return n


@app.local_entrypoint()
def main(
    splits: str = "smoke",
    role: str = "teacher",
    model: str = "",
    shots: int = 1,
    constrained: bool = True,
    data_dir: str = "data/banking77",
    out_dir: str = "",
    retrieved: int = 0,
    background: bool = False,
    max_tokens: int = 0,
    collect: bool = False,
    dtype: str = "auto",
):
    from mikan.intake.runs import load_split, write_run
    from mikan.prompts import prompt_sha256, task_setup

    if role not in GPU:
        raise SystemExit(f"role must be one of {sorted(GPU)}")
    model = model or (TEACHER_MODEL if role == "teacher" else "")
    if not model:
        raise SystemExit("--model is required for students")

    if collect:
        return _collect(Path(out_dir))
    data = Path(data_dir)
    if retrieved or background:
        if role != "teacher":
            raise SystemExit("--retrieved/--background runs are teacher batch jobs")
        if not out_dir:
            raise SystemExit("--out-dir is required for batch jobs (its name keys the result in the Volume)")
        return _batch(model, data, [s.strip() for s in splits.split(",") if s.strip()], shots, retrieved,
                      constrained, Path(out_dir), background, max_tokens, dtype)
    setup = task_setup(data, shots, constrained)
    system, structured = setup["system"], setup["kind"] != "labels"

    split_names = [s.strip() for s in splits.split(",") if s.strip()]
    rows = {s: load_split(data, s) for s in split_names}
    texts = [r["text"] for s in split_names for r in rows[s]]
    print(f"{role} {model} on {GPU[role]}, {shots}-shot (prompt ~{len(system) // 4} tokens): {len(texts)} texts from {split_names}")

    print(f"  weights cache ready in {download_model.remote(model):.0f}s (CPU)")
    fn = generate_teacher if role == "teacher" else generate_student
    t0 = time.time()
    result = fn.remote(model, system, texts, setup["choices"], context_length(system),
                       json_schema=setup["json_schema"], max_tokens=setup["max_tokens"])
    wall = time.time() - t0

    task_tag = f"{data.name}-" if structured else ""  # Banking77 run names stay as they were
    tag = f"{task_tag}{role}-{model.split('/')[-1].lower()}-{shots}shot{'' if constrained else '-free'}"
    out = Path(out_dir or f"runs/{tag}")
    meta = {
        "role": role,
        "model": model,
        "gpu": GPU[role],
        "shots": shots,
        "constrained": constrained,
        "prompt_sha256": prompt_sha256(system),
        "remote_wall_seconds_all_splits": wall,
        **{k: v for k, v in result.items() if k != "preds"},
    }
    start = 0
    for s in split_names:
        n = len(rows[s])
        acc = write_run(out, s, rows[s], result["preds"][start : start + n], meta, schema=setup.get("schema"))
        start += n
        print(f"  {s:>7}: n={n:5d}  {'exact match' if structured else 'accuracy'} vs gold = {acc:.4f}")
    print(
        f"load {result['load_seconds']:.0f}s, generate {result['gen_seconds']:.0f}s, "
        f"remote wall {wall:.0f}s; prompt tokens {result['prompt_tokens']}, output tokens {result['output_tokens']}"
    )
    print(f"wrote {out}/")


def _batch(model: str, data: Path, splits: list[str], shots: int, retrieved: int, constrained: bool, out: Path,
           background: bool, max_tokens: int, dtype: str = "auto") -> None:
    import json

    from mikan.intake.vllm_predict import build_job

    built = build_job(data, splits, shots, retrieved, constrained)  # fail fast here, and report what will run
    job = {"name": out.name, "model": model, "data_name": data.name, "files": ship_files(data), "splits": splits,
           "shots": 0 if retrieved else shots, "retrieved": retrieved, "constrained": constrained,
           "max_tokens": max_tokens, "dtype": dtype}
    print(f"teacher {model} on {GPU['teacher']}: {len(built['texts'])} items from {splits}, "
          f"{'knn' + str(retrieved) if retrieved else str(shots) + '-shot'}, context {built['max_len']}, "
          f"prompt {built['prompt_sha256'][:12]}")
    print(f"  weights cache ready in {download_model.remote(model):.0f}s (CPU)")
    if background:
        call = teacher_batch.spawn(job)
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        (JOBS_DIR / f"{out.name}.json").write_text(json.dumps({
            "call_id": call.object_id, "out_dir": str(out), "data_dir": str(data), "splits": splits,
            "model": model, "retrieved": retrieved, "spawned": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }, indent=2) + "\n")
        print(f"spawned {call.object_id}; the result goes to Volume mikan-runs:/{out.name}/result.json")
        print(f"collect with: uv run modal run -m mikan.intake.modal_predict --collect --out-dir {out}")
        return
    teacher_batch.remote(job)
    save_result(_read_result(out.name), data, out, splits)


def _read_result(name: str) -> dict | None:
    import json

    try:
        blob = b"".join(runs_volume.read_file(f"{name}/result.json"))
    except (FileNotFoundError, modal.exception.NotFoundError):
        return None
    return json.loads(blob)


def _collect(out: Path) -> None:
    """Fetch a background run's result from the Volume and write the run folder; report if it is still going."""
    import json

    rec_path = JOBS_DIR / f"{out.name}.json"
    if not rec_path.exists():
        raise SystemExit(f"no record of a spawned run in {rec_path}")
    rec = json.loads(rec_path.read_text())
    record = _read_result(out.name)
    if record is None:
        try:
            modal.FunctionCall.from_id(rec["call_id"]).get(timeout=0)
            raise SystemExit("the call finished but wrote no result; check `modal app logs`")
        except TimeoutError:
            print(f"{out.name}: still running (spawned {rec['spawned']}, call {rec['call_id']})")
            return
    save_result(record, Path(rec["data_dir"]), out, rec["splits"])
