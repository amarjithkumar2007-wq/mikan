"""Phase 4 on Modal: quantize the students, evaluate the quantized models, benchmark serving.

Run from the repo root in module mode (plan fixed in ``configs/phase4.json``; ``--plan-file`` runs another plan,
e.g. ``configs/phase7_publish.json``, whose ``"out"`` names its runs folder):

    uv run modal run -m mikan.serve.modal_phase4 --step quantize
    uv run modal run -m mikan.serve.modal_phase4 --step eval --split smoke
    uv run modal run -m mikan.serve.modal_phase4 --step eval --split val
    uv run modal run -m mikan.serve.modal_phase4 --step eval --split golden --variants w4a16,bf16
    uv run modal run -m mikan.serve.modal_phase4 --step bench --systems student:banking77-qwen3-0.6b,teacher:banking77
    uv run modal run -m mikan.serve.modal_phase4 --step gguf-convert        # merged bf16 -> GGUF Q4_K_M
    uv run modal run -m mikan.serve.modal_phase4 --step gguf-eval --split val    # CPU, 2 vCPU per container

``--only`` limits a step to some students. Quantized and merged models live in the ``mikan-models``
Volume; predictions go to ``runs/phase4/<student>-<variant>/`` and benchmarks to ``runs/phase4/bench/``.
Golden is predicted once per variant, after its val run (``mikan.serve.plan.check_eval_allowed``).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

hf_cache = modal.Volume.from_name("mikan-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("mikan-vllm-cache", create_if_missing=True)
models = modal.Volume.from_name("mikan-models", create_if_missing=True)
volumes = {"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache, "/models": models}

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.13.0", "huggingface-hub==0.36.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("mikan")
)
# llmcompressor 0.8.1 writes compressed-tensors 0.12.2, the exact version vLLM 0.13 reads.
quant_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("llmcompressor==0.8.1", "compressed-tensors==0.12.2", "transformers==4.56.2",
                    "torch==2.8.0", "accelerate==1.10.1", "peft==0.22.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("mikan")
)
LLAMA_CPP_COMMIT = "f5e6915c28f10330885fcb9243a93ae98d3115ab"  # bundled by llama-cpp-python 0.3.38
LLAMA_CPP_WHEEL = ("https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.38/"
                   "llama_cpp_python-0.3.38-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl")
gguf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgomp1")
    .run_commands("git clone --filter=blob:none https://github.com/ggml-org/llama.cpp /opt/llama.cpp",
                  f"cd /opt/llama.cpp && git checkout {LLAMA_CPP_COMMIT}")
    .uv_pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cpu")
    .uv_pip_install("transformers==4.57.3", "sentencepiece", "protobuf", "/opt/llama.cpp/gguf-py",
                    f"llama-cpp-python @ {LLAMA_CPP_WHEEL}")
    .add_local_python_source("mikan")
)
app = modal.App("mikan-phase4")


@app.function(image=vllm_image, cpu=4, memory=8192, volumes=volumes, timeout=60 * 60)
def download(model: str) -> float:
    """Fill the weights cache on a CPU container, so no GPU bills for downloads."""
    from huggingface_hub import snapshot_download

    t0 = time.time()
    snapshot_download(model, ignore_patterns=["*.pt", "*.bin", "original/*"])
    hf_cache.commit()
    return time.time() - t0


@app.function(image=quant_image, gpu="L4", cpu=4, memory=32768, volumes=volumes, timeout=60 * 60)
def quantize(name: str, base: str, adapter: str, revision: str, kind: str, calib: list[list[str]],
             scheme: str, max_seq_len: int, system: str | None = None) -> dict:
    """Merge the LoRA adapter into the bf16 base, save it, then GPTQ-quantize it and save that too."""
    import importlib.metadata as md

    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from mikan.train.examples import end_of_turn, student_messages, thinking_kwargs

    models.reload()  # an adapter may have been copied into the Volume (``/models/adapters/...``)
    t0 = time.time()
    try:
        tok = AutoTokenizer.from_pretrained(adapter, revision=revision)  # carries the training chat template
    except AttributeError:  # saved by transformers 5 (extra_special_tokens as a list; the tokens are also in
        # added_tokens_decoder), which this pinned transformers 4.56 cannot read: drop the redundant list
        tok = AutoTokenizer.from_pretrained(adapter, revision=revision, extra_special_tokens={})
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(model, adapter, revision=revision).merge_and_unload()
    merged = f"/models/{name}-bf16"
    model.save_pretrained(merged)
    tok.save_pretrained(merged)
    t_merge = time.time() - t0

    tk = thinking_kwargs(tok)
    stop = end_of_turn(tok, **tk)
    texts = [tok.apply_chat_template(student_messages(text, kind, system), tokenize=False, add_generation_prompt=True,
                                     **tk) + target + stop for text, target in calib]
    ds = Dataset.from_dict({"text": texts}).map(
        lambda s: tok(s["text"], add_special_tokens=False, truncation=True, max_length=max_seq_len),
        remove_columns=["text"])
    t1 = time.time()
    oneshot(model=model, dataset=ds, recipe=GPTQModifier(targets="Linear", scheme=scheme, ignore=["lm_head"]),
            max_seq_length=max_seq_len, num_calibration_samples=len(texts))
    quant = f"/models/{name}-w4a16"
    model.save_pretrained(quant, save_compressed=True)
    tok.save_pretrained(quant)
    models.commit()

    def size(d: str) -> int:
        return sum(p.stat().st_size for p in Path(d).glob("*.safetensors"))

    return {"name": name, "base": base, "adapter": adapter, "revision": revision, "scheme": scheme,
            "n_calibration": len(texts), "calibration_tokens": sum(len(x) for x in ds["input_ids"]),
            "merge_seconds": t_merge, "quantize_seconds": time.time() - t1,
            "bf16_bytes": size(merged), "w4a16_bytes": size(quant),
            "versions": {p: md.version(p) for p in ("llmcompressor", "compressed-tensors", "transformers",
                                                     "torch", "peft")}}


@app.function(image=vllm_image, gpu="L4", volumes=volumes, timeout=60 * 60, scaledown_window=10)
def evaluate(model_dir: str, system: str, texts: list[str], constraint: dict | None, max_tokens: int) -> dict:
    from mikan.intake.vllm_predict import predict

    models.reload()
    constraint = constraint or {}
    return predict(model_dir, system, texts, constraint.get("choice"), json_schema=constraint.get("json"),
                   max_model_len=1024, max_tokens=max_tokens)


@app.function(image=gguf_image, cpu=4, memory=16384, volumes=volumes, timeout=60 * 60)
def gguf_convert(name: str, system: str, texts: list[str], think_block: bool = True) -> dict:
    """Merged bf16 -> GGUF bf16 -> Q4_K_M; checks the hand-rendered prompt against the tokenizer first."""
    import ctypes
    import hashlib
    import importlib.metadata as md
    import os
    import subprocess

    import llama_cpp
    from transformers import AutoTokenizer

    from mikan.serve.gguf import check_render

    models.reload()
    src = f"/models/{name}-bf16"
    check_render(AutoTokenizer.from_pretrained(src), system, texts, think_block)
    f16, q4 = f"/tmp/{name}-bf16.gguf", f"/models/{name}-Q4_K_M.gguf"
    t0 = time.time()
    subprocess.run(["python", "/opt/llama.cpp/convert_hf_to_gguf.py", src, "--outtype", "bf16", "--outfile", f16],
                   check=True)
    params = llama_cpp.llama_model_quantize_default_params()
    params.ftype = llama_cpp.LLAMA_FTYPE_MOSTLY_Q4_K_M
    params.nthread = 4
    rc = llama_cpp.llama_model_quantize(f16.encode(), q4.encode(), ctypes.byref(params))
    if rc != 0:
        raise RuntimeError(f"llama_model_quantize returned {rc}")
    models.commit()
    sha = hashlib.sha256(open(q4, "rb").read()).hexdigest()
    return {"name": name, "llama_cpp_commit": LLAMA_CPP_COMMIT, "llama_cpp_python": md.version("llama-cpp-python"),
            "quant": "Q4_K_M", "bf16_gguf_bytes": os.path.getsize(f16), "q4_k_m_bytes": os.path.getsize(q4),
            "q4_k_m_sha256": sha, "prompt_render_checked": len(texts), "seconds": time.time() - t0}


@app.function(image=gguf_image, cpu=2, memory=4096, volumes=volumes, timeout=60 * 60)
def gguf_predict(model_path: str, system: str, texts: list[str], constraint: dict | None, max_tokens: int,
                 think_block: bool = True) -> dict:
    from mikan.serve.gguf import load, predict

    return predict(load(model_path, threads=2), system, texts, constraint, max_tokens, think_block)


def _bench(gpu: str, model: str, system, texts: list[str], constraint: dict | None, max_tokens: int,
           max_model_len: int, dtype: str, passes: list[dict]) -> dict:
    """``passes`` are ``{"start", "n", "concurrency"}`` over disjoint item ranges; the first is the warmup."""
    import torch

    from mikan.serve.bench import load, start_server, tail

    models.reload()
    proc, startup = start_server(model, max_model_len, dtype)
    try:
        results = []
        for p in passes:
            a, b, c = p["start"], p["start"] + p["n"], p["concurrency"]
            sys_ab = system[a:b] if isinstance(system, list) else system
            records, wall = load(sys_ab, texts[a:b], constraint, max_tokens, concurrency=c)
            results.append({**p, "wall": wall, "records": records})
        return {"gpu": gpu, "device": torch.cuda.get_device_name(0), "model": model, "startup_seconds": startup,
                "passes": results, "server_log_tail": tail("/tmp/vllm.log", 40)}
    finally:
        proc.terminate()
        proc.wait(timeout=60)


@app.function(image=vllm_image, gpu="L4", cpu=4, memory=16384, volumes=volumes, timeout=60 * 60,
              scaledown_window=10)
def bench_l4(**kw) -> dict:
    return _bench("L4", **kw)


@app.function(image=vllm_image, gpu="L40S", cpu=8, memory=32768, volumes=volumes, timeout=60 * 60,
              scaledown_window=10)
def bench_l40s(**kw) -> dict:
    return _bench("L40S", **kw)


def _context_length(system) -> int:
    longest = max(system, key=len) if isinstance(system, list) else system
    n = 1024
    while n < len(longest) // 3 + 512:  # ~3 characters per token is a safe overestimate
        n *= 2
    return n


def _students(cfg: dict, only: str) -> list[str]:
    names = list(cfg["students"])
    if only:
        wanted = [x.strip() for x in only.split(",") if x.strip()]
        unknown = set(wanted) - set(names)
        if unknown:
            raise SystemExit(f"unknown students {sorted(unknown)}; known: {names}")
        names = wanted
    return names


@app.local_entrypoint()
def main(step: str, only: str = "", split: str = "smoke", variants: str = "w4a16,w4a16-free,bf16",
         systems: str = "", smoke: bool = False, force: bool = False, plan_file: str = "configs/phase4.json"):
    from mikan.intake.runs import write_run
    from mikan.serve import plan
    from mikan.train.gen import postprocess
    from mikan.serve.gguf import has_think_block
    from mikan.train.examples import student_system, task_kind

    cfg = plan.load_config(plan.REPO / plan_file)
    out = plan.out_dir(cfg)

    if step == "quantize":
        q = cfg["quantization"]
        for name in _students(cfg, only):
            s = cfg["students"][name]
            data = plan.REPO / cfg["tasks"][s["task"]]["data"]
            kind = task_kind(data)
            calib = plan.calibration_pairs(cfg, s["task"])
            print(f"{name}: merge + {q['scheme']} GPTQ with {len(calib)} calibration items", flush=True)
            meta = quantize.remote(name, s["base"], s["adapter"], s["revision"], kind, calib,
                                   q["scheme"], q["calibration"]["max_seq_len"], student_system(data, kind))
            (out / "quantize").mkdir(parents=True, exist_ok=True)
            (out / "quantize" / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n")
            print(f"  bf16 {meta['bf16_bytes'] / 1e9:.2f} GB -> w4a16 {meta['w4a16_bytes'] / 1e9:.2f} GB, "
                  f"GPTQ {meta['quantize_seconds']:.0f}s", flush=True)

    elif step == "eval":
        wanted = [v.strip() for v in variants.split(",") if v.strip()]
        calls = []
        for name in _students(cfg, only):
            req = plan.student_request(cfg, name, split)
            kind = task_kind(plan.REPO / cfg["tasks"][cfg["students"][name]["task"]]["data"])
            for v in wanted:
                if split == "golden" and v in plan.VAL_ONLY:
                    continue
                plan.check_eval_allowed(name, v, split, out, force)
                model_dir = f"/models/{name}-{'bf16' if v == 'bf16' else 'w4a16'}"
                cons = None if v.endswith("-free") else req["constraint"]
                calls.append((name, v, kind, req, evaluate.spawn(model_dir, req["system"], req["texts"], cons,
                                                                 req["max_tokens"])))
        for name, v, kind, req, call in calls:
            res = call.get()
            preds = [postprocess(p, first_line=kind == "labels") for p in res["preds"]]
            meta = {"student": name, "variant": v, "engine": "vllm==0.13.0", "gpu": "L4",
                    "student_config": cfg["students"][name], "quantization": cfg["quantization"],
                    **{k: x for k, x in res.items() if k != "preds"}}
            score = write_run(plan.run_dir(name, v, out), split, req["rows"], preds, meta,
                              schema=req["constraint"].get("json") if kind == "json" else None)
            print(f"{name:>26} {v:>10} {split}: n={len(preds)} score vs gold {score:.4f} "
                  f"(generate {res['gen_seconds']:.0f}s)", flush=True)

    elif step == "gguf-convert":
        (out / "gguf").mkdir(parents=True, exist_ok=True)
        calls = []
        for name in _students(cfg, only):
            texts = [t for sp in ("val", "golden") for t in plan.student_request(cfg, name, sp)["texts"]]
            system = plan.student_request(cfg, name, "smoke")["system"]
            calls.append((name, gguf_convert.spawn(name, system, texts,
                                                   has_think_block(cfg["students"][name]["base"]))))
        for name, call in calls:
            meta = call.get()
            (out / "gguf" / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n")
            print(f"{name}: Q4_K_M {meta['q4_k_m_bytes'] / 1e9:.2f} GB (bf16 GGUF {meta['bf16_gguf_bytes'] / 1e9:.2f} GB), "
                  f"prompt rendering checked on {meta['prompt_render_checked']} texts", flush=True)

    elif step == "gguf-eval":
        v, chunk = "q4_k_m", 100
        calls = []
        for name in _students(cfg, only):
            plan.check_eval_allowed(name, v, split, out, force)
            req = plan.student_request(cfg, name, split)
            path = f"/models/{name}-Q4_K_M.gguf"
            think = has_think_block(cfg["students"][name]["base"])
            parts = [gguf_predict.spawn(path, req["system"], req["texts"][i:i + chunk], req["constraint"],
                                        req["max_tokens"], think) for i in range(0, len(req["texts"]), chunk)]
            calls.append((name, req, parts))
        for name, req, parts in calls:
            kind = task_kind(plan.REPO / cfg["tasks"][cfg["students"][name]["task"]]["data"])
            res = [p.get() for p in parts]
            raw = [x for r in res for x in r["preds"]]
            secs = [x for r in res for x in r["seconds"]]
            preds = [postprocess(p, first_line=kind == "labels") for p in raw]
            meta = {"student": name, "variant": v, "engine": "llama-cpp-python 0.3.38 (CPU)", "cpu": 2,
                    "threads": 2, "gguf": json.loads((out / "gguf" / f"{name}.json").read_text()),
                    "seconds_per_request_p50": plan.percentile(secs, 50),
                    "seconds_per_request_p95": plan.percentile(secs, 95),
                    "seconds_per_request_mean": sum(secs) / len(secs)}
            score = write_run(plan.run_dir(name, v, out), split, req["rows"], preds, meta,
                              schema=req["constraint"].get("json") if kind == "json" else None)
            print(f"{name:>26} {v} {split}: n={len(preds)} score vs gold {score:.4f}, "
                  f"p50 {meta['seconds_per_request_p50']:.2f}s per request on 2 vCPU", flush=True)

    elif step == "bench":
        b = cfg["benchmark"]
        passes = plan.bench_passes(cfg, smoke)
        n_texts = passes[-1]["start"] + passes[-1]["n"]
        calls = []
        for item in [x.strip() for x in systems.split(",") if x.strip()]:
            role, name = item.split(":", 1)
            if role == "student":
                req = plan.student_request(cfg, name, "val")
                model, dtype, gpu = f"/models/{name}-w4a16", "auto", b["gpus"]["student"]
            elif role == "teacher":
                t = cfg["tasks"][name]["teacher"]
                req = plan.teacher_request(cfg, name, "val")
                model, dtype, gpu = t["model"], t["dtype"], b["gpus"]["teacher"]
                print(f"  {name} teacher weights cached in {download.remote(model):.0f}s (CPU)", flush=True)
            else:
                raise SystemExit("systems are student:<name> or teacher:<task>")
            if len(req["rows"]) < n_texts:
                raise SystemExit(f"{name}: val has {len(req['rows'])} items, the passes need {n_texts}")
            system = req["system"][:n_texts] if isinstance(req["system"], list) else req["system"]
            fn = bench_l4 if gpu == "L4" else bench_l40s
            kw = dict(model=model, system=system, texts=req["texts"][:n_texts], constraint=req["constraint"],
                      max_tokens=req["max_tokens"], max_model_len=_context_length(system), dtype=dtype,
                      passes=passes)
            calls.append((f"{role}-{name}", gpu, req, fn.spawn(**kw)))
        for tag, gpu, req, call in calls:
            res = call.get()
            rates = plan.usd_per_hour(cfg, gpu)
            d = out / "bench" / (tag + ("-smoke" if smoke else ""))
            d.mkdir(parents=True, exist_ok=True)
            summary = {"system": tag, "gpu": gpu, "device": res["device"], "model": res["model"],
                       "startup_seconds": res["startup_seconds"], "rates_usd_per_hour": rates, "passes": []}
            structured = "json" in req["constraint"]
            for p in res["passes"]:
                if p["name"] == "warmup":
                    continue
                s = plan.summarize(p["records"], p["wall"], rates)
                recs = sorted(p["records"], key=lambda r: r["i"])  # i is the index within the pass
                preds = [postprocess(r["pred"], first_line=not structured) for r in recs]
                score = write_run(d, p["name"], req["rows"][p["start"]:p["start"] + p["n"]], preds,
                                  {"system": tag, "concurrency": p["concurrency"], "start": p["start"]},
                                  schema=req["constraint"].get("json") if structured else None)
                summary["passes"].append({"name": p["name"], "concurrency": p["concurrency"], **s,
                                          "score_vs_gold": score})
                print(f"{tag:>32} {p['name']:>10} c={p['concurrency']:>3} n={s['n']:>4}: "
                      f"p50 {s['latency_p50_ms']:.0f} ms, "
                      f"p95 {s['latency_p95_ms']:.0f} ms, {s['requests_per_second']:.1f} req/s, "
                      f"${s['usd_per_1k_calls_container']:.4f}/1k calls, score {score:.3f}", flush=True)
            (d / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            (d / "server_log_tail.txt").write_text(res["server_log_tail"])
    else:
        raise SystemExit("step is quantize, eval or bench")
