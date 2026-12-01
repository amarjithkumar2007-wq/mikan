"""Publish Mikan adapters and labels to the Hugging Face organization (``mikan-research``).

    uv run --with huggingface_hub python -m mikan.publish_hf stage    # writes build/hf/
    uv run --with huggingface_hub python -m mikan.publish_hf upload   # creates private repos, uploads
    uv run --with huggingface_hub python -m mikan.publish_hf stage --task massive   # MASSIVE adapters + dataset
    uv run --with huggingface_hub python -m mikan.publish_hf upload --task massive
    uv run --with huggingface_hub python -m mikan.publish_hf upload --cards-only --allow-public   # cards only
    uv run --with huggingface_hub python -m mikan.publish_hf stage --task all   # everything, incl. 4-bit models
    uv run --with huggingface_hub python -m mikan.publish_hf upload --task quantized        # 4-bit model repos
    uv run --with huggingface_hub python -m mikan.publish_hf upload --task quantized-data --allow-public

``stage`` copies each kept adapter plus its run metadata into ``build/hf/<repo>/`` and
writes a model card; the dataset repo gets the splits, teacher labels and every student
run's predictions. ``upload`` creates missing repos as private and never changes an
existing repo's visibility; uploading into a repo that is already public needs
``--allow-public``, so updating a published artifact is always deliberate.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .train.examples import STUDENT_FRAMES_SYSTEM, STUDENT_SYSTEM

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs" / "kaggle" / "mikan-sft-phase2" / "runs"
TEACHER = REPO / "runs" / "teacher-qwen3-30b-a3b-instruct-2507-fp8-10shot"
SUMMARY = REPO / "reports" / "phase2" / "summary.json"
STAGE = REPO / "build" / "hf"
DATASET = "banking77-distill"
NAMESPACE = "mikan-research"
CODE_URL = "https://github.com/mikan-research/mikan"
DOCS_URL = f"{CODE_URL}/tree/master/docs"

MODELS = {  # run name -> repo name
    "sft-qwen3-0.6b-teacher-full": "banking77-qwen3-0.6b-lora",
    "sft-qwen3-1.7b-teacher-full": "banking77-qwen3-1.7b-lora",
    "sft-qwen3-4b-teacher-full": "banking77-qwen3-4b-lora",
    "sft-qwen3-1.7b-gold-full": "banking77-qwen3-1.7b-gold-lora",
    "sft-qwen3-4b-gold-full": "banking77-qwen3-4b-gold-lora",
}
ADAPTER_FILES = ["adapter_config.json", "adapter_model.safetensors", "tokenizer.json",
                 "tokenizer_config.json", "chat_template.jinja"]


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def model_index(repo: str, task_type: str, task_name: str, dataset: str, dataset_id: str, split: str,
                metric: str, metric_name: str, value: float, config: str | None = None) -> str:
    """``model-index`` front matter, so the Hub shows the golden result in the card's side panel."""
    cfg = f"\n      config: {config}" if config else ""
    return f"""model-index:
- name: {repo}
  results:
  - task:
      type: {task_type}
      name: {task_name}
    dataset:
      name: {dataset}
      type: {dataset_id}{cfg}
      split: {split}
    metrics:
    - type: {metric}
      value: {pct(value)}
      name: {metric_name}
"""


def models_list(user: str, repos: list[str]) -> str:
    return "\n".join(f"- [`{user}/{r}`](https://huggingface.co/{user}/{r})" for r in repos)


# Phase 4: merged + 4-bit (GPTQ W4A16) students, served with vLLM. Plan in configs/phase4.json.
QUANT = REPO / "build" / "quant"  # downloaded from the mikan-models Modal Volume
PHASE4_RUNS = REPO / "runs" / "phase4"
PHASE4_REPORTS = REPO / "reports" / "phase4"
QUANT_MODELS = {  # Phase 4 student name -> repo name
    "banking77-qwen3-0.6b": "banking77-qwen3-0.6b-w4a16",
    "massive-qwen3-0.6b-grpo": "massive-qwen3-0.6b-grpo-w4a16",
    "massive-qwen3-1.7b-grpo": "massive-qwen3-1.7b-grpo-w4a16",
}
QUANT_FILES = ["config.json", "generation_config.json", "model.safetensors", "recipe.yaml", "tokenizer.json",
               "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json", "added_tokens.json",
               "vocab.json", "merges.txt"]


def _phase4_config() -> dict:
    return json.loads((REPO / "configs" / "phase4.json").read_text())


def quantized_of(adapter_repo: str) -> str | None:
    """The 4-bit repo built from an adapter repo, if any (for a link on the adapter's card)."""
    for name, s in _phase4_config()["students"].items():
        if s["adapter"].split("/")[-1] == adapter_repo:
            return QUANT_MODELS[name]
    return None


GGUF = REPO / "build" / "gguf"  # downloaded from the mikan-models Modal Volume
GGUF_MODELS = {name: repo.replace("-w4a16", "-gguf") for name, repo in QUANT_MODELS.items()}
SPACE = "demo"  # the Space mikan-research/demo, source in spaces/demo/


def _link(user: str, repo: str) -> str:
    return f"[`{user}/{repo}`](https://huggingface.co/{user}/{repo})"


def quantized_line(user: str, adapter_repo: str) -> str:
    q = quantized_of(adapter_repo)
    if not q:
        return ""
    name = next(n for n, r in QUANT_MODELS.items() if r == q)
    return (f"Merged 4-bit versions, each evaluated on the same test split: {_link(user, q)} for vLLM and "
            f"{_link(user, GGUF_MODELS[name])} (GGUF) for llama.cpp on CPU.\n")


def quantized_dataset_section(user: str, task: str) -> str:
    names = [n for n, s in _phase4_config()["students"].items() if s["task"] == task]
    repos = [r for n in names for r in (QUANT_MODELS[n], GGUF_MODELS[n])]
    return ("\nMerged 4-bit versions of some adapters, for vLLM (W4A16) and llama.cpp (GGUF). Their predictions are in "
            "`quantized/<repo>/`: val and golden predictions of the 4-bit model (and of the merged unquantized model "
            "for W4A16), the quantization record, and the serving benchmark.\n\n" + models_list(user, repos) + "\n")


def _phase4(name: str) -> dict:
    cfg = _phase4_config()
    s = cfg["students"][name]
    rows = {r["comparison"]: r for r in json.loads((PHASE4_REPORTS / "golden_summary.json").read_text())
            if r["student"] == name}
    vs_orig = json.loads((PHASE4_REPORTS / f"{name}-w4a16-vs-original" / "report.json").read_text())

    def bench(tag: str) -> dict:
        return {p["name"]: p for p in json.loads((PHASE4_RUNS / "bench" / tag / "summary.json").read_text())["passes"]}

    return {"cfg": cfg, "student": s, "teacher": rows["w4a16-vs-teacher"], "orig": rows["w4a16-vs-original"],
            "mcnemar_p": vs_orig["mcnemar"]["p_exact"], "n": vs_orig["n_items"],
            "quant": json.loads((PHASE4_RUNS / "quantize" / f"{name}.json").read_text()),
            "bench_student": bench(f"student-{name}"), "bench_teacher": bench(f"teacher-{s['task']}")}


LABELS_USAGE = '''```bash
vllm serve REPO --max-model-len 1024
```

```python
from huggingface_hub import hf_hub_download
from openai import OpenAI

labels = open(hf_hub_download("USER/banking77-distill", "banking77/labels.txt", repo_type="dataset")).read().split()
client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
r = client.chat.completions.create(
    model="REPO", temperature=0, max_tokens=24,
    messages=[{"role": "system", "content": "SYSTEM"},
              {"role": "user", "content": "I still have not received my new card"}],
    extra_body={"structured_outputs": {"choice": labels}, "chat_template_kwargs": {"enable_thinking": False}})
print(r.choices[0].message.content)
```'''

FRAMES_USAGE = '''```bash
vllm serve REPO --max-model-len 1024
```

```python
from huggingface_hub import hf_hub_download
from openai import OpenAI

def read(name):
    return open(hf_hub_download("USER/massive-distill", f"massive/{name}", repo_type="dataset")).read().split()

slot = {"type": "object", "required": ["type", "value"], "additionalProperties": False,
        "properties": {"type": {"type": "string", "enum": read("slot_types.txt")},
                       "value": {"type": "string", "minLength": 1}}}
schema = {"type": "object", "required": ["intent", "slots"], "additionalProperties": False,
          "properties": {"intent": {"type": "string", "enum": read("intents.txt")},
                         "slots": {"type": "array", "items": slot}}}
client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
r = client.chat.completions.create(
    model="REPO", temperature=0, max_tokens=96,
    messages=[{"role": "system", "content": "SYSTEM"},
              {"role": "user", "content": "wake me up at nine am on friday"}],
    extra_body={"structured_outputs": {"json": schema}, "chat_template_kwargs": {"enable_thinking": False}})
print(r.choices[0].message.content)
```'''


def quant_card(user: str, name: str) -> str:
    p = _phase4(name)
    s, t, o, q = p["student"], p["teacher"], p["orig"], p["quant"]
    repo, adapter, base = QUANT_MODELS[name], s["adapter"], s["base"]
    frames = s["task"] == "massive"
    teacher_desc = ("Qwen3-30B-A3B-Instruct-2507, 4-bit GPTQ, 8 retrieved examples" if frames
                    else "Qwen3-30B-A3B-Instruct-2507-FP8, 10-shot")
    metric = "Exact frame match" if frames else "Accuracy"
    delta = 3 if frames else 2
    dataset = MASSIVE_DATASET if frames else DATASET
    test = (f"MASSIVE en-US test split, {p['n']:,} items, ground-truth frames" if frames
            else f"Banking77 test split, {p['n']:,} items, ground truth")
    bs, bt = p["bench_student"], p["bench_teacher"]
    tcfg = p["cfg"]["tasks"][s["task"]]["teacher"]
    usage = (FRAMES_USAGE if frames else LABELS_USAGE).replace("REPO", f"{user}/{repo}").replace("USER", user) \
        .replace("SYSTEM", STUDENT_FRAMES_SYSTEM if frames else STUDENT_SYSTEM)
    validity = ""
    if frames:
        n_invalid = round((1 - o["b_valid"]) * p["n"])
        validity = (f" Valid frames {100 * o['b_valid']:.2f}%: decoding was constrained to the frame JSON schema, but "
                    f"{n_invalid} output{'s' if n_invalid != 1 else ''} still used an intent or slot type outside "
                    "it, because the xgrammar version in vLLM 0.13 (vLLM's default grammar backend) also accepts "
                    "crossed values for some string enums (for example `takeaway_addcontact` from "
                    "`email_addcontact` and `takeaway_query`). Such outputs count as wrong. This is xgrammar issue "
                    "[#618](https://github.com/mlc-ai/xgrammar/issues/618), fixed in xgrammar 0.2.1, which vLLM "
                    "requires from 0.24; on older versions, validate outputs before use.")
    tags = ["semantic-parsing", "slot-filling", "massive"] if frames else ["intent-classification", "banking77"]
    tag_lines = "\n".join(f"- {x}" for x in ["distillation", "gptq", "w4a16", "compressed-tensors", "vllm", *tags])
    mi = model_index(repo, "text-generation" if frames else "text-classification",
                     "Semantic parsing (intent and slots)" if frames else "Intent classification",
                     "MASSIVE en-US" if frames else "Banking77",
                     "AmazonScience/massive" if frames else "PolyAI/banking77", "test",
                     "exact_match" if frames else "accuracy", metric, o["b_score"],
                     config="en-US" if frames else None)
    return f"""---
base_model: {base}
base_model_relation: finetune
library_name: transformers
license: apache-2.0
datasets:
- {'AmazonScience/massive' if frames else 'PolyAI/banking77'}
- {user}/{dataset}
pipeline_tag: text-generation
tags:
{tag_lines}
{mi}---

# {base.split('/')[-1]} {'MASSIVE en-US frame parser' if frames else 'Banking77 intent classifier'}, 4-bit (W4A16)

The LoRA adapter [`{adapter}`](https://huggingface.co/{adapter}) merged into `{base}` and quantized to 4-bit weights
(GPTQ, W4A16, group size 128) in compressed-tensors format, for serving with vLLM. Part of [Mikan]({CODE_URL}), a
pipeline that distils a large model's behaviour on one narrow task into a small model and tests non-inferiority with
a pre-registered margin. Documentation: [docs]({DOCS_URL}). Data and predictions:
[`{user}/{dataset}`](https://huggingface.co/datasets/{user}/{dataset}).
A GGUF version for llama.cpp on CPU is {_link(user, GGUF_MODELS[name])}.{space_line(user, name)}

## Results ({test})

| | {metric} |
|---|---|
| This model (4-bit, vLLM, constrained decoding) | {pct(o['b_score'])}% |
| Unquantized adapter | {pct(o['a_score'])}% |
| Teacher ({teacher_desc}) | {pct(t['a_score'])}% |

Gap (teacher - this model): {pct(t['diff_a_minus_b'])} points, 95% paired bootstrap CI [{pct(t['ci'][0])}, {pct(t['ci'][1])}].
Non-inferiority margin {delta} points: **{t['decision']}**. Cost of quantization (unquantized adapter - this model):
{pct(o['diff_a_minus_b'])} points [{pct(o['ci'][0])}, {pct(o['ci'][1])}], McNemar p = {p['mcnemar_p']:.2g}.{validity}
The quantization recipe and the decision rule were fixed before the test split was predicted, once; see
`configs/phase4.json` in the repository.

## Serving

Measured with `vllm serve` (vLLM 0.13) on one GPU on Modal, with validation inputs. Cost is Modal's hourly rate for
the container (GPU, CPU and memory) times the time to answer 768 requests at 64 concurrent, excluding start-up.

| | GPU | Latency p50 / p95, one request at a time | Requests per second, 64 concurrent | $ per 1,000 calls |
|---|---|---|---|---|
| This model | L4 | {bs['latency']['latency_p50_ms']:.0f} / {bs['latency']['latency_p95_ms']:.0f} ms | {bs['throughput']['requests_per_second']:.0f} | {bs['throughput']['usd_per_1k_calls_container']:.4f} |
| Teacher (`{tcfg['model']}`) | L40S | {bt['latency']['latency_p50_ms']:.0f} / {bt['latency']['latency_p95_ms']:.0f} ms | {bt['throughput']['requests_per_second']:.0f} | {bt['throughput']['usd_per_1k_calls_container']:.4f} |

The teacher's prompt is {bt['throughput']['prompt_tokens_mean']:,.0f} tokens on average ({'retrieved examples per request' if frames else 'a shared prefix of labels and examples, cached'}); this model's is {bs['throughput']['prompt_tokens_mean']:.0f}.

## Usage

The prompt is a short system message with no {'intent or slot lists' if frames else 'label list'}; thinking is off.
Decoding is constrained to {'the frame JSON schema' if frames else 'the 77 labels'}, as in the evaluation.

{usage}

## Quantization

LoRA merged into the bf16 base with PEFT `merge_and_unload`, then GPTQ W4A16 (group size 128, `lm_head` kept in
bf16) with llm-compressor {q['versions']['llmcompressor']} (compressed-tensors {q['versions']['compressed-tensors']}). Calibration: {q['n_calibration']} training
items in the training format (the student prompt plus the teacher's {'frame' if frames else 'label'}), never validation or test
items. Weights: {q['bf16_bytes'] / 1e9:.2f} GB in bf16, {q['w4a16_bytes'] / 1e9:.2f} GB quantized (the embedding matrix stays bf16).
`recipe.yaml` is the llm-compressor recipe.

{'MASSIVE (Amazon, CC-BY-4.0): FitzGerald et al., 2022, "MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset with 51 Typologically-Diverse Languages".' if frames else 'Banking77 (PolyAI, CC-BY-4.0): Casanueva et al., 2020, "Efficient Intent Detection with Dual Sentence Encoders".'}
"""


SPACE_STUDENTS = ("banking77-qwen3-0.6b", "massive-qwen3-0.6b-grpo")  # the GGUF models the demo Space runs


def space_line(user: str, name: str) -> str:
    if name not in SPACE_STUDENTS:
        return ""
    return (f" Try the GGUF version in your browser in the "
            f"[demo Space](https://huggingface.co/spaces/{user}/{SPACE}).")


def gguf_card(user: str, name: str) -> str:
    p = _phase4(name)
    s, q = p["student"], json.loads((PHASE4_RUNS / "gguf" / f"{name}.json").read_text())
    rows = {r["comparison"]: r for r in json.loads((PHASE4_REPORTS / "golden_summary.json").read_text())
            if r["student"] == name}
    t, o, w = rows["q4_k_m-vs-teacher"], rows["q4_k_m-vs-original"], rows["q4_k_m-vs-w4a16"]
    run = json.loads((PHASE4_RUNS / f"{name}-q4_k_m" / "golden_meta.json").read_text())
    repo, adapter, base = GGUF_MODELS[name], s["adapter"], s["base"]
    frames = s["task"] == "massive"
    file = f"{repo}-Q4_K_M.gguf"
    metric = "Exact frame match" if frames else "Accuracy"
    dataset = MASSIVE_DATASET if frames else DATASET
    teacher_desc = ("Qwen3-30B-A3B-Instruct-2507, 4-bit GPTQ, 8 retrieved examples" if frames
                    else "Qwen3-30B-A3B-Instruct-2507-FP8, 10-shot")
    test = (f"MASSIVE en-US test split, {p['n']:,} items, ground-truth frames" if frames
            else f"Banking77 test split, {p['n']:,} items, ground truth")
    system = STUDENT_FRAMES_SYSTEM if frames else STUDENT_SYSTEM
    tags = ["semantic-parsing", "slot-filling", "massive"] if frames else ["intent-classification", "banking77"]
    tag_lines = "\n".join(f"- {x}" for x in ["distillation", "gguf", "llama-cpp", *tags])
    mi = model_index(repo, "text-generation" if frames else "text-classification",
                     "Semantic parsing (intent and slots)" if frames else "Intent classification",
                     "MASSIVE en-US" if frames else "Banking77",
                     "AmazonScience/massive" if frames else "PolyAI/banking77", "test",
                     "exact_match" if frames else "accuracy", metric, o["b_score"],
                     config="en-US" if frames else None)
    if frames:
        constraint = '''def read(name):
    return open(hf_hub_download("USER/massive-distill", f"massive/{name}", repo_type="dataset")).read().split()

slot = {"type": "object", "required": ["type", "value"], "additionalProperties": False,
        "properties": {"type": {"type": "string", "enum": read("slot_types.txt")},
                       "value": {"type": "string", "minLength": 1}}}
schema = {"type": "object", "required": ["intent", "slots"], "additionalProperties": False,
          "properties": {"intent": {"type": "string", "enum": read("intents.txt")},
                         "slots": {"type": "array", "items": slot}}}
grammar = LlamaGrammar.from_json_schema(json.dumps(schema))'''
        example, max_tokens, extra_import = "wake me up at nine am on friday", 96, "import json\n"
    else:
        constraint = '''labels = open(hf_hub_download("USER/banking77-distill", "banking77/labels.txt", repo_type="dataset")).read().split()
grammar = LlamaGrammar.from_string("root ::= " + " | ".join(f'"{x}"' for x in labels))'''
        example, max_tokens, extra_import = "I still have not received my new card", 24, ""
    usage = f'''```python
{extra_import}from huggingface_hub import hf_hub_download
from llama_cpp import Llama, LlamaGrammar

llm = Llama(hf_hub_download("{user}/{repo}", "{file}"), n_ctx=1024, verbose=False)
{constraint.replace("USER", user)}

def prompt(text):  # Qwen3 chat format, thinking off, exactly as in training
    return ("<|im_start|>system\\n{system}<|im_end|>\\n"
            f"<|im_start|>user\\n{{text}}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n")

out = llm.create_completion(prompt("{example}"), max_tokens={max_tokens}, temperature=0, grammar=grammar)
print(out["choices"][0]["text"])
```'''
    space = (f"\nTry it in the [demo Space](https://huggingface.co/spaces/{user}/{SPACE}), which runs this file in "
             "your browser with wllama (llama.cpp in WebAssembly; its llama.cpp build is newer than the evaluation's, "
             "so a few outputs differ: 93% (frames) and 98% (banking) identical on 300 validation items, same "
             "accuracy).\n" if name in SPACE_STUDENTS else "")
    caveat = ""
    if name == "massive-qwen3-1.7b-grpo":
        caveat = ("\nAt Q4_K_M this 1.7B model loses more than the 0.6B one (both pass), so for CPU use "
                  f"{_link(user, GGUF_MODELS['massive-qwen3-0.6b-grpo'])} is both better and faster.\n")
    return f"""---
base_model: {base}
base_model_relation: finetune
license: apache-2.0
datasets:
- {'AmazonScience/massive' if frames else 'PolyAI/banking77'}
- {user}/{dataset}
pipeline_tag: text-generation
tags:
{tag_lines}
{mi}---

# {base.split('/')[-1]} {'MASSIVE en-US frame parser' if frames else 'Banking77 intent classifier'}, GGUF Q4_K_M

The LoRA adapter [`{adapter}`](https://huggingface.co/{adapter}) merged into `{base}`, converted to GGUF and quantized
to Q4_K_M with llama.cpp, for CPU inference. Part of [Mikan]({CODE_URL}), a pipeline that distils a large model's
behaviour on one narrow task into a small model and tests non-inferiority with a pre-registered margin.
Documentation: [docs]({DOCS_URL}). Data and predictions: [`{user}/{dataset}`](https://huggingface.co/datasets/{user}/{dataset}).
A W4A16 version for vLLM on GPU is {_link(user, QUANT_MODELS[name])}.
{space}{caveat}
## Results ({test})

| | {metric} |
|---|---|
| This model (Q4_K_M, llama.cpp, grammar-constrained) | {pct(o['b_score'])}% |
| W4A16 version (vLLM) | {pct(w['a_score'])}% |
| Unquantized adapter | {pct(o['a_score'])}% |
| Teacher ({teacher_desc}) | {pct(t['a_score'])}% |

Gap (teacher - this model): {pct(t['diff_a_minus_b'])} points, 95% paired bootstrap CI [{pct(t['ci'][0])}, {pct(t['ci'][1])}].
Non-inferiority margin {3 if frames else 2} points: **{t['decision']}**. Cost of quantization (unquantized adapter - this model):
{pct(o['diff_a_minus_b'])} points [{pct(o['ci'][0])}, {pct(o['ci'][1])}], McNemar p = {o['mcnemar_p']:.2g}. Valid outputs
{100 * o['b_valid']:.2f}%. The quantization recipe and the decision rule were fixed before the test split was predicted,
once; see `configs/phase4.json` in the repository.

Speed: {run['seconds_per_request_p50']:.2f} s per request (median; p95 {run['seconds_per_request_p95']:.2f} s) on 2 vCPUs with 2 threads, one
request at a time, measured on Modal CPU containers during the test-split run.

## Usage

The prompt is a short system message with no {'intent or slot lists' if frames else 'label list'}, in Qwen3's chat
format with thinking off. Decoding is constrained with a llama.cpp grammar, as in the evaluation.

{usage}

## Conversion

The merged bf16 model was converted with `convert_hf_to_gguf.py` (`--outtype bf16`) at llama.cpp commit
`{q['llama_cpp_commit'][:9]}` and quantized to Q4_K_M with default parameters (no importance matrix) through
llama-cpp-python {q['llama_cpp_python']}, which bundles that commit. File: `{file}`, {q['q4_k_m_bytes'] / 1e9:.2f} GB,
SHA-256 `{q['q4_k_m_sha256']}`.

{'MASSIVE (Amazon, CC-BY-4.0): FitzGerald et al., 2022, "MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset with 51 Typologically-Diverse Languages".' if frames else 'Banking77 (PolyAI, CC-BY-4.0): Casanueva et al., 2020, "Efficient Intent Detection with Dual Sentence Encoders".'}
"""


def stage_gguf(user: str) -> None:
    """Stage the GGUF repos and add their predictions to the datasets' ``quantized/`` folders."""
    cfg = _phase4_config()
    for name, repo in GGUF_MODELS.items():
        d, src = STAGE / repo, GGUF / f"{name}-Q4_K_M.gguf"
        if not src.exists():
            raise SystemExit(f"{src} missing; download it from the mikan-models Volume first")
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        _link_or_copy(src, d / f"{repo}-Q4_K_M.gguf")
        (d / "README.md").write_text(gguf_card(user, name))
        dataset = MASSIVE_DATASET if cfg["students"][name]["task"] == "massive" else DATASET
        out = STAGE / dataset / "quantized" / repo
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        for f in (PHASE4_RUNS / f"{name}-q4_k_m").glob("*.json*"):
            if f.name.startswith(("val_", "golden_")):
                shutil.copy(f, out / f"q4_k_m_{f.name}")
        shutil.copy(PHASE4_RUNS / "gguf" / f"{name}.json", out / "quantize.json")
    print(f"staged {len(GGUF_MODELS)} GGUF models in {STAGE}/")


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copy(src, dst)


def stage_quantized(user: str) -> None:
    """Stage the 4-bit repos and the ``quantized/`` folders of both datasets. Run after the other stages."""
    cfg = _phase4_config()
    for name, repo in QUANT_MODELS.items():
        d, src = STAGE / repo, QUANT / f"{name}-w4a16"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for f in QUANT_FILES:
            if (src / f).exists() and f != "tokenizer.json":
                _link_or_copy(src / f, d / f)
        # Calibration tokenized with truncation at 256, which the saved tokenizer.json kept. Publish the
        # adapter's own tokenizer.json instead, after checking that truncation is the only difference.
        adapter_tok = STAGE / cfg["students"][name]["adapter"].split("/")[-1] / "tokenizer.json"
        a, b = json.loads((src / "tokenizer.json").read_text()), json.loads(adapter_tok.read_text())
        if {**a, "truncation": None} != b:
            raise SystemExit(f"{name}: tokenizer.json differs from the adapter's beyond truncation")
        shutil.copy(adapter_tok, d / "tokenizer.json")
        missing = [f for f in ("config.json", "model.safetensors", "tokenizer.json", "chat_template.jinja")
                   if not (d / f).exists()]
        if missing:
            raise SystemExit(f"{src} lacks {missing}; download it from the mikan-models Volume first")
        (d / "README.md").write_text(quant_card(user, name))
        dataset = MASSIVE_DATASET if cfg["students"][name]["task"] == "massive" else DATASET
        out = STAGE / dataset / "quantized" / repo
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        for variant in ("w4a16", "bf16"):
            for f in (PHASE4_RUNS / f"{name}-{variant}").glob("[vg]*_*.json*"):  # val/golden preds and meta
                if f.name.startswith(("val_", "golden_")):
                    shutil.copy(f, out / f"{variant}_{f.name}")
        shutil.copy(PHASE4_RUNS / "quantize" / f"{name}.json", out / "quantize.json")
        shutil.copy(PHASE4_RUNS / "bench" / f"student-{name}" / "summary.json", out / "serving_benchmark.json")
    for task, dataset in (("banking77", DATASET), ("massive", MASSIVE_DATASET)):
        shutil.copy(PHASE4_RUNS / "bench" / f"teacher-{task}" / "summary.json",
                    STAGE / dataset / "quantized" / "teacher_serving_benchmark.json")
    print(f"staged {len(QUANT_MODELS)} quantized models in {STAGE}/")


def model_card(user: str, row: dict, teacher_acc: float) -> str:
    meta = json.loads((RUNS / row["run"] / "meta.json").read_text())
    base = meta["model"]
    labels = "teacher labels (Qwen3-30B-A3B-Instruct-2507-FP8, 10-shot)" if meta["targets"] == "teacher" \
        else "Banking77 ground-truth labels"
    return f"""---
base_model: {base}
library_name: peft
license: apache-2.0
datasets:
- PolyAI/banking77
- {user}/{DATASET}
pipeline_tag: text-generation
tags:
- lora
- distillation
- intent-classification
- banking77
{model_index(MODELS[row['run']], 'text-classification', 'Intent classification', 'Banking77', 'PolyAI/banking77',
             'test', 'accuracy', 'Accuracy', row['golden_accuracy'])}---

# {base.split('/')[-1]} LoRA for Banking77 intent classification

LoRA adapter for `{base}`, trained on {meta['n_train']:,} Banking77 training messages with {labels}.
Part of [Mikan]({CODE_URL}), a pipeline that distils a large model's behaviour on one narrow task into a small
model and tests non-inferiority with a pre-registered margin. Documentation: [docs]({DOCS_URL}).
Training data and predictions: [`{user}/{DATASET}`](https://huggingface.co/datasets/{user}/{DATASET}).
{quantized_line(user, MODELS[row['run']])}
## Results (Banking77 test split, 3,080 items, ground truth)

| | Accuracy |
|---|---|
| This adapter | {pct(row['golden_accuracy'])}% |
| Teacher (Qwen3-30B-A3B-Instruct-2507-FP8, 10-shot) | {pct(teacher_acc)}% |

Gap (teacher − student): {pct(row['gap'])} points, 95% paired bootstrap CI [{pct(row['gap_low'])}, {pct(row['gap_high'])}].
Non-inferiority margin δ = 2 points: **{row['decision']}**. Valid-label rate {pct(row['validity'])}%.
The checkpoint (epoch {meta['best_epoch']} of {meta['epochs']}) was chosen on a held-out validation split; the test split was predicted once.

## Usage

The prompt is a short system message with no label list; thinking is off.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("{user}/{MODELS[row['run']]}")
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("{base}", torch_dtype="auto"),
                                  "{user}/{MODELS[row['run']]}")
messages = [{{"role": "system", "content": "{STUDENT_SYSTEM}"}},
            {{"role": "user", "content": "I still have not received my new card"}}]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, return_tensors="pt")
print(tok.decode(model.generate(ids, max_new_tokens=24, do_sample=False)[0, ids.shape[1]:], skip_special_tokens=True))
```

## Training

LoRA r={meta['rank']}, alpha={2 * meta['rank']}, all linear projections; lr {meta['lr']}, cosine schedule, {meta['epochs']} epochs,
batch {meta['batch']}, fp16, 8-bit AdamW; loss on the completion only. Unsloth 2026.11.12 + TRL 1.19.0 on one Tesla T4
({meta['train_seconds'] / 60:.0f} min). `meta.json` has the per-epoch validation accuracy and loss log.

Banking77 (PolyAI, CC-BY-4.0): Casanueva et al., 2020, "Efficient Intent Detection with Dual Sentence Encoders".
"""


def dataset_card(user: str, rows: list[dict], teacher_acc: float) -> str:
    table = "\n".join(f"| {r['run']} | {r['targets']} | {r['n_train']} | {pct(r['golden_accuracy'])}% | {r['decision']} |" for r in rows)
    return f"""---
license: cc-by-4.0
task_categories:
- text-classification
language:
- en
source_datasets:
- PolyAI/banking77
tags:
- distillation
- banking77
---

# Mikan Banking77 distillation data

Part of [Mikan]({CODE_URL}): distil a large model's behaviour on one narrow task into a small open model, judged by a
pre-registered non-inferiority test. Issues, results and pull requests are welcome on GitHub.

Splits, teacher labels and student predictions from Mikan's Banking77 experiments.

- `banking77/`: `train` (8,222), `val` (1,000, 10% per label), `fewshot` (770, ranked pool for the teacher prompt),
  `golden` (the official 3,080-item test split, ground truth). Test-set leaks and duplicates were removed from train.
- `teacher/`: predictions of Qwen3-30B-A3B-Instruct-2507-FP8 (10-shot, label-constrained decoding with vLLM) for
  train, val and golden. Golden accuracy {pct(teacher_acc)}%.
- `students/<run>/`: per-epoch validation and final golden predictions plus `meta.json` for every SFT run.
- `summary.json`: the sweep table below.

| Run | Labels | Train items | Golden accuracy | Non-inferiority (δ = 2) |
|---|---|---|---|---|
{table}

Adapters trained on this data:

{models_list(user, list(MODELS.values()))}
{quantized_dataset_section(user, 'banking77')}
Derived from Banking77 (PolyAI, CC-BY-4.0): Casanueva et al., 2020, "Efficient Intent Detection with Dual Sentence Encoders".
"""


def stage(user: str) -> None:
    summary = json.loads(SUMMARY.read_text())
    rows = {r["run"]: r for r in summary["runs"]}
    if STAGE.exists():
        shutil.rmtree(STAGE)
    for run, repo in MODELS.items():
        d = STAGE / repo
        d.mkdir(parents=True)
        for f in ADAPTER_FILES:
            shutil.copy(RUNS / run / "best_adapter" / f, d / f)
        shutil.copy(RUNS / run / "meta.json", d / "meta.json")
        (d / "README.md").write_text(model_card(user, rows[run], summary["teacher_accuracy"]))

    d = STAGE / DATASET
    shutil.copytree(REPO / "data" / "banking77", d / "banking77")
    (d / "teacher").mkdir()
    for split in ("train", "val", "golden"):
        for kind in ("preds.jsonl", "meta.json"):
            shutil.copy(TEACHER / f"{split}_{kind}", d / "teacher" / f"{split}_{kind}")
    for run in rows:
        out = d / "students" / run
        out.mkdir(parents=True)
        for f in (RUNS / run).glob("*.json*"):
            shutil.copy(f, out / f.name)
    shutil.copy(SUMMARY, d / "summary.json")
    (d / "README.md").write_text(dataset_card(user, summary["runs"], summary["teacher_accuracy"]))
    print(f"staged {len(MODELS)} models and 1 dataset in {STAGE}/")


MASSIVE_DATASET = "massive-distill"
MASSIVE_TEACHER = REPO / "runs" / "massive-teacher-knn8"
MASSIVE_PILOTS = {  # pilot name -> run dir (same 300 val items each)
    "1shot": REPO / "runs/kaggle/mikan-teacher-massive-pilot/teacher/massive-teacher-1shot",
    "3shot": REPO / "runs/kaggle/mikan-teacher-massive-pilot/teacher/massive-teacher-3shot",
    "knn8": REPO / "runs/kaggle/mikan-teacher-massive-knn/teacher/massive-teacher-knn8",
    "knn20": REPO / "runs/kaggle/mikan-teacher-massive-knn/teacher/massive-teacher-knn20",
}


def massive_card(user: str, teacher: dict[str, float], pilots: dict[str, float]) -> str:
    rows = "\n".join(f"| {k} | {pct(v)}% |" for k, v in pilots.items())
    return f"""---
license: cc-by-4.0
task_categories:
- token-classification
- text-classification
language:
- en
source_datasets:
- AmazonScience/massive
tags:
- distillation
- semantic-parsing
- slot-filling
---

# Mikan MASSIVE en-US distillation data

Part of [Mikan]({CODE_URL}): distil a large model's behaviour on one narrow task into a small open model, judged by a
pre-registered non-inferiority test. Issues, results and pull requests are welcome on GitHub.

Splits, retrieval neighbours and teacher frames from Mikan's structured-output task: parse a voice-assistant
request into `{{"intent", "slots": [{{"type", "value"}}]}}` (60 intents, 55 slot types).

- `massive/`: `train` (11,255), `val` (2,026, the official dev split, shuffled), `golden` (2,974, the official
  test split, ground truth), `fewshot` (181, every slot type covered), `intents.txt`, `slot_types.txt`,
  `retrieved.jsonl` (32 nearest labelled train/fewshot items per train/val/golden item by TF-IDF; an item never
  retrieves itself and val/golden are never in the pool).
- `teacher/`: frames from `JunHowie/Qwen3-30B-A3B-Instruct-2507-GPTQ-Int4` (vLLM 0.13, 2x T4, fp16, decoding
  constrained to the frame JSON schema) prompted with the 8 retrieved examples per item. Exact frame match vs
  ground truth: train {pct(teacher['train'])}%, val {pct(teacher['val'])}%, golden {pct(teacher['golden'])}%. Every train and
  val frame is valid; one golden output (of 2,974) was cut off at the 160-token limit and counts as wrong.
- `students/<run>/`: per-checkpoint validation and final golden predictions plus `meta.json` for every SFT
  and GRPO run; `summary.json` is the sweep against the teacher.
- `pilots/`: the prompt pilot on the same 300 val items, kept as the record of how the prompt was chosen:

| Prompt | Exact frame match |
|---|---|
{rows}

Adapters trained on this data:

{models_list(user, list(MASSIVE_MODELS.values()))}
{quantized_dataset_section(user, 'massive')}
Derived from MASSIVE v1.1 (Amazon, CC-BY-4.0): FitzGerald et al., 2022, "MASSIVE: A 1M-Example Multilingual
Natural Language Understanding Dataset with 51 Typologically-Diverse Languages". Annotator ids were dropped.
"""


MASSIVE_RUNS = REPO / "runs" / "phase3"
MASSIVE_SUMMARY = REPO / "reports" / "phase3" / "summary.json"
MASSIVE_MODELS = {  # run name -> repo name
    "grpo-massive-1.7b-from-full": "massive-qwen3-1.7b-grpo-lora",
    "grpo-massive-0.6b-from-full": "massive-qwen3-0.6b-grpo-lora",
    "sft-massive-1.7b-teacher-full": "massive-qwen3-1.7b-sft-lora",
    "sft-massive-1.7b-gold-full": "massive-qwen3-1.7b-gold-lora",
}


def massive_model_card(user: str, row: dict, teacher_acc: float) -> str:
    meta = json.loads((MASSIVE_RUNS / row["run"] / "meta.json").read_text())
    base, repo = meta["model"], MASSIVE_MODELS[row["run"]]
    grpo = row["run"].startswith("grpo")
    if grpo:
        sft_run = Path(meta["adapter"]).parent.name
        sft_meta = json.loads((MASSIVE_RUNS / sft_run / "meta.json").read_text())
        how = (f"LoRA SFT on {sft_meta['n_train']:,} teacher frames ({sft_meta['epochs']} epochs, lr {sft_meta['lr']}), then GRPO "
               f"continuing the same adapter: {meta['steps']} steps, {meta['num_generations']} samples per prompt, "
               f"{meta['prompts_per_step']} prompts per step, {meta['n_prompts']:,} prompts, lr {meta['lr']}, temperature "
               f"{meta['temperature']}, beta 0 (no KL). Reward against the teacher's frame: 0 if invalid, else "
               f"0.1 + 0.3 x intent match + 0.6 x slot F1 x groundedness. Checkpoint chosen on val exact match "
               f"(step 0 = the SFT adapter was a candidate): step {meta['best_step']}.")
        labels = "teacher frames (SFT), then GRPO with the teacher frame as reward reference"
    else:
        how = (f"LoRA SFT, r={meta['rank']}, alpha={2 * meta['rank']}, all linear projections, lr {meta['lr']} cosine, "
               f"{meta['epochs']} epochs, batch {meta['batch']}, fp16, 8-bit AdamW, loss on the completion only. "
               f"Checkpoint chosen on val exact match: epoch {meta['best_epoch']}.")
        labels = "teacher frames" if meta["targets"] == "teacher" else "MASSIVE ground-truth frames"
    return f"""---
base_model: {base}
library_name: peft
license: apache-2.0
datasets:
- AmazonScience/massive
- {user}/{MASSIVE_DATASET}
pipeline_tag: text-generation
tags:
- lora
- distillation
- grpo
- semantic-parsing
- slot-filling
{model_index(repo, 'text-generation', 'Semantic parsing (intent and slots)', 'MASSIVE en-US', 'AmazonScience/massive',
             'test', 'exact_match', 'Exact frame match', row['golden_accuracy'], config='en-US')}---

# {base.split('/')[-1]} LoRA for MASSIVE en-US frames{' (SFT + GRPO)' if grpo else ''}

LoRA adapter for `{base}` that parses a voice-assistant request into a JSON frame
`{{"intent": ..., "slots": [{{"type": ..., "value": ...}}]}}` (60 intents, 55 slot types), trained on {labels}.
Part of [Mikan]({CODE_URL}), a pipeline that distils a large model's behaviour on one narrow task into a small model and tests
non-inferiority with a pre-registered margin. Documentation: [docs]({DOCS_URL}).
Training data and predictions: [`{user}/{MASSIVE_DATASET}`](https://huggingface.co/datasets/{user}/{MASSIVE_DATASET}).
{quantized_line(user, repo)}
## Results (MASSIVE en-US test split, 2,974 items, ground-truth frames)

| | Exact frame match |
|---|---|
| This adapter | {pct(row['golden_accuracy'])}% |
| Teacher (Qwen3-30B-A3B-Instruct-2507, 4-bit GPTQ, 8 retrieved examples) | {pct(teacher_acc)}% |

Gap (teacher - student): {pct(row['gap'])} points, 95% paired bootstrap CI [{pct(row['gap_low'])}, {pct(row['gap_high'])}].
Non-inferiority margin 3 points: **{row['decision']}**. Valid frames {pct(row['validity'])}% (nearly all of the rest use an intent
or slot type outside the schema; constrained decoding removes almost all of them). Exact match requires the intent and every
(slot type, value) pair to equal gold.

## Usage

The prompt is a short system message with no intent or slot lists; thinking is off.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("{user}/{repo}")
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("{base}", torch_dtype="auto"), "{user}/{repo}")
messages = [{{"role": "system", "content": "{STUDENT_FRAMES_SYSTEM}"}},
            {{"role": "user", "content": "wake me up at nine am on friday"}}]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, return_tensors="pt")
print(tok.decode(model.generate(ids, max_new_tokens=96, do_sample=False)[0, ids.shape[1]:], skip_special_tokens=True))
```

## Training

{how} Unsloth 2026.11.12 + TRL 1.19.0 on one Tesla T4. `meta.json` has the per-checkpoint validation scores{' and the reward log' if grpo else ''}.

MASSIVE (Amazon, CC-BY-4.0): FitzGerald et al., 2022, "MASSIVE: A 1M-Example Multilingual Natural Language
Understanding Dataset with 51 Typologically-Diverse Languages".
"""


def stage_massive_models(user: str) -> None:
    summary = json.loads(MASSIVE_SUMMARY.read_text())
    rows = {r["run"]: r for r in summary["runs"]}
    for run, repo in MASSIVE_MODELS.items():
        d = STAGE / repo
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for f in ADAPTER_FILES:
            shutil.copy(MASSIVE_RUNS / run / "best_adapter" / f, d / f)
        shutil.copy(MASSIVE_RUNS / run / "meta.json", d / "meta.json")
        (d / "README.md").write_text(massive_model_card(user, rows[run], summary["teacher_accuracy"]))
    print(f"staged {len(MASSIVE_MODELS)} MASSIVE adapters in {STAGE}/")


def stage_massive(user: str) -> None:
    d = STAGE / MASSIVE_DATASET
    if d.exists():
        shutil.rmtree(d)
    (d / "massive").mkdir(parents=True)
    for f in sorted((REPO / "data" / "massive").iterdir()):
        if f.is_file() and f.suffix in (".jsonl", ".txt", ".json"):
            shutil.copy(f, d / "massive" / f.name)
    (d / "teacher").mkdir()
    teacher = {}
    for split in ("train", "val", "golden"):
        for kind in ("preds.jsonl", "meta.json"):
            shutil.copy(MASSIVE_TEACHER / f"{split}_{kind}", d / "teacher" / f"{split}_{kind}")
        teacher[split] = json.loads((MASSIVE_TEACHER / f"{split}_meta.json").read_text())["accuracy_vs_gold"]
    pilots = {}
    for name, run in MASSIVE_PILOTS.items():
        out = d / "pilots" / name
        out.mkdir(parents=True)
        for kind in ("preds.jsonl", "meta.json"):
            shutil.copy(run / f"pilot_{kind}", out / f"pilot_{kind}")
        pilots[name] = json.loads((run / "pilot_meta.json").read_text())["accuracy_vs_gold"]
    if MASSIVE_SUMMARY.exists():
        for run in sorted(p.name for p in MASSIVE_RUNS.iterdir()):
            out = d / "students" / run
            out.mkdir(parents=True)
            for f in (MASSIVE_RUNS / run).glob("*.json*"):
                shutil.copy(f, out / f.name)
        shutil.copy(MASSIVE_SUMMARY, d / "summary.json")
    (d / "README.md").write_text(massive_card(user, teacher, pilots))
    print(f"staged {d}/")


def upload(user: str, task: str = "banking77", allow_public: bool = False, cards_only: bool = False) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    if task == "quantized-data":  # add the quantized/ folder to both datasets, leaving the rest untouched
        for dataset in (DATASET, MASSIVE_DATASET):
            rid = f"{user}/{dataset}"
            private = api.repo_info(rid, repo_type="dataset").private
            if not private and not allow_public:
                raise SystemExit(f"{rid} is public; pass --allow-public to update it")
            api.upload_folder(repo_id=rid, repo_type="dataset", folder_path=STAGE / dataset / "quantized",
                              path_in_repo="quantized", commit_message="Add 4-bit model predictions and benchmarks")
            print(f"uploaded https://huggingface.co/datasets/{rid}/tree/main/quantized")
        return
    if task == "quantized":
        targets = [(repo, "model") for repo in QUANT_MODELS.values()]
    elif task == "gguf":
        targets = [(repo, "model") for repo in GGUF_MODELS.values()]
    elif task == "massive":
        targets = [(repo, "model") for repo in MASSIVE_MODELS.values()] + [(MASSIVE_DATASET, "dataset")]
    else:
        targets = [(repo, "model") for repo in MODELS.values()] + [(DATASET, "dataset")]
    for repo, kind in targets:
        rid = f"{user}/{repo}"
        api.create_repo(rid, repo_type=kind, private=True, exist_ok=True)
        private = api.repo_info(rid, repo_type=kind).private
        if not private and not allow_public:
            raise SystemExit(f"{rid} is public; pass --allow-public to update it")
        if cards_only:
            api.upload_file(path_or_fileobj=STAGE / repo / "README.md", path_in_repo="README.md", repo_id=rid,
                            repo_type=kind, commit_message="Update card")
        else:
            api.upload_folder(repo_id=rid, repo_type=kind, folder_path=STAGE / repo,
                              commit_message=f"Update Mikan {task} artifacts")
        print(f"uploaded https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{rid} ({'private' if private else 'public'})")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Publish Mikan artifacts to the Hugging Face Hub")
    p.add_argument("cmd", choices=["stage", "upload"])
    p.add_argument("--namespace", default=NAMESPACE, help="HF organization or user that owns the repos")
    p.add_argument("--allow-public", action="store_true", help="allow uploading into repos that are already public")
    p.add_argument("--task", choices=["banking77", "massive", "quantized", "gguf", "quantized-data", "all"],
                   default="banking77", help="stage: use 'all' (quantized cards need both datasets staged)")
    p.add_argument("--cards-only", action="store_true", help="upload only README.md (the card) to each repo")
    args = p.parse_args(argv)
    user = args.namespace
    if args.cmd == "upload":
        if args.task == "all":
            raise SystemExit("upload one task at a time")
        upload(user, args.task, args.allow_public, args.cards_only)
    elif args.task == "all":
        stage(user)
        stage_massive_models(user)
        stage_massive(user)
        stage_quantized(user)
        stage_gguf(user)
    elif args.task == "massive":
        stage_massive_models(user)
        stage_massive(user)
    else:
        stage(user)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
