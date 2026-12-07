# Reference

## Commands

### Evaluation (`mikan-eval`, CPU)

| Command | What it does | Main flags |
|---|---|---|
| `mikan-eval report` | Pre-registered test for one teacher/student pair; writes `report.json` and `report.md` | `--task`, `--gold`, `--a` (teacher preds), `--b` (student preds), `--a-name`, `--b-name`, `--out`, `--labels` (override), `--examples` |
| `mikan-eval power` | Analytic and simulated power for a golden-set size | `--n`, `--disagreement`, `--delta`, `--true-diff`, `--confidence`, `--target-power`, `--sims`, `--seed`, `--json` |
| `mikan-eval selfcheck` | Pass rates for synthetic students with known gaps around δ | `--n`, `--disagreement`, `--delta`, `--datasets`, `--boot`, `--seed` |
| `python -m mikan.eval.sweep` | `report` for every run folder against one teacher, plus `summary.md` / `summary.json` | `--task`, `--gold`, `--teacher` (run folder), `--runs` (folder of run folders), `--out` |

With `power --json`, stdout contains one JSON object with the inputs and power estimates. The `required_n` field is always present; it is `null` when `--delta` is not greater than `--true-diff`.

### From API logs (`mikan`, CPU)

| Command | What it does | Main flags |
|---|---|---|
| `mikan logs` | Read and group log files; prints the tasks found and read counts; writes nothing | `--requests` (batch input files), `--scrub` |
| `mikan distil` | Logs to report in stages (ingest, infer, freeze, sample, review, build, train, report); exit code 3 when it needs you, rerun to resume | `--name`, `--group`, `--requests`, `--scrub regex\|presidio\|none`, `--delta`, `--student-system` (text or `@file`), `--label-source`, `--disagreement`, `--true-diff`, `--max-golden-share`, `--val-frac`, `--max-val`, `--reference`, `--review`, `--student`, `--student-preds`, `--seed`, `--root` |
| `mikan golden review` | Accept, fix or skip each golden candidate in the terminal; saved after every decision | `--name`, `--reference`, `--root` |

### Routing (`mikan route`, CPU)

| Command | What it does | Main flags |
|---|---|---|
| `mikan route calibrate` | Choose the aggregate and threshold on calibration items; writes a frozen route file (refuses to overwrite) | `--task`, `--scored`, `--teacher`, `--target` (default δ/2), `--aggregates`, `--score-source`, `--out` |
| `mikan route report` | Pre-registered test of student + fallback on golden, beside the student alone; escalation share and cost | `--task`, `--gold`, `--teacher`, `--scored`, `--route`, `--student-cost`, `--api-cost`, `--out` |
| `mikan route config` | Router config (`router.json`) from the frozen task and route file, student prompt, constraint and wrapper lines | `--task`, `--route`, `--data`, `--ingest`, `--student-url`, `--student-model`, `--upstream-url`, `--upstream-key-env`, `--stop-tokens`, `--shadow-rate`, `--shadow-log`, `--listen`, `--out`, `--force` |
| `mikan monitor` | Check scrubbed shadow logs (`shadow.jsonl`) for sequential agreement drop and input/output drift | `--task`, `--shadow`, `--ref`, `--ref-preds`, `--route`, `--baseline`, `--system-baseline`, `--alpha`, `--window`, `--max-windows`, `--permutations`, `--seed`, `--out`, `--always-refresh`, `--fail-on-alert` |
| `python -m mikan.scrub.fixtures` | Regenerate the Python/Go scrubber fixtures in `router/internal/scrub/testdata` | `--out` |
| `python -m mikan.route.fixtures` | Regenerate the Python/Go contract fixtures in `router/testdata` | `--out` |
| `mikan-router` (Go, `router/`) | OpenAI-compatible student-first proxy | `-config` (or `MIKAN_ROUTER_CONFIG`), `-check`, `-version` |

### Data (CPU)

| Command | What it does | Main flags |
|---|---|---|
| `python -m mikan.data.banking77` | Banking77 splits, ranked few-shot pool, leakage removal | `--out`, `--seed`, `--val-frac`, `--fewshot-per-label` |
| `python -m mikan.data.massive` | MASSIVE frames splits (`en-US`, `de-DE`, `ja-JP`), slot-type-covering few-shot pool | `--out`, `--locale`, `--raw-dir`, `--seed`, `--fewshot-per-intent` |
| `python -m mikan.data.fewnerd` | Few-NERD 8-coarse-type `json` splits, power-sized golden set, `schema.json` | `--out`, `--raw-dir`, `--seed`, `--n-train`, `--n-val`, `--n-golden`, `--fewshot-per-type` |
| `python -m mikan.data.retrieve` | k nearest labelled examples per item (TF-IDF, word + CJK n-grams) to `retrieved.jsonl` | `--data`, `--k` |

### Inference and training (GPU)

| Command | Needs | Main flags |
|---|---|---|
| `python -m mikan.intake.vllm_predict` | vLLM | `--model`, `--data`, `--splits`, `--shots` or `--retrieved`, `--free` (unconstrained), `--dtype`, `--tp`, `--quantization`, `--attention-backend`, `--max-model-len`, `--max-tokens`, `--gpu-mem`, `--out` |
| `modal run -m mikan.intake.modal_predict` | Modal account | `--splits`, `--role teacher\|student`, `--model`, `--shots` or `--retrieved`, `--data-dir`, `--out-dir`, `--max-tokens`, `--dtype`; `--background` (with `modal run --detach`) spawns the teacher job and returns, its result kept in the `mikan-runs` Volume; `--collect --out-dir DIR` scores it and writes the run folder, or reports that it is still running |
| `python -m mikan.train.sft` | Unsloth | `--data`, `--task`, `--teacher-dir`, `--model`, `--targets teacher\|gold`, `--n-train`, `--epochs`, `--lr`, `--rank`, `--batch`, `--eval-batch`, `--max-seq`, `--max-new`, `--load-in-4bit`, `--eval-limit`, `--seed`, `--out` |
| `python -m mikan.train.grpo` | Unsloth | `--data`, `--task`, `--teacher-dir`, `--targets`, `--model`, `--adapter`, `--n-prompts`, `--prompt-offset`, `--steps`, `--num-generations`, `--prompts-per-step`, `--lr`, `--temperature`, `--max-completion`, `--eval-every`, `--eval-batch`, `--eval-limit`, `--out` |
| `python -m mikan.route.score` | Unsloth | `--model`, `--adapter`, `--task`, `--split`, `--calib-outside` (train items after the first N used for training), `--batch`, `--max-new`, `--limit`, `--out` |
| `python -m mikan.train.kaggle_job push\|status\|pull\|bundle` | Kaggle CLI token | `--configs` (a run grid, or `{"runs": [...]}` with `"script"` one of `sft`, `grpo`, `score`), `--job`, `--runner sft\|teacher`, `--data`, `--dataset`, `--extra NAME=FOLDER` (bundled as `extras/NAME`, referenced as `#extras/NAME`), `--build-dir`, `--timeout-hours` |
| `modal run -m mikan.train.modal_train` | Modal account | a run grid on Modal L4s, one container per `gpu` queue, same bundle and flags as `kaggle_job`: `--configs`, `--job`, `--data`, `--smoke` (tiny runs to test the grid), `--background` (with `modal run --detach`; outputs kept in the `mikan-runs` Volume), `--collect` (downloads to `runs/modal/<job>/` once every queue is done) |
| `modal run -m mikan.serve.modal_phase4` | Modal account | `--step quantize\|eval\|bench\|gguf-convert\|gguf-eval`, `--only`, `--split`, `--variants`, `--systems`, `--smoke`, `--force`, `--plan-file` (default `configs/phase4.json`; a plan's `"out"` names its runs folder) |

Named subsets accepted wherever a split is: `smoke` (first 50 val items), `pilot` (first 300 val items), and
`train_part1` / `train_part2`, which split train for a teacher run across two Kaggle sessions: at item 8,127 by
default, or at `train_part1_end` from the data dir's `parts.json` (written by `mikan.data.fewnerd` so both sessions,
the second also labelling val and golden, get about the same number of items).

## File formats

All data files are JSON Lines.

| File | Record |
|---|---|
| splits (`train`, `val`, `fewshot`, `golden`) | `{"id", "text", "label"}`; frames tasks add `"frame"`; `json` tasks use `{"id", "text", "json"}`; `fewshot` adds `"rank"` |
| predictions (`<split>_preds.jsonl`) | `{"id", "pred"}`, the raw model output |
| run metadata (`<split>_meta.json`) | model, prompt hash, timings, token counts, score against gold |
| retrieval (`retrieved.jsonl`) | `{"id", "demo_ids": [...]}`, most similar first |
| log lines (`mikan distil`) | OpenAI Chat `{"request": {"messages"}, "response": {"choices"}}`; OpenAI Batch results `{"custom_id", "response": {"status_code", "body"}}` with the input file `{"custom_id", "body": {"messages"}}`; Anthropic Messages `{"request": {"system", "messages"}, "response": {"content"}}`; Anthropic batch results `{"custom_id", "result"}` with requests `{"custom_id", "params"}`; generic `{"input", "output", "system"?}` |
| reference answers (`--reference`) | `{"text", "label"}`, `{"text", "frame"}`, or `{"text", "json"}` |

A task built from logs (`data/<name>/`) also has `student_system.txt` (the student prompt, read by SFT and GRPO
instead of the default for its kind) and `intake/`, which stays local: `records.jsonl` (scrubbed calls of the chosen
group), `groups.json`, `ingest.json`, `scrub_report.json` (counts only), `inference.json`, `task.lock.json`,
`golden_candidates.jsonl`, `review.jsonl` and `kaggle_configs.json`. The logged replies become teacher predictions
in `data/<name>-api/{train,val,golden}_preds.jsonl`; val is scored against them (checkpoint selection only) and
golden against the reviewed labels.

Routing files:

| File | Contents |
|---|---|
| scored answers (`<split>_scored.jsonl`) | `{"id", "pred", "token_logprobs": [...]}`, the answer's tokens without the end-of-turn token; `score_meta.json` beside it records the model, adapter and score source |
| route file (`route.json`) | `aggregate`, `threshold`, `target_disagreement`, `calibration` (n, valid share, kept and escalated shares, disagreements), `per_aggregate` curves, `task_sha256`, `calibration_scored_sha256`, `score_source` |
| router config (`router.json`) | `listen`, `task` (`kind` with `labels`, `intents` and `slot_types`, or `schema`), `route` (`aggregate`, `threshold`), `student` (`url`, `model`, `system`, `max_tokens`, `timeout_ms`, `structured_outputs`, `stop_tokens`, `input_prefix`, `input_suffix`, `api_key_env`), `upstream` (`url`, `timeout_ms`, `max_retries`, `api_key_env`), `breaker` (`failures`, `cooldown_ms`), `shadow` (`rate`, `log_path`, `timeout_ms`, `max_queue`), `max_body_bytes`, `provenance` |
| shadow log (`shadow.jsonl`) | `ts`, `request_id`, `route`, `valid`, `score`, `text`, `student_pred`, `api_pred`, `pii_scrubbed` (written by `mikan-router` after regex PII scrubbing) |
| monitor outputs | `monitor.json`, `monitor.md` (agreement e-processes, and drift checks per window of samples), and `refresh_logs.jsonl` (`{"input", "output"}` when triggered) |
| contract fixture (`router/testdata/*.json`) | `name`, `task`, `route`, `input_prefix`, `input_suffix`, `request`, `student` (`content`, `logprobs`), `expect` (`bypass`, `student_input`, `answer`, `valid`, `score`, `route`) |

The rule: a call bypasses the student if it has tools, `n > 1`, no messages, a last message not from the user, or
no text in it. Otherwise the student gets its own prompt and the last user message (wrapper lines stripped); its
answer is post-processed as in evaluation (first line for labels) and kept when it is valid and the aggregate of
its token log-probabilities, summed left to right, is at least the threshold (no tokens scores −∞). Environment
overrides for the router: `MIKAN_ROUTER_LISTEN`, `MIKAN_STUDENT_URL`, `MIKAN_UPSTREAM_URL`,
`MIKAN_STUDENT_TIMEOUT_MS`, `MIKAN_UPSTREAM_TIMEOUT_MS`, `MIKAN_UPSTREAM_MAX_RETRIES`,
`MIKAN_SHADOW_RATE`, `MIKAN_SHADOW_LOG_PATH`; the rule, schema and prompt
come only from the file. Responses carry `X-Mikan-Route` (`student`, `upstream`, `bypass`, `upstream_fallback`).

A frame is `{"intent": "<intent>", "slots": [{"type": "<slot type>", "value": "<words from the input>"}, ...]}`.
Slots are a list because a type can repeat.

Prediction files must contain exactly the gold ids; a missing or extra id is an error, never a silently smaller
test set.

## Task config keys (`tasks/<task>.yaml`)

| Key | Meaning |
|---|---|
| `name` | task name shown in reports |
| `kind` | `labels` (default), `frames`, or `json` |
| `metric` | primary metric deciding pass/fail: `accuracy` or `macro_f1` (frames/json: `accuracy` = exact match) |
| `secondary_metrics` | reported alongside, labels tasks only |
| `delta` | non-inferiority margin as a fraction (0.02 = 2 points) |
| `confidence` | two-sided CI level (default 0.95) |
| `power` | target power for the test-set size check (default 0.8) |
| `n_boot`, `seed` | bootstrap resamples and seed |
| `labels_file`, `slot_types_file`, `schema_file` | label list(s) or JSON schema (`kind: json`), relative to the config file |
| `label_source` | where golden labels come from, printed in the report |

## Scoring rules

- **Labels:** an output counts only if, after stripping surrounding whitespace, it is exactly one label. Anything
  else is invalid and wrong.
- **Frames:** an output is valid if it parses as exactly the frame shape, with the intent and every slot type in the
  schema. It is correct if the intent and the multiset of (type, value) pairs equal gold, comparing values case- and
  whitespace-insensitively. Reports add intent accuracy, slot precision / recall / F1, validity and groundedness
  (the share of slot values copied from the input).
- **JSON (`kind: json`):** an output is valid if it parses as JSON (rejecting `NaN`/`Infinity`) and validates against
  `schema_file` (stdlib JSON Schema subset: `object`, `array`, `string`, `number`, `integer`, `boolean`, `null`,
  `enum`, `required`, `properties`, `additionalProperties`, `items`, `minLength`). It is correct if canonical JSON
  matches gold (arrays compared as multisets; non-enum strings case- and whitespace-insensitive; enum strings exact).
  Reports add field precision / recall / F1, validity and groundedness (the share of non-enum strings in the input).
- System `a` is the reference (teacher) and `b` the candidate (student); every difference is `a − b`, so positive
  means the student is worse.

## Self-check

`mikan-eval selfcheck` (n = 3,080, 77 classes, 8% disagreement, δ = 2 points, 200 synthetic test sets per row):

| True gap (teacher − student) | Pass rate | Expected |
|---|---|---|
| −2 points | 1.00 | 1.00 |
| 0 | 0.98 | 0.975 |
| +1 point | 0.43 | 0.50 |
| +2 points (= δ) | 0.03 | 0.025 |
| +3 / +4 points | 0.00 | 0.00 |

Equal or better students pass; a student exactly δ worse passes about 2.5% of the time, the test's designed error
rate; worse students do not pass.

## Code layout

```text
mikan/
  eval/          metrics, paired statistics, power, synthetic data, reports, sweep, CLI
  data/          dataset preparation (Banking77, MASSIVE, Few-NERD) and retrieval
  intake/        batch prediction with vLLM (local, Modal, Kaggle teacher runner); API log readers (logs.py)
  train/         LoRA SFT and GRPO trainers, targets and student prompts, Kaggle driver
  serve/         merge and 4-bit quantization (W4A16, GGUF), evaluation and serving benchmark on Modal
  scrub/         personal-data scrubbing (regex, optional Presidio)
  distil/        tasks from logs: inference, golden sampling and review, the `mikan distil` driver and CLI
  route/         fallback routing: the rule, scoring, threshold calibration, reports, Go contract fixtures
  monitor/       sequential agreement testing (e-process), TF-IDF/length/mix drift checks, refresh export, CLI
  frames.py      frame parsing, metrics and GRPO reward
  jsontask.py    general JSON schema validation, canonicalisation, field F1, grounding and GRPO reward
  prompts.py     teacher prompts
  tasks.py       task config loader
tasks/           pre-registered task configs
configs/         Kaggle run grids and the quantization plan
router/          the Go routing proxy (mikan-router), its contract fixtures, Dockerfile, compose and Helm chart
tests/           unit tests and the synthetic self-check
```
