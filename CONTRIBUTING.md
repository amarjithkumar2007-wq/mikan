# Contributing to Mikan

Thanks for helping. Mikan distils a large model's behaviour on one narrow task into a small open model and judges
it with a pre-registered non-inferiority test. Contributions of new tasks, better students, evaluation tooling,
serving work and bug fixes are all welcome.

## Getting set up

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/mikan-research/mikan && cd mikan
uv sync
uv run pytest -q
```

The tests need no GPU. Tests that use prepared data skip themselves until you run the data scripts
(`mikan.data.banking77`, `mikan.data.massive`). Every command has `--help` for its full list of flags.
[docs/reference.md](docs/reference.md) lists the commands, file formats, task-config keys, scoring rules and
code layout.

## Reproduce a published result (no GPU)

The teacher's and students' predictions are published, so the evaluation runs on a laptop in a few minutes:

```bash
uv run python -m mikan.data.banking77 --out data/banking77 --fewshot-per-label 10
uvx --from huggingface_hub hf download mikan-research/banking77-distill --repo-type dataset \
    teacher/golden_preds.jsonl students/sft-qwen3-0.6b-teacher-full/golden_preds.jsonl \
    --local-dir downloads/banking77-distill
uv run mikan-eval report --task tasks/banking77.yaml --gold data/banking77/golden.jsonl \
    --a downloads/banking77-distill/teacher/golden_preds.jsonl --a-name teacher \
    --b downloads/banking77-distill/students/sft-qwen3-0.6b-teacher-full/golden_preds.jsonl --b-name student \
    --out reports/getting-started
```

The first line printed is the decision (`PASS: accuracy teacher - student = 0.06 pts, CI [-0.81, 0.94], delta =
2.00`); `report.md` in the output folder has the full report.

## Training a student

Everything runs on one 16 GB GPU (a free Kaggle or Colab T4 is enough for Qwen3 0.6B / 1.7B / 4B). On the GPU
machine install the extras next to the repo: `pip install -e . unsloth` for training, `pip install -e . vllm==0.13.0`
for teacher labelling. Published teacher labels (`teacher/` in the
[Hugging Face datasets](https://huggingface.co/mikan-research)) let you skip labelling.

```bash
# teacher labels (pilot on val first; --tp 2 --dtype float16 for two T4s)
python -m mikan.intake.vllm_predict --model <teacher> --data data/massive --splits pilot --retrieved 8 --out runs/my-teacher
# LoRA SFT on teacher labels; the best val epoch is kept in best_adapter/ and predicts golden once
python -m mikan.train.sft --data data --task massive --teacher-dir massive-teacher \
    --model Qwen/Qwen3-1.7B --targets teacher --out runs/sft-1.7b
# GRPO for structured outputs, continuing the SFT adapter (kept only if it helps on val)
python -m mikan.train.grpo --data data --task massive --teacher-dir massive-teacher \
    --model Qwen/Qwen3-1.7B --adapter runs/sft-1.7b/best_adapter --out runs/grpo-1.7b
# evaluate against the teacher
uv run mikan-eval report --task tasks/massive.yaml --gold data/massive/golden.jsonl \
    --a runs/my-teacher/golden_preds.jsonl --b runs/grpo-1.7b/golden_preds.jsonl --out reports/grpo-1.7b
```

Other datasets and languages use the same commands: `python -m mikan.data.massive --locale de-DE --out data/massive-de`
prepares any MASSIVE locale (retrieval splits unspaced scripts such as Japanese into characters), and
`python -m mikan.data.fewnerd` prepares Few-NERD entity extraction as a `json` task. Long teacher runs can be split
across two sessions with the `train_part1` / `train_part2` subsets (see [docs/reference.md](docs/reference.md)).

`mikan.train.kaggle_job push|status|pull` runs a grid of these (a JSON list in `configs/`) on a private Kaggle
T4 x2 kernel on your own account. On a T4 use fp16 only, and `--batch 16 --eval-batch 16` for 4B.

**Students from other model families.** The published students are Qwen3, but SFT takes the end-of-turn token the
student learns to emit from the model's own chat template (`end_of_turn` in `mikan/train/examples.py`), so it
matches the token generation stops on, and `enable_thinking=False` is passed only when the template declares it
(`thinking_kwargs`), so templates without a thinking switch, such as SmolLM2's, render unchanged. Two limits remain: the template must accept a system message, which every
student prompt starts with (Gemma 3, Llama 3.2 and SmolLM2 do; Gemma 2 does not), and GGUF evaluation in
`mikan/serve/gguf.py` renders the prompt from the chat template stored in the GGUF file, and raises an error if the
file has none.

## Distilling from your own API logs

If you already call an API for one narrow task, its logged replies can be the teacher: no teacher model is run, and
the student is compared with exactly the model you use today. `mikan distil` takes the logs to the PASS/FAIL report
in stages and stops whenever it needs you; rerun the same command to continue.

```bash
uv run mikan logs my_logs.jsonl                                  # which tasks the file holds (writes nothing)
uv run mikan distil my_logs.jsonl --name my-task --group g1      # ingest, scrub, infer the task; stops for delta
# check data/my-task/labels.txt (or intents.txt + slot_types.txt), set delta in tasks/my-task.yaml
uv run mikan distil --name my-task                               # freeze, sample the golden set; stops for review
uv run mikan golden review --name my-task                        # accept or fix each logged answer; resumable
uv run mikan distil --name my-task                               # build splits; prints the training command
uv run mikan distil --name my-task --student-preds <run>/golden_preds.jsonl   # the report
```

- **Formats:** OpenAI Chat Completions, OpenAI Batch (pass the input file with `--requests`), Anthropic Messages,
  Anthropic Message Batches, or `{"input", "output"}` lines. The input is the last user message; everything before
  it is the template, and calls are grouped into tasks by the template's first paragraph.
- **Personal data** is scrubbed locally before anything is written (`--scrub regex`, the default, or `presidio`
  after `pip install presidio-analyzer` and a spaCy English model). Regex catches e-mails, phone numbers, card
  numbers, IBANs, IP addresses and US SSNs, not names. Only scrubbed text is stored.
- **Task inference** supports a label set or `{intent, slots}` frames, and says so when the replies are neither.
- **Freezing:** once `delta` is set the config, label lists and student prompt are hashed
  (`data/<name>/intake/task.lock.json`); a later change is refused.
- **Golden set:** sized with `mikan.eval.power` at an assumed API-student disagreement (`--disagreement`; default
  0.15 for labels and 0.25 for frames, since exact frame match disagrees more) and stratified by the logged answer.
  If the report says the test is underpowered, the observed disagreement was higher than assumed. A logged answer becomes a golden label only after review; `--reference` (a `{text, label}` or
  `{text, frame}` file) scripts the review for tests. Golden items never enter train or val.

## Serving with a fallback

A student that is close to its teacher but not quite within δ can still take most of the traffic: it answers first,
and a call goes to the API when its answer is outside the task schema or its confidence (token log-probabilities)
is below a threshold. The threshold is chosen on calibration items the student never trained on, written to a
frozen route file, and the whole system is then tested on golden like any student.

```bash
# student answers with token log-probabilities: golden, and train items outside its training set (calibration)
python -m mikan.route.score --model Qwen/Qwen3-1.7B --adapter <run>/best_adapter --task banking77 \
  --split golden --calib-outside 5000 --out <scored>
uv run mikan route calibrate --task tasks/banking77.yaml --scored <scored>/calib_scored.jsonl \
  --teacher <teacher run>/train_preds.jsonl --score-source hf-transformers --out <route>/route.json
uv run mikan route report --task tasks/banking77.yaml --gold data/banking77/golden.jsonl \
  --teacher <teacher run>/golden_preds.jsonl --scored <scored>/golden_scored.jsonl --route <route>/route.json \
  --student-cost <$ per 1k calls> --api-cost <$ per 1k calls> --out reports/my-route
uv run mikan route config --task tasks/banking77.yaml --route <route>/route.json \
  --student-url http://student:8000/v1 --student-model student --upstream-url https://api.openai.com/v1 \
  --out router/deploy/router.json
```

- **Calibration** picks, for each aggregate (`min`, `mean`, `sum` of the answer's token log-probabilities), the
  lowest threshold whose system-teacher disagreement on calibration items is at most the target (default δ/2), and
  keeps the aggregate that leaves the most calls on the student. Golden is not looked at until `route report`.
- **Scores must come from the serving stack** that applies the threshold: vLLM's log-probabilities can differ from
  the training framework's. The route file records `--score-source`; recalibrate when the serving stack changes.
- **The router** (`router/`, Go) applies the frozen rule as an OpenAI-compatible proxy: point a client at
  `http://<router>/v1` instead of the API. Requests with tools, `n > 1`, non-text input or a last message that is
  not from the user go straight to the API; so does every call while the student is down (timeouts, circuit
  breaker). `/healthz`, `/readyz` and Prometheus `/metrics`; JSON logs without request or answer text; OpenTelemetry
  traces when `OTEL_EXPORTER_OTLP_ENDPOINT` is set. Deploy with `router/Dockerfile`, `router/deploy/compose.yaml`
  or the Helm chart in `router/deploy/helm/mikan-router`.
- **One rule, two languages:** `mikan/route/rule.py` and `router/internal/route` must agree exactly. The contract
  fixtures in `router/testdata` are generated from the Python rule (`uv run python -m mikan.route.fixtures`) and
  checked by both test suites; change both together and regenerate. Go tests: `cd router && go test ./...`.
- **Monitoring (`mikan monitor`):** `mikan route config --shadow-rate ... --shadow-log ...` makes the router log scrubbed
  student and API answers for a share of calls, asking the API in the background where the student answered. Then
  `uv run mikan monitor --task ... --route ... --shadow ... --ref ... --ref-preds ... --out ...` tests for falling agreement
  and for drift, and writes `refresh_logs.jsonl` for `mikan distil` on an alarm. `--alpha` bounds the chance of any false
  alarm over the life of a log, so run it as often as you like, but keep `--alpha`, `--window` and `--max-windows` fixed,
  and start a new log after a retrain.
- **One scrubber, two languages:** `mikan/scrub` and `router/internal/scrub` must agree too; after a change, regenerate
  their fixtures with `uv run python -m mikan.scrub.fixtures`.

## Adding a task

Open a "New task" issue first so the margin can be agreed before any runs. A task needs:

1. **A narrow, checkable output** (a label, extracted fields, or JSON against a schema), a **verified test set**
   (ground truth or human-checked, never teacher outputs) and a licence that allows sharing derived labels.
2. **`mikan/data/<task>.py`**, following `banking77.py` (labels), `massive.py` (frames) or `fewnerd.py` (`json`):
   download the source and record its URL and SHA-256 in `manifest.json`; write `train`, `val`, `fewshot` and
   `golden` as JSON Lines `{"id", "text", "label"}` (frames add `"frame"`; `json` tasks use `{"id", "text", "json"}`)
   plus the label list or, for `json`, a `schema.json` in the supported JSON Schema subset; remove train/val items
   that appear in golden; use a fixed seed.
3. **`tasks/<task>.yaml`**, written before any outputs exist. Check power first:
   `uv run mikan-eval power --n <golden size> --disagreement <guess> --delta <δ>`. Copy `tasks/banking77.yaml`
   (labels), `tasks/massive.yaml` (frames) or `tasks/fewnerd.yaml` (`json`, with `schema_file`) and set the metric
   and `delta`.
4. **A checker** for valid and correct outputs: exact label match, `mikan/frames.py` for frames, or
   `mikan/jsontask.py` for any `json` schema (validity, exact match, field F1, grounding and the GRPO reward). A
   `json` task needs no new checker code, only its schema. Teacher prompts are in `mikan/prompts.py`, the student prompt in `mikan/train/examples.py`.
5. **Tests** for split sizes, leakage removal, the checker and config loading, skipping when data is absent.

The record formats, config keys and scoring rules are in [docs/reference.md](docs/reference.md).

## Ground rules that keep results trustworthy

These are what make a Mikan result mean something. PRs that break them will be asked to change. The method behind
them (non-inferiority, the paired bootstrap, power and what a report contains) is in
[docs/evaluation.md](docs/evaluation.md).

1. **Pre-register before you look.** A task's margin and primary metric live in `tasks/<task>.yaml` and are fixed
   before any teacher or student output exists. Never change them after seeing results; reports record the
   config's SHA-256, so a change is visible.
2. **Golden labels are ground truth, never teacher outputs.** The golden set is evaluated once per model, at the end.
3. **Select on validation only.** Checkpoints, prompts and hyperparameters are chosen on the val split; golden
   never influences a choice.
4. **No leakage.** Training data, few-shot pools and retrieval pools never contain val or golden items.
5. **Report failures too.** A student that fails non-inferiority is a result; include it.

## Ways to contribute

- **A new task:** see "Adding a task" above.
- **A result.** Train or evaluate a student and share the `report.md` / `report.json` from `mikan-eval report` or
  `mikan.eval.sweep`, plus the run config. Use the "Result report" issue template.
- **Models and data.** Adapters and datasets live in the [Hugging Face organization](https://huggingface.co/mikan-research);
  open a discussion there for card fixes, or link new artifacts from a result issue.
- **Code.** Bug fixes, faster training, quantization and serving, and evaluation tooling.

## Picking up an issue

- Comment on the issue to claim it, with a line on how you plan to do it, and wait until it is assigned to you.
  Assigned issues are taken; please pick another one rather than opening a competing PR.
- Open a draft PR or post an update within 7 days of being assigned. If nothing appears, the issue is
  unassigned and free for someone else.
- If two PRs arrive for the same issue anyway, the first one that meets the issue's "Done when" is taken.

## Pull requests

- Link the issue the PR closes (`Closes #N`).
- Keep each PR to one change, with tests for new behaviour. `uv run pytest -q` must pass; CI runs it on every PR.
- Commit messages are one line, imperative, and describe the change ("Add MASSIVE frames task", "Fix eval ...").
- Don't commit datasets, model weights, runs or reports; they are git-ignored and belong on Hugging Face.
- Don't commit credentials (Kaggle, Modal or Hugging Face tokens) or any personal data.
- Update this guide or a command's `--help` text when behaviour changes.

## Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md). Report unacceptable behaviour privately to
mikan.research@gmail.com; reports are kept confidential.

## Licence

By contributing you agree that your contributions are licensed under the Apache License 2.0 (see `LICENSE`).
