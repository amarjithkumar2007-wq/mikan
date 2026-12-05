"""Score a student's answers with token log-probabilities, for routing (GPU; runs on a Kaggle or Colab T4).

    python -m mikan.route.score --data <bundle>/data --task banking77 --model Qwen/Qwen3-1.7B \
        --adapter <run>/best_adapter --split golden --calib-outside 5000 --out runs/score-1.7b-5000

Decoding is the greedy decoding SFT evaluation uses (same prompt, same post-processing), so ``pred`` matches the
run's own predictions; each answer also gets ``token_logprobs``, the log-probability of every generated token
before the end-of-turn token (the same tokens an OpenAI-compatible server returns in ``logprobs.content``).

Splits: ``--split`` names task splits to score (``golden``, ``val``); ``--calib-outside N`` adds ``calib``: the train
items *outside* the first N of the seeded order a ``--n-train N`` student was trained on, so the calibration items
were never trained on and are not val or golden. Writes ``<split>_scored.jsonl`` rows ``{"id", "pred",
"token_logprobs"}`` and ``score_meta.json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

from ..train.examples import load_task, seeded_order, student_messages, thinking_kwargs
from ..train.gen import postprocess


def calibration_rows(train: list[dict], n_used: int, seed: int = 0) -> list[dict]:
    """Train rows a ``nested_subset(train, n_used, seed)`` student never saw, in the same seeded order."""
    if n_used <= 0 or n_used >= len(train):
        raise ValueError("--calib-outside needs 0 < N < number of train rows")
    return seeded_order(train, seed)[n_used:]


def cut(token_ids: list[int], logprobs: list[float], stop_ids: set[int]) -> list[float]:
    """Log-probabilities of the tokens before the first stop (end-of-turn, EOS or padding) token."""
    out = []
    for t, lp in zip(token_ids, logprobs):
        if t in stop_ids:
            break
        out.append(lp)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score student answers with token log-probabilities")
    p.add_argument("--data", required=True)
    p.add_argument("--task", default="banking77")
    p.add_argument("--teacher-dir", default="teacher")
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", required=True, help="LoRA adapter folder (adapter_model.safetensors + config)")
    p.add_argument("--split", default="golden", help="comma list of task splits to score")
    p.add_argument("--calib-outside", type=int, default=0, help="also score train items outside the first N")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-seq", type=int, default=256)
    p.add_argument("--max-new", type=int, default=0, help="0 = 24 labels / 96 frames / 256 json")
    p.add_argument("--limit", type=int, default=0, help="score only the first N items per split (smoke runs)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data)

    from unsloth import FastLanguageModel  # noqa: I001  (must come before transformers)
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    task = load_task(data, args.task, "gold")
    kind = task["kind"]
    max_new = args.max_new or {"labels": 24, "frames": 96, "json": 256}[kind]
    splits = {s: task[s] for s in args.split.split(",") if s}
    if args.calib_outside:
        splits["calib"] = calibration_rows(task["train"], args.calib_outside, args.seed)
    if args.limit:
        splits = {k: v[: args.limit] for k, v in splits.items()}

    cfg = json.loads((Path(args.adapter) / "adapter_config.json").read_text())
    model, tok = FastLanguageModel.from_pretrained(model_name=args.model, max_seq_length=args.max_seq,
                                                   load_in_4bit=False, dtype=None)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = FastLanguageModel.get_peft_model(
        model, r=cfg["r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0, bias="none",
        target_modules=sorted(cfg["target_modules"]), use_gradient_checkpointing=False, random_state=args.seed)
    res = set_peft_model_state_dict(model, load_file(str(Path(args.adapter) / "adapter_model.safetensors")))
    if getattr(res, "unexpected_keys", None):
        raise SystemExit(f"adapter does not match the model: {res.unexpected_keys[:3]}")
    FastLanguageModel.for_inference(model)

    from ..train.examples import end_of_turn

    tk = thinking_kwargs(tok)
    stop_ids = {tok.convert_tokens_to_ids(end_of_turn(tok, **tk))}
    for t in (tok.eos_token_id, tok.pad_token_id):
        if t is not None:
            stop_ids.add(t)

    def prompt(text: str) -> str:
        return tok.apply_chat_template(student_messages(text, kind, task["system"]), tokenize=False,
                                       add_generation_prompt=True, **tk)

    meta = {"model": args.model, "adapter": str(args.adapter), "task": args.task, "kind": kind,
            "calib_outside": args.calib_outside, "seed": args.seed, "max_new_tokens": max_new,
            "score_source": "transformers greedy (unconstrained), log-softmax of the raw logits",
            "gpu": torch.cuda.get_device_name(0), "splits": {}}
    tok.padding_side = "left"
    for name, rows in splits.items():
        t0 = time.time()
        results = []
        with torch.no_grad():
            for i in range(0, len(rows), args.batch):
                batch = rows[i : i + args.batch]
                enc = tok([prompt(r["text"]) for r in batch], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(model.device)
                gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, use_cache=True,
                                     pad_token_id=tok.pad_token_id, output_scores=True, return_dict_in_generate=True)
                new = gen.sequences[:, enc["input_ids"].shape[1]:]
                if gen.scores:
                    steps = torch.stack(gen.scores, dim=1).float().log_softmax(-1)  # [batch, steps, vocab]
                else:  # generate returned no scores: one teacher-forced pass over prompt + answer gives the same
                    mask = torch.cat([enc["attention_mask"], torch.ones_like(new)], dim=1)
                    pos = (mask.cumsum(-1) - 1).clamp(min=0)
                    logits = model(input_ids=gen.sequences, attention_mask=mask, position_ids=pos).logits
                    p0 = enc["input_ids"].shape[1]
                    steps = logits[:, p0 - 1 : p0 - 1 + new.shape[1]].float().log_softmax(-1)
                    del logits
                chosen = steps.gather(-1, new[:, : steps.shape[1]].unsqueeze(-1)).squeeze(-1)
                texts = tok.batch_decode(new, skip_special_tokens=True)
                for r, ids, lps, text in zip(batch, new.tolist(), chosen.tolist(), texts):
                    results.append({"id": r["id"], "pred": postprocess(text, first_line=(kind == "labels")),
                                    "token_logprobs": cut(ids, lps, stop_ids)})
                del enc, gen, steps, chosen
        gc.collect(); torch.cuda.empty_cache()
        with open(out / f"{name}_scored.jsonl", "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        meta["splits"][name] = {"n": len(results), "seconds": round(time.time() - t0, 1)}
        print(f"[score] {name}: {len(results)} items in {time.time() - t0:.0f}s", flush=True)
    (out / "score_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
