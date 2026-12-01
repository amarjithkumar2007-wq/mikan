"""GGUF students on CPU with llama.cpp (llama-cpp-python): prompt, decoding constraint, prediction.

The prompt is rendered by hand in Qwen3's chat format (thinking off), so the CPU demo needs no
``transformers``; ``check_render`` compares it with the HF tokenizer's rendering before evaluation.
"""

from __future__ import annotations

import json
import time


def render(system: str, text: str) -> str:
    """Qwen3 chat prompt for one system + user turn, generation prompt added, thinking disabled."""
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def check_render(tokenizer, system: str, texts: list[str]) -> None:
    """Raise if ``render`` differs from the tokenizer's chat template for any text."""
    for t in texts:
        ref = tokenizer.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": t}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if ref != render(system, t):
            raise ValueError(f"prompt mismatch for {t!r}:\n{ref!r}\nvs\n{render(system, t)!r}")


def labels_gbnf(labels: list[str]) -> str:
    """GBNF grammar that accepts exactly one of the labels."""
    def lit(s: str) -> str:
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'

    return "root ::= " + " | ".join(lit(x) for x in labels) + "\n"


def grammar(constraint: dict | None):
    """llama.cpp grammar for a ``plan.constraint`` dict (``{"choice": [...]}`` or ``{"json": schema}``)."""
    if not constraint:
        return None
    from llama_cpp import LlamaGrammar

    if "choice" in constraint:
        return LlamaGrammar.from_string(labels_gbnf(constraint["choice"]), verbose=False)
    return LlamaGrammar.from_json_schema(json.dumps(constraint["json"]), verbose=False)


def load(model_path: str, threads: int):
    from llama_cpp import Llama

    return Llama(model_path=model_path, n_ctx=1024, n_threads=threads, n_threads_batch=threads, seed=0,
                 verbose=False)


def predict(llm, system: str, texts: list[str], constraint: dict | None, max_tokens: int) -> dict:
    """Greedy completion per text; returns predictions and seconds per request."""
    g = grammar(constraint)
    preds, seconds = [], []
    for t in texts:
        t0 = time.perf_counter()
        out = llm.create_completion(render(system, t), max_tokens=max_tokens, temperature=0.0, top_k=1,
                                    grammar=g)
        seconds.append(time.perf_counter() - t0)
        preds.append(out["choices"][0]["text"])
    return {"preds": preds, "seconds": seconds}
