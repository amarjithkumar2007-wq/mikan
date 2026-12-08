"""GGUF students on CPU with llama.cpp (llama-cpp-python): prompt, decoding constraint, prediction.

The prompt comes from the chat template stored in the GGUF file itself (``tokenizer.chat_template``), rendered
with jinja2 in the same environment ``transformers`` uses, so any model family works and the CPU demo needs no
``transformers``. A file without a template is an error: guessing another family's format would give the model
the wrong prompt without any warning. ``check_render`` compares the rendering with the Hugging Face tokenizer's
and runs once the GGUF exists.
"""

from __future__ import annotations

import json
import time
from datetime import datetime

TEMPLATE_KEY = "tokenizer.chat_template"


def _environment(now: datetime | None = None):
    """Jinja environment matching ``transformers``' chat-template renderer (sandboxed)."""
    from jinja2.ext import loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise ValueError(message)

    def strftime_now(fmt):
        return (now or datetime.now()).strftime(fmt)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    return env


def render(template: str, system: str, text: str, bos_token: str = "", eos_token: str = "",
           now: datetime | None = None) -> str:
    """Prompt for one system + user turn with the generation prompt, from a Jinja chat ``template``.

    Thinking is off (``enable_thinking=False``), as in training. ``now`` fixes the date for templates that print
    it (``strftime_now``, as in Llama 3.2).
    """
    messages = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    return _environment(now).from_string(template).render(
        messages=messages, add_generation_prompt=True, enable_thinking=False,
        bos_token=bos_token, eos_token=eos_token)


def chat_template(llm) -> dict:
    """The chat template and special-token strings of a loaded GGUF (``Llama(path, vocab_only=True)`` is enough).

    Returns the ``template``, ``bos_token`` and ``eos_token`` arguments of ``render``. Raises ``ValueError`` when the
    file has no ``tokenizer.chat_template``.
    """
    template = (llm.metadata or {}).get(TEMPLATE_KEY)
    if not template:
        raise ValueError(f"the GGUF file has no {TEMPLATE_KEY!r} in its metadata, so its prompt format is unknown; "
                         "re-convert the model with its chat template")

    def token(token_id: int) -> str:
        return llm.detokenize([token_id], special=True).decode("utf-8") if token_id >= 0 else ""

    return {"template": template, "bos_token": token(llm.token_bos()), "eos_token": token(llm.token_eos())}


def prompt_tokens(llm, prompt: str) -> list[int]:
    """Token ids for a rendered prompt. The template writes ``bos_token`` itself when the family wants one, so
    the tokenizer must not add another."""
    return llm.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)


def check_render(tokenizer, llm, system: str, texts: list[str], now: datetime | None = None) -> None:
    """Raise if the prompt rendered from the GGUF's template differs from the tokenizer's chat template.

    ``llm`` is the converted file loaded with ``Llama(path, vocab_only=True)``, so the template compared is the one
    stored in the GGUF, not the one given to the converter.
    """
    spec = chat_template(llm)
    kw = {"enable_thinking": False} if "enable_thinking" in (tokenizer.chat_template or "") else {}
    for t in texts:
        ref = tokenizer.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": t}],
                                            tokenize=False, add_generation_prompt=True, **kw)
        got = render(system=system, text=t, now=now, **spec)
        if ref != got:
            raise ValueError(f"prompt mismatch for {t!r}:\n{ref!r}\nvs\n{got!r}")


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
    spec = chat_template(llm)
    preds, seconds = [], []
    for t in texts:
        t0 = time.perf_counter()
        out = llm.create_completion(prompt_tokens(llm, render(system=system, text=t, **spec)), max_tokens=max_tokens,
                                    temperature=0.0, top_k=1, grammar=g)
        seconds.append(time.perf_counter() - t0)
        preds.append(out["choices"][0]["text"])
    return {"preds": preds, "seconds": seconds}
