"""Build the static demo Space into ``build/space-demo/``.

    uv run --isolated --no-project --python 3.12 --with "llama-cpp-python @ <0.3.38 wheel URL>" \
        python spaces/demo/build.py

Writes ``config.json`` (prompt text around the user input, grammars, model files) from the same code the
evaluation used, and copies the pinned wllama release (MIT) next to the page. Needs the prepared label lists in
``data/``.
"""

from __future__ import annotations

import io
import json
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "build" / "space-demo"
WLLAMA = "https://registry.npmjs.org/@wllama/wllama/-/wllama-4.0.0.tgz"
ORG = "mikan-research"

sys.path.insert(0, str(HERE))
import mikan_demo as d  # noqa: E402


def lines(path: Path) -> list[str]:
    return [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def around(system: str) -> tuple[str, str]:
    """The prompt text before and after the user's input."""
    pre, post = d.render(system, "\x00").split("\x00")
    return pre, post


def config() -> dict:
    from llama_cpp.llama_grammar import json_schema_to_gbnf  # what LlamaGrammar.from_json_schema compiles

    intents, types = lines(REPO / "data/massive/intents.txt"), lines(REPO / "data/massive/slot_types.txt")
    labels = lines(REPO / "data/banking77/labels.txt")
    tasks = {}
    for key, repo, system, grammar, max_tokens in [
        ("frames", "massive-qwen3-0.6b-grpo-gguf", d.FRAMES_SYSTEM,
         json_schema_to_gbnf(json.dumps(d.frame_schema(intents, types))), 96),
        ("banking77", "banking77-qwen3-0.6b-gguf", d.BANKING_SYSTEM, d.labels_gbnf(labels), 24),
    ]:
        pre, post = around(system)
        tasks[key] = {"repo": f"{ORG}/{repo}", "file": f"{repo}-Q4_K_M.gguf",
                      "url": f"https://huggingface.co/{ORG}/{repo}/resolve/main/{repo}-Q4_K_M.gguf",
                      "prompt_before": pre, "prompt_after": post, "grammar": grammar, "max_tokens": max_tokens}
    return tasks


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for f in ("index.html", "app.js", "README.md"):
        shutil.copy(HERE / f, OUT / f)
    (OUT / "config.json").write_text(json.dumps(config(), indent=1) + "\n", encoding="utf-8")
    with urllib.request.urlopen(WLLAMA, timeout=120) as r:
        tar = tarfile.open(fileobj=io.BytesIO(r.read()), mode="r:gz")
    for m in tar.getmembers():
        name = m.name.removeprefix("package/")
        if m.isfile() and (name.startswith("esm/") or name == "LICENCE") and not name.endswith((".d.ts", ".d.cts", ".map", ".cjs")):
            dest = OUT / "wllama" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(tar.extractfile(m).read())
    print(f"built {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
