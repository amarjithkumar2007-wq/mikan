---
title: Mikan demo
emoji: 🍊
colorFrom: yellow
colorTo: red
sdk: static
pinned: false
license: apache-2.0
short_description: Distilled 0.6B models running in your browser
models:
- mikan-research/massive-qwen3-0.6b-grpo-gguf
- mikan-research/banking77-qwen3-0.6b-gguf
datasets:
- mikan-research/massive-distill
- mikan-research/banking77-distill
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

Two 0.6B models distilled with [Mikan](https://github.com/mikan-research/mikan), running as GGUF Q4_K_M in the
browser with [wllama](https://github.com/ngxson/wllama) (llama.cpp in WebAssembly, MIT): a voice-assistant request
parser (MASSIVE en-US intent and slots) and a banking intent classifier (Banking77). Source: `spaces/demo/` in the
GitHub repository.

The model files are the evaluated ones, with the same prompts and grammars. wllama 4.0.0 bundles a newer llama.cpp
build than the evaluation's (commit `f5e6915c2`): on 300 validation items per task it gave the same output for 278
frames and 295 banking messages, and the same number of correct answers within two (205 vs 203, 253 vs 255).
