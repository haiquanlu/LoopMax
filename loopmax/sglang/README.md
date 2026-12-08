# LoopMax for SGLang

`loopmax.sglang` is a plugin for [SGLang](https://github.com/sgl-project/sglang) **0.5.23**. It is installed with
the rest of LoopMax (`pip install .` in the repository root, which also installs SGLang), and SGLang finds it through
its `sglang.srt.plugins` entry point when a server starts; no SGLang file is modified. The plugin adds

- the looped transformers below, which also serve plain autoregressive decoding, and
- the `LOOPMAX` speculative algorithm with its drafters.

| Target | `--model-path` | Shallow / full verification depth |
| --- | --- | --- |
| Ouro-1.4B | `ByteDance/Ouro-1.4B` | 1 / 4 loops |
| Ouro-2.6B | `ByteDance/Ouro-2.6B` | 1 / 4 loops |
| Huginn-3.5B | `tomg-group-umd/huginn-0125` | 8 / 32 loops |

## Serve

From the repository root:

```bash
# Autoregressive baseline
bash scripts/serve_sglang.sh ar ByteDance/Ouro-2.6B --port 30000

# LoopMax; DRAFTER is a Hub ID or a folder written by loopmax-export
bash scripts/serve_sglang.sh loopmax ByteDance/Ouro-2.6B DRAFTER --port 30000 --max-running-requests 16
```

The script is a thin wrapper around `sglang serve`. LoopMax itself needs only

```bash
sglang serve --model-path ByteDance/Ouro-2.6B \
    --speculative-algorithm LOOPMAX --speculative-draft-model-path DRAFTER \
    --attention-backend fa3 --mem-fraction-static 0.55
```

and sets the remaining options it depends on (BF16, page size 1, no radix cache, whole-prompt prefill).
LoopMax captures its CUDA graphs after SGLang has sized the KV pool, so `--mem-fraction-static` has to
leave room for them: 0.55 for Ouro, 0.72 for Huginn (which stores 134 KV planes per token).

How a server decodes follows from `--max-running-requests`:

- **1** — a dedicated single-request worker. Every verification window is one CUDA graph launch on the
  device: the drafter proposes a 16-token block, the shallow stage checks it, and while at least 8 of
  its tokens agree the window grows by another block; one full-depth pass then verifies the whole window.
- **2 or more** — rounds over all running requests. Each request drafts and shallow-verifies one block;
  if at least half of the requests pass the gate, every request gets a second block before the shared
  full-depth pass.

Decoding is greedy and lossless: the full-depth target decides every token. Requests that ask for
sampling, logprobs, grammars or penalties are rejected.

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `LOOPMAX_BLOCKS` | `2` | Most blocks per verification with 2 or more requests (1–4). `1` verifies single blocks at every concurrency. |
| `LOOPMAX_CACHE` | `~/.cache/loopmax` | Where the compiled single-request window (`solo_window.cu`, built with `nvcc` on first start) is kept. |
| `LOOPMAX_CHECK` | unset | `1` recomputes every round of 2 or more running requests eagerly and logs disagreements (slow; for debugging). |

## Layout

| Path in `loopmax/sglang/` | Contents |
| --- | --- |
| `__init__.py` | Registration: models, the `LOOPMAX` algorithm and the scheduler hooks |
| `options.py` | Server configuration and request validation |
| `worker.py` | The speculative worker and its accounting |
| `checkpoint.py` | The training contract a drafter must match |
| `models/` | Ouro and Huginn for SGLang (staged shallow / full passes) |
| `runtime/drafter.py`, `ouro_drafter.py`, `huginn_drafter.py` | Attention-only drafters on the target's final-loop KV cache |
| `runtime/target.py` | Staged verification graphs of one request |
| `runtime/solo.py`, `solo_window.cu` | The single-request window as one conditional CUDA graph |
| `runtime/packed.py`, `rounds.py`, `chain.py` | Batched rounds, block chains and their acceptance |

The hooks reach into SGLang's scheduler, so the plugin is tied to SGLang 0.5.23.
