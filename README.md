# gguf-fit

[![tests](https://github.com/DY-AGENT/gguf-fit/actions/workflows/test.yml/badge.svg)](https://github.com/DY-AGENT/gguf-fit/actions/workflows/test.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Find out whether a GGUF model fits your GPU before you download half of it into VRAM and crash.**

`gguf-fit` reads only the header of a `.gguf` file (milliseconds, even for a 30 GB model) and estimates how much GPU memory llama.cpp will use: weights, KV cache, recurrent state, and compute buffer. It then tells you the largest `-ngl` and the largest context that fit in your budget.

- No dependencies: pure Python standard library, Python 3.10+
- Understands sliding-window attention (Gemma), shared-KV layers (Gemma 4), hybrid attention + recurrent layers (Qwen3.5, Mamba-style), GQA, MLA, tied embeddings, and quantized KV cache (`q8_0`, `q4_0`, …)
- Reads free VRAM from `nvidia-smi` automatically, or takes `--vram 8G`

```console
$ gguf-fit Qwen3.5-4B-Q4_K_M.gguf --vram 8G --ctx 32768 -ctk q8_0
Qwen3.5-4B  (qwen35, 32 layers, file 2.55 GiB, trained ctx 262144)
settings: ctx 32768, cache K/V q8_0/q8_0, parallel 1, ubatch 512

GPU memory with everything offloaded (-ngl 33):
  weights             2.54 GiB
  KV cache             544 MiB
  recurrent state       50 MiB
  compute buffer       565 MiB
  overhead             350 MiB
  total               4.02 GiB
  each extra 1K context adds 17 MiB of KV cache

budget: 8.00 GiB (--vram)
  fits fully. Largest context that still fits: 262144
  try: llama-server -m MODEL -ngl 33 -c 32768 -ctk q8_0 -ctv q8_0 -fa on
```

When it doesn't fit, you get the partial-offload answer instead:

```console
$ gguf-fit gemma-4-E4B-Q4_K_M.gguf --vram 3G --ctx 16384
...
budget: 3.00 GiB (--vram)
  does not fit fully; up to -ngl 35 of 43 fits (2.99 GiB).
  try: llama-server -m MODEL -ngl 35 -c 16384
```

## Install

```bash
pip install git+https://github.com/DY-AGENT/gguf-fit
```

Or run it without installing: clone the repository and run `python -m gguf_fit MODEL.gguf`.

## Options

| Option | Meaning | Default |
| --- | --- | --- |
| `--vram 8G` | GPU memory budget (`8G`, `7.5GiB`, `7600M`) | free memory from `nvidia-smi` |
| `--ctx`, `-c` | context size, same as llama.cpp `--ctx-size` | 8192 |
| `-ctk`, `-ctv` | KV cache types: `f16`, `bf16`, `f32`, `q8_0`, `q5_1`, `q5_0`, `q4_1`, `q4_0`, `iq4_nl` | `f16` |
| `--parallel`, `-np` | parallel sequences (`llama-server --parallel`) | 1 |
| `--ubatch`, `-ub` | micro-batch size | 512 |
| `--swa-full` | full-size cache for sliding-window layers | off |
| `--overhead` | CUDA context and other fixed overhead, MiB | 350 |
| `--json` | machine-readable output | off |

## Use it from Python

```python
from gguf_fit import read_gguf, profile, estimate, max_ngl, Settings

p = profile(read_gguf("model.gguf"))
s = Settings(ctx=16384, cache_type_k="q8_0", cache_type_v="q8_0")
print(estimate(p, s).as_mib())
print(max_ngl(p, s, budget_bytes=6 * 1024**3))
```

## How accurate is it?

Checked against the memory lines llama.cpp itself printed when loading two models (CUDA, `-c 32768 -np 8 -ub 512`):

| Model | Part | llama.cpp log | gguf-fit | Difference |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5-4B Q4_K_M (hybrid, q8_0 cache) | GPU weights | 2603.5 MiB | 2603.5 MiB | 0% |
| | KV cache | 544.0 MiB | 544.0 MiB | 0% |
| | recurrent state | 402.0 MiB | 402.0 MiB | 0% |
| | compute buffer | 537.3 MiB | 565.0 MiB | +5% |
| Gemma 4 E4B-class fine-tune, Q4_K_M (SWA + shared KV, q4_0 cache) | GPU weights | 3023.1 MiB | 2970.5 MiB | −1.7% |
| | KV cache (full + SWA) | 194.6 MiB | 194.6 MiB | 0% |
| | compute buffer | 595.8 MiB | 592.0 MiB | −0.6% |

The fixed overhead (CUDA context, cuBLAS workspace, driver) varies by GPU and driver, which is why `--overhead` is adjustable. Other backends (Vulkan, Metal, ROCm) allocate similarly but were not measured. Architectures with unusual layouts may be off; the tool prints a `note:` when it had to guess. Please open an issue with your llama.cpp load log if a number is wrong.

## How it works

- **Weights**: tensor sizes come from offset differences in the tensor table, so new quantization types work without a lookup table. `-ngl N` offloads the last `N` repeating layers; the output layer moves to the GPU once `N` exceeds the layer count.
- **KV cache**: per attention layer, `cells × n_head_kv × (key_length × bytes_K + value_length × bytes_V)`. Sliding-window layers keep `n_swa × n_seq + n_ubatch` cells (rounded up to 256). Layers that reuse an earlier layer's cache hold none.
- **Recurrent state**: `(conv_kernel − 1) × (inner + 2 × groups × state) + inner × state` floats per layer per sequence.
- **Compute buffer**: about `n_ubatch × (n_vocab + 16 × n_embd) × 4` bytes; the logits of one micro-batch dominate.

## License

MIT
