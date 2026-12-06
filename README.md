# Mini-Inference Engine

A PyTorch decoder that implements KV-cached greedy generation and tests it against full-prefix recomputation.

I implemented causal attention, grouped-query attention, rotary position embeddings, RMSNorm, SwiGLU and the KV cache. The inference experiment checks exact token parity and times both generation paths on the same synthetic input. It uses a small randomly initialized model so the example needs no model or dataset download.

```mermaid
flowchart LR
  A[Prompt token IDs] --> B[Decoder layers]
  B --> C[Logits and greedy selection]
  C --> D[Append token]
  D --> E[Full-prefix baseline]
  D --> F[KV-cache decode]
  E --> B
  F --> B
```

## Reproduce locally

Validation used WSL Ubuntu, Python 3.11.15, PyTorch 2.14.1+cu130 and setuptools 84.2.1. The CUDA build loaded native sm_120 kernels on an RTX 5050 Laptop GPU with driver 596.13. CPU execution uses the same wheel. The Linux x86-64 lock records the project dependencies. Reproduce the audited shared test environment with:

~~~bash
uv venv --python 3.11 .venv
uv pip sync --python .venv/bin/python requirements-tested-cu130.txt
source .venv/bin/activate
~~~


From the source root in a configured environment:

```bash
PYTHONPATH=src python -m pytest
PYTHONPATH=src python scripts/benchmark_decode.py --device cpu
PYTHONPATH=src python scripts/benchmark_decode.py --device cuda
```

The benchmark uses seed 42, FP32, 721,792 parameters, one 128-token prompt and 24 new tokens. It warms each variant once and reports the median of five full greedy decode runs, with CUDA synchronization around each measured run. It fails if the generated IDs differ.

| Device | Uncached | KV cache | Uncached / cached |
| --- | ---: | ---: | ---: |
| CPU, two PyTorch threads | 94.054 ms | 27.650 ms | 3.402× |
| RTX 5050 Laptop GPU | 101.634 ms | 118.850 ms | 0.855× |

The cache helped in the measured CPU case. This implementation and workload were slower with caching on CUDA. The measurement includes Python generation and cache management and does not establish long-context or production throughput.

- `src/mini_infer/model/` contains the decoder layers and cache.
- `src/mini_infer/generation.py` contains greedy decoding paths.
- `tests/unit/` covers component behavior and generation.
- `scripts/benchmark_decode.py` and `evidence/` contain the runnable benchmark and measured results.

This repository’s scope is inference and numerical parity. OMEGA-R0 is a separate training and checkpoint experiment.

## Qualified runtime benchmark

~~~bash
PYTHONPATH=src python scripts/benchmark_decode_matrix.py --output evidence/local-decode-matrix.json
~~~

The new matrix measures FP32 batch-one generation at 32/8, 128/24, 256/32 and 512/48 prompt/generated tokens for 721,792 and 3,410,176 parameters. Five trials follow two warm-ups. CUDA synchronizes at prefill and decode boundaries. Prefill includes the first generated token. Decode throughput covers subsequent tokens. CUDA peak memory is PyTorch-allocated memory, and CPU peak memory is sampled process RSS. See [the measured matrix](evidence/phase2-decode-matrix.json) for both peak and incremental memory, latencies and tokens per second.

All 86 tests passed on the qualified build. Cached and uncached generated IDs matched across all 16 device/workload runs. CPU speedup ranged from 1.598× to 10.989×. CUDA ranged from 0.571× to 1.260×, with six measured improvements and two regressions. The earlier single-workload result above is historical evidence from the previous runtime.

In the profiled small 128/24 case, the cached path issued 378 concatenation operations versus 240 for full-prefix recomputation. The 138 additional operations match two cache tensors in each of three layers over 23 decode iterations. This identifies append overhead. Measuring its effect on total time independently would require a controlled preallocated-cache comparison.
