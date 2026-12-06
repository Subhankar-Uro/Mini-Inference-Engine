# Mini-Inference Engine

A PyTorch decoder that reuses attention keys and values during greedy generation. I implemented the decoder, dynamic KV cache and matched benchmark.

## When does KV reuse pay for itself?

Autoregressive generation repeatedly needs earlier attention context. I built matched full-prefix and dynamic-cache paths to measure when saved computation outweighs extra memory traffic and allocation. This is an inspectable inference experiment with a small two-model benchmark.

| Explore | What to inspect |
| --- | --- |
| [Runtime and cache](RUNTIME.md) | Prefill versus decode, separate sequence diagrams and actual KV shapes and memory scaling |
| [Performance evidence](PERFORMANCE.md) | Latency, decode throughput, CUDA allocated memory, profiling boundaries and a staged runtime roadmap |
| [Reproduction](#verify-on-cpu) | Hash-pinned CPU checks, with a separate CUDA benchmark procedure |

## Latest benchmark and numerical parity

Cached and uncached decoding produced identical token IDs in all 16 cases. A separate CPU/CUDA logits comparison passed its stated tolerance. The cache improved all eight CPU workloads and six of eight CUDA workloads on the RTX 5050 Laptop GPU. The highlighted GPU regressions were **0.571×** for 721,792 parameters at 32/8 tokens and **0.766×** for 3,410,176 parameters at 128/24 tokens.

| Device | Parameters | Prompt / generated tokens | Uncached ms | Cached ms | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 721,792 | 32 / 8 | 9.007 | 5.635 | 1.598× |
| CUDA | 721,792 | 32 / 8 | 25.959 | 45.439 | **0.571×** |
| CPU | 721,792 | 128 / 24 | 61.162 | 25.744 | 2.376× |
| CUDA | 721,792 | 128 / 24 | 82.941 | 70.603 | 1.175× |
| CPU | 721,792 | 256 / 32 | 142.750 | 28.710 | 4.972× |
| CUDA | 721,792 | 256 / 32 | 107.685 | 98.473 | 1.094× |
| CPU | 721,792 | 512 / 48 | 516.453 | 47.672 | 10.833× |
| CUDA | 721,792 | 512 / 48 | 171.085 | 135.796 | 1.260× |
| CPU | 3,410,176 | 32 / 8 | 31.487 | 19.531 | 1.612× |
| CUDA | 3,410,176 | 32 / 8 | 41.682 | 36.695 | 1.136× |
| CPU | 3,410,176 | 128 / 24 | 197.108 | 42.899 | 4.595× |
| CUDA | 3,410,176 | 128 / 24 | 113.609 | 148.350 | **0.766×** |
| CPU | 3,410,176 | 256 / 32 | 437.384 | 76.663 | 5.705× |
| CUDA | 3,410,176 | 256 / 32 | 139.929 | 118.042 | 1.185× |
| CPU | 3,410,176 | 512 / 48 | 1533.598 | 139.556 | 10.989× |
| CUDA | 3,410,176 | 512 / 48 | 243.418 | 209.080 | 1.164× |

The table uses median end-to-end latency for batch-one FP32 generation. Speedup is uncached latency divided by cached latency. The [complete benchmark data](evidence/phase2-decode-matrix.json) includes prefill and decode timing, tokens/s, memory measurements and token parity. Five trials follow two warmups. CUDA synchronizes at the stage boundaries. Prefill includes the first generated token. CPU memory is sampled RSS and CUDA memory is PyTorch-allocated memory.

In the profiled small 128/24 case, the cached path used 138 more concatenations than full-prefix recomputation. This identifies one source of overhead. A static preallocated cache would be a separate experiment.

![All sixteen cached versus uncached timings, including two CUDA regressions](evidence/cache-speedup.png)

## How it works

I implemented grouped-query causal attention, rotary embeddings, RMSNorm, SwiGLU and the two greedy generation paths.

```mermaid
flowchart TD
  A[Prompt token IDs] --> B[Decoder layers]
  B --> C[Logits and greedy selection]
  C --> D[Append token]
  D --> E[Full-prefix baseline]
  D --> F[KV-cache decode]
  E --> B
  F --> B
```

## Verify on CPU

Use Python 3.11.15 on Linux x86-64. The same hash-pinned requirements file is used by the GitHub Actions CPU job. CUDA-specific tests skip on this runner.

~~~bash
python3.11 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r requirements-ci.txt
python -m pytest -q
~~~

## Reproduce the local CUDA qualification

The measured environment used Ubuntu under WSL, Python 3.11.15, PyTorch 2.14.1+cu130, native sm_120, and driver 596.13. This is a separate environment from the hosted CPU check. The test model is randomly initialized and needs no model or dataset download.

~~~bash
uv venv --python 3.11 .venv
uv pip sync --python .venv/bin/python requirements-tested-cu130.txt
source .venv/bin/activate
python -m pytest -q
PYTHONPATH=src python scripts/benchmark_decode_matrix.py --output evidence/local-decode-matrix.json
~~~

The recorded local GPU suite passed all 86 tests. The earlier single-workload run is preserved in `evidence/`.

[Prefill/decode sequence, profiling interpretation and next experiment](ARCHITECTURE.md).

## Attribution and usage

Original materials by Soumya Subhankar Ranasingh are provided for portfolio inspection and technical discussion. Existing third-party terms apply to their respective materials. See the [copyright and usage notice](COPYRIGHT.md) for permissions and contact details.
