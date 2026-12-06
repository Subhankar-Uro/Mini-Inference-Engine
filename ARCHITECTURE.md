# Inference data flow and measurement

The engine uses the same model and prompt IDs for generation with a dynamic cache and the uncached reference. Prefill supplies the first generated token. Each subsequent step either consumes one new input token with prior per-layer K/V tensors or recomputes the entire prefix.

~~~mermaid
sequenceDiagram
  participant R as Generation runner
  participant D as Decoder
  participant K as Per-layer KV cache
  R->>D: Prefill full prompt
  D->>K: Store K and V
  D-->>R: First-token logits
  loop Remaining tokens
    R->>D: New token and position
    D->>K: Append K and V
    K-->>D: Prior and new K and V
    D-->>R: Next-token logits
  end
~~~

[Generation loop](src/mini_infer/generation.py) · [Cache storage](src/mini_infer/model/cache.py) · [Attention](src/mini_infer/model/self_attention.py) · [Matrix script](scripts/benchmark_decode_matrix.py)

The matched runs use batch one, FP32 and the same model, initial weights, prompt and generation length. The two warmups precede five measured trials per path. The speedup denominator is cached median end-to-end latency. CPU RSS and CUDA tensor allocation describe different boundaries. Exact output ID agreement in each row is a separate check from latency.

**Design choice and next experiment.** Dynamic appends simplify cache shape changes, while concatenation can copy earlier state and offset saved attention work. The profiler confirms extra concatenation calls in one case and does not quantify their causal contribution across the matrix. To test preallocation, fix the workload and device, compare separate end-to-end and decode measurements and record output parity, allocation and case-by-case regressions. This is future work. A small random-weight model does not establish serving economics or comparative performance against production inference systems.
