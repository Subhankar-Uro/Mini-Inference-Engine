# Transformer runtime and KV-cache layout

The [generation loop](src/mini_infer/generation.py) uses a Transformer decoder and the same greedy token selection for both paths. The decoder applies embedding, normalized grouped-query causal attention with RoPE, a gated feed-forward stage and a vocabulary projection. **Prefill** consumes the complete prompt and returns the first generated token. **Decode** emits subsequent tokens.

## Reference path

~~~mermaid
sequenceDiagram
    participant G as Greedy generation
    participant D as Transformer
    G->>D: Full prompt
    D-->>G: First-token logits
    loop Subsequent tokens
        G->>D: Prompt plus all tokens generated so far
        D-->>G: Next-token logits from recomputed prefix
    end
~~~

## Cached path

~~~mermaid
sequenceDiagram
    participant G as Greedy generation
    participant D as Transformer
    participant K as Per-layer KV tensors
    G->>D: Full prompt
    D->>K: Store projected prompt K and V
    D-->>G: First-token logits
    loop Subsequent tokens
        G->>D: New token at the next position
        D->>K: Append one K and one V position along the sequence axis
        K-->>D: Full cached context
        D-->>G: Next-token logits
    end
~~~

## Logical memory layout

Each of the L layers holds **two** tensors, each `[B, Hkv, T, D]`. Here `B` is batch, `Hkv` is KV heads, `T` is the current cached sequence length, and `D` is head dimension. Query heads can outnumber KV heads. The diagram describes logical axes. Physical storage, strides and temporary buffers depend on tensor operations and the allocator.

~~~mermaid
flowchart TD
    L["One layer"] --> K["K · batch × KV heads × tokens × head dim"]
    L --> V["V · batch × KV heads × tokens × head dim"]
    K --> KA["torch.cat on token axis"]
    V --> VA["torch.cat on token axis"]
    KA --> A["Attention over prior and new positions"]
    VA --> A
~~~

With bytes per scalar `s`, the resident logical payload is `2 × L × B × Hkv × T × D × s`. Its growth is linear in T. At a prompt of 128 positions and batch-one FP32, the measured models have these inferred payloads from their actual source configuration.

| Model | Layers | Query / KV heads | Head dimension | Payload per cached token | Payload at T = 128 |
| --- | ---: | --- | ---: | ---: | ---: |
| 721,792 parameters | 3 | 4 / 2 | 32 | 1,536 B | 192 KiB |
| 3,410,176 parameters | 4 | 4 / 2 | 64 | 4,096 B | 512 KiB |

The uncached path rebuilds the prefix without retaining these per-request tensors across decode calls. The cached path still reads the whole context during causal attention. The implementation also concatenates K and V on axis 2 for each continuation. Repeated copies can add allocation and memory traffic as T grows. The benchmark's allocated-memory and RSS counters include far more than the formula and use distinct boundaries.

[Cache contract](src/mini_infer/model/cache.py) · [Attention implementation](src/mini_infer/model/self_attention.py) · [Matrix runner](scripts/benchmark_decode_matrix.py)
