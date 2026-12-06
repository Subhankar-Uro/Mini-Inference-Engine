# What the CPU and CUDA measurements show

![Matched median end-to-end latency for cached and uncached decoding, split by device](evidence/median-latency.png)

![Decode throughput from the recorded steady decode stage, split by device](evidence/decode-throughput.png)

The [full matrix](evidence/phase2-decode-matrix.json) records all 16 matched cases, including prefill, decode and total medians. Throughput is the runner’s recorded **decode** tokens/s, excluding the first generated token from prefill. End-to-end latency includes the entire batch-one FP32 generation. Use the axis units and same workload when quoting a figure. The 0.571× and 0.766× CUDA regressions remain in the main README table.

![CUDA peak allocated memory from the matched cases](evidence/cuda-allocated-memory.png)

CUDA peak measures PyTorch-allocated bytes. CPU RSS measures the whole process sampled at 1 ms. They do not share a comparable baseline. The source records both. The figure shows GPU allocated memory only and includes weights and intermediates in addition to any logical K/V payload.

**What was observed.** The smaller 128/24 profile counted 378 `aten::cat` operations in the cached path and 240 in the uncached path, on both devices. The difference of 138 matches two cache appends per layer for three layers and 23 continuation steps. Operator counts alone do not assign time, memory traffic or causality to the two CUDA regressions.

| Candidate experiment | What to hold fixed and what to verify |
| --- | --- |
| Static cache | Write into preallocated positions with an explicit valid length. Test output parity, capacity limits, allocator traces, end-to-end time and device work against dynamic storage. |
| Batch sizes and padding | Define a per-request length/mask contract. Compare latency percentiles and throughput across mixed lengths under the same model and generation policy. |
| Streaming | Measure first-token and inter-token time separately, plus cancellation and cache cleanup. Compare delivered token IDs with the existing reference. |
| Quantized execution | Compare memory and latency on the same hardware with declared precision, kernel support, numerical tolerance and distortion checks. |
| Serving | Only after correctness, assess request isolation, quality of service and memory admission under a controlled load generator. Deployment and commercial savings remain unevaluated. |

Potential infrastructure value comes from understanding where reuse pays for itself and predicting per-request memory. This artifact uses small random-weight models and is an inspectable experiment. Production capacity, framework superiority and real-model quality are outside its evidence.
