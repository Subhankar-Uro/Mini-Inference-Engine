"""Profile greedy generation on a bounded, reproducible synthetic workload."""

import argparse
import copy
import json
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter

import psutil
import torch

from mini_infer.generation import greedy_generate, greedy_generate_cached
from mini_infer.model.config import TransformerConfig
from mini_infer.model.transformer import MiniInferForCausalLM


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def decode(model, prompt, new_tokens, cached, timings=False):
    device = prompt.device
    if timings:
        sync(device)
    start = perf_counter()
    result = model(prompt, use_cache=cached)
    logits, cache = (result.logits, result.past_key_values) if cached else (result, None)
    next_id = logits[:, -1:].argmax(dim=-1)
    tokens = torch.cat((prompt, next_id), dim=-1)
    if timings:
        sync(device)
    prefetched = perf_counter()
    for _ in range(new_tokens - 1):
        result = model(next_id, past_key_values=cache, use_cache=True) if cached else model(tokens)
        logits, cache = (result.logits, result.past_key_values) if cached else (result, None)
        next_id = logits[:, -1:].argmax(dim=-1)
        tokens = torch.cat((tokens, next_id), dim=-1)
    if timings:
        sync(device)
    return tokens[:, prompt.shape[-1]:], (prefetched - start) * 1000, (perf_counter() - prefetched) * 1000


def memory(model, prompt, generation, cached):
    if prompt.is_cuda:
        sync(prompt.device)
        baseline = torch.cuda.memory_allocated(prompt.device)
        torch.cuda.reset_peak_memory_stats(prompt.device)
        decode(model, prompt, generation, cached)
        sync(prompt.device)
        peak = torch.cuda.max_memory_allocated(prompt.device)
        return {"metric": "CUDA allocated bytes", "peak_bytes": peak, "delta_bytes": peak - baseline}
    process = psutil.Process()
    stop = Event()
    baseline = process.memory_info().rss
    samples = [baseline]

    def sample():
        while not stop.wait(0.001):
            samples.append(process.memory_info().rss)

    sampler = Thread(target=sample)
    sampler.start()
    try:
        decode(model, prompt, generation, cached)
        samples.append(process.memory_info().rss)
    finally:
        stop.set()
        sampler.join()
    peak = max(samples)
    return {"metric": "CPU process RSS sampled at 1 ms", "peak_bytes": peak, "delta_bytes": peak - baseline}


def compare_logits(cpu, gpu, prompt):
    cache_cpu, cache_gpu = None, None
    prefix = prompt
    for step in range(8):
        cur = prefix if step == 0 else prefix[:, -1:]
        a = cpu(cur, use_cache=True, past_key_values=cache_cpu)
        b = gpu(cur.cuda(), use_cache=True, past_key_values=cache_gpu)
        ref = cpu(prefix)[:, -1]
        torch.testing.assert_close(a.logits[:, -1], ref, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(b.logits[:, -1].cpu(), ref, rtol=3e-4, atol=4e-5)
        cache_cpu, cache_gpu = a.past_key_values, b.past_key_values
        prefix = torch.cat((prefix, ref.argmax(dim=-1, keepdim=True)), dim=-1)


def measure(model, prompt, generation, cached, repeat):
    for _ in range(2):
        decode(model, prompt, generation, cached, timings=True)
    runs = [decode(model, prompt, generation, cached, timings=True) for _ in range(repeat)]
    prefill = median(r[1] for r in runs)
    continuation = median(r[2] for r in runs)
    total = median(r[1] + r[2] for r in runs)
    return runs[-1][0].cpu(), {
        "prefill_ms": round(prefill, 3),
        "decode_ms": round(continuation, 3),
        "total_ms": round(total, 3),
        "decode_tokens_per_second": round((generation - 1) * 1000 / continuation, 3),
        "memory": memory(model, prompt, generation, cached),
    }


def profile_calls(model, prompt):
    rows = {}
    for cached in (False, True):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            decode(model, prompt, 24, cached, timings=True)
        counts = {e.key: e.count for e in profile.key_averages()}
        rows["cached" if cached else "uncached"] = {
            key: counts.get(key, 0) for key in ("aten::cat", "aten::bmm", "aten::linear")
        }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, choices=range(3, 11), default=5)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    has_cuda = torch.cuda.is_available()
    rows, calls = [], {}
    with torch.inference_mode():
        for hidden, layers in ((128, 3), (256, 4)):
            torch.manual_seed(42)
            config = TransformerConfig(
                hidden_size=hidden, intermediate_size=hidden * 3, num_attention_heads=4,
                num_key_value_heads=2, vocab_size=512, num_hidden_layers=layers,
                max_position_embeddings=640,
            )
            cpu = MiniInferForCausalLM(config).eval()
            models = [cpu]
            if has_cuda:
                models.append(copy.deepcopy(cpu).cuda())
                compare_logits(cpu, models[-1], torch.randint(0, 512, (1, 32)))
            count = sum(p.numel() for p in cpu.parameters())
            for size, generation in ((32, 8), (128, 24), (256, 32), (512, 48)):
                prompt_cpu = torch.randint(0, 512, (1, size))
                reference = None
                for model in models:
                    prompt = prompt_cpu.to(next(model.parameters()).device)
                    plain, results_plain = measure(model, prompt, generation, False, args.repeats)
                    cached, results_cached = measure(model, prompt, generation, True, args.repeats)
                    torch.testing.assert_close(plain, cached, rtol=0, atol=0)
                    if reference is None:
                        reference = plain
                    else:
                        torch.testing.assert_close(plain, reference, rtol=0, atol=0)
                    for run, expected in ((greedy_generate, plain), (greedy_generate_cached, cached)):
                        actual = run(model, prompt, max_new_tokens=generation).generated_token_ids.cpu()
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    rows.append({
                        "device": prompt.device.type, "parameters": count, "prompt": size,
                        "new_tokens": generation, "uncached": results_plain, "cached": results_cached,
                        "speedup_total": round(results_plain["total_ms"] / results_cached["total_ms"], 3),
                        "token_parity": True,
                    })
                    if hidden == 128 and size == 128:
                        calls[prompt.device.type] = profile_calls(model, prompt)
    result = {
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name() if has_cuda else None,
        "repeat": args.repeats, "warmups": 2, "torch_cpu_threads": 2, "dtype": "float32",
        "matrix": rows, "profile_operator_counts_for_128_24": calls,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(row["device"], row["parameters"], row["prompt"], row["new_tokens"], row["speedup_total"])


if __name__ == "__main__":
    main()
