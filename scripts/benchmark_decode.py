"""Time complete greedy decoding on synthetic token IDs and verify cache parity."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

from mini_infer.generation import greedy_generate, greedy_generate_cached
from mini_infer.model.config import TransformerConfig
from mini_infer.model.transformer import MiniInferForCausalLM


def measure(run, model, prompt, tokens, repeats):
    def synchronize():
        if prompt.is_cuda:
            torch.cuda.synchronize(prompt.device)

    run(model, prompt, max_new_tokens=tokens)
    synchronize()
    samples = []
    for _ in range(repeats):
        started = perf_counter()
        result = run(model, prompt, max_new_tokens=tokens)
        synchronize()
        samples.append((perf_counter() - started) * 1000)
    if result.num_generated_tokens != tokens:
        raise RuntimeError("Unexpected generated-token count")
    return result.generated_token_ids, median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, choices=range(1, 21), default=5)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    config = TransformerConfig(
        hidden_size=128,
        intermediate_size=384,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=512,
        num_hidden_layers=3,
        max_position_embeddings=256,
    )
    model = MiniInferForCausalLM(config).to(args.device).eval()
    prompt = torch.randint(0, config.vocab_size, (1, 128)).to(args.device)
    tokens = 24
    with torch.inference_mode():
        full, uncached = measure(greedy_generate, model, prompt, tokens, args.repeats)
        cached, with_cache = measure(greedy_generate_cached, model, prompt, tokens, args.repeats)
    if not torch.equal(full, cached):
        raise RuntimeError("Cached and uncached decoding produced different token IDs")
    print(json.dumps({
        "device": args.device,
        "parameters": sum(value.numel() for value in model.parameters()),
        "prompt_tokens": prompt.shape[-1],
        "generated_tokens": tokens,
        "repeats": args.repeats,
        "uncached_ms_median": round(uncached, 3),
        "cached_ms_median": round(with_cache, 3),
        "speedup": round(uncached / with_cache, 3),
        "identical_generated_tokens": True,
    }, indent=2))


if __name__ == "__main__":
    main()
