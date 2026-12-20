import sys

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from common.model import Config, load, make_prompt
from s01_kv_cache.engine import KVCache, forward, rope_tables

DEVICE = "cuda"
PROMPT_TOKENS = int(sys.argv[1]) if len(sys.argv) > 1 else 128
DECODE_STEPS = 20


def run(input_ids: torch.Tensor, weights: dict[str, torch.Tensor], config: Config) -> None:
    max_len = PROMPT_TOKENS + DECODE_STEPS
    cache = KVCache(config, max_len, DEVICE, torch.float32)
    cos_all, sin_all = rope_tables(max_len, config.head_dim, config.rope_theta, input_ids.device, torch.float32)
    with record_function("prefill"):
        next_token = torch.argmax(forward(input_ids, weights, config, cache, cos_all, sin_all), dim=-1)
        next_token.item()
    for _ in range(DECODE_STEPS):
        with record_function("decode_step"):
            logits = forward(next_token.view(1), weights, config, cache, cos_all, sin_all)
            next_token = torch.argmax(logits, dim=-1)
            next_token.item()


def intervals_ms(events: list) -> float:
    merged = []
    for start, end in sorted((e.time_range.start, e.time_range.end) for e in events):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged) / 1000


def main() -> None:
    _, weights, tokenizer, config = load(device=DEVICE)
    input_ids = make_prompt(tokenizer, PROMPT_TOKENS, DEVICE)
    with torch.inference_mode():
        run(input_ids, weights, config)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            run(input_ids, weights, config)
    events = prof.events()
    ranges = {"prefill", "decode_step"}
    gpu = [e for e in events if str(e.device_type).endswith("CUDA") and e.name not in ranges]
    windows = [e for e in events if e.name in ranges and str(e.device_type).endswith("CPU")]
    for name in ["prefill", "decode_step"]:
        rows = []
        for w in [w for w in windows if w.name == name]:
            inside = [e for e in gpu if w.time_range.start <= e.time_range.start < w.time_range.end]
            rows.append(((w.time_range.end - w.time_range.start) / 1000, intervals_ms(inside), len(inside)))
        rows.sort()
        wall, busy, count = rows[len(rows) // 2]
        print(f"{name}: wall {wall:.1f} ms | GPU busy {busy:.1f} ms ({busy / wall:.0%}) | GPU ops {count}")
    print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=15))
    prof.export_chrome_trace(f"s01_decode_torch_{PROMPT_TOKENS}.json")


if __name__ == "__main__":
    main()
