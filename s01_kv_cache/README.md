# Title

Step 01: [title placeholder]

## TL;DR

## Setup

```bash
python -m s01_kv_cache.run --quick
python -m s01_kv_cache.run
python -m pytest tests/test_s01_engine.py tests/test_generation_matches_ref.py -s
```

## What changed from Step 00

```bash
diff s00_baseline/engine.py s01_kv_cache/engine.py
```

## Why past K and V never change

## The cache as a tensor: [layers, kv_heads, max_len, head_dim]

## Prefill vs decode

## Correctness

## Results

### E1: step time vs sequence length

![E1 step time](results/e1_step_time_TIMESTAMP_step_time.png)

![E1 step time, cache only](results/e1_step_time_TIMESTAMP_step_time_cache_only.png)

### E2: total generation time

![E2 total time](results/e2_total_time_TIMESTAMP_total_time.png)

### E4: peak GPU memory vs sequence length

![E4 peak memory](results/e4_peak_memory_TIMESTAMP_peak_memory.png)

### E5: bytes, FLOPs and achieved bandwidth per decode step

![E5 achieved bandwidth](results/e5_memory_movement_TIMESTAMP_achieved_bandwidth.png)

![E5 step time vs floor](results/e5_memory_movement_TIMESTAMP_step_time_vs_floor.png)

![E5 FLOPs per step](results/e5_memory_movement_TIMESTAMP_flops_per_step.png)

## Where the memory moves per token

## What's next: Step 02
