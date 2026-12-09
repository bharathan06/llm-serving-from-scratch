# Title

Step 00: a Qwen2.5 forward pass in plain tensor ops, with greedy generation and no KV cache

## TL;DR

[One-paragraph summary, written after the results are in.]

Without a KV cache, each decode step went from [X ms] at 10 tokens to [Y ms] at 300 tokens on a T2000 (FP32).

## Setup

| Item | Value |
| --- | --- |
| GPU | NVIDIA Quadro T2000, 4 GB, compute capability 7.5, 30 W power cap, no Tensor Cores |
| OS | WSL2 Ubuntu |
| Python | 3.14 |
| PyTorch | 2.15.0+cu132 |
| Transformers | 5.26.0 |
| Model | Qwen/Qwen2.5-0.5B-Instruct |
| Precision | FP32 everywhere |
| Driver | [from results JSON] |

How to run, from the repository root:

```bash
python -m s00_baseline.part_a
python -m pytest tests/test_s00_engine.py -s
python -m s00_baseline.run --quick
python -m s00_baseline.run
```

## The problem

[What we are building and why a from-scratch forward pass is the starting point.]

## The idea

[Greedy decoding without a cache: every step feeds the whole sequence back into the model.]

## Implementation

[Walk through `engine.py` in the order the forward pass runs: softmax, causal mask, RMSNorm, RoPE, attention with GQA, MLP, decoder layer, forward, generate.]

## Correctness

[Test results: max absolute logit difference per prompt, first-layer-that-differs check, greedy tokens match.]

| Prompt tokens | Max abs logit diff | Greedy tokens match |
| --- | --- | --- |
| 8 | [value] | [yes/no] |
| 60 | [value] | [yes/no] |
| 300 | [value] | [yes/no] |

## Results

### E1: step time vs sequence length

[E1 chart]

[What the chart shows.]

### E2: total time for 100 and 300 new tokens

[E2 chart]

| New tokens | Total time |
| --- | --- |
| 100 | [X ms] |
| 300 | [X ms] |

### E3: GPU vs CPU

[E3 bar chart]

[E3 per-step chart]

### E4: peak GPU memory vs sequence length

[E4 chart]

## Trade-offs

[What this baseline costs and what it buys.]

## How production engines do it

[How vLLM, SGLang, TensorRT-LLM and others avoid recomputing the whole sequence.]

## What changes at scale

[Longer contexts, bigger models, many concurrent requests.]

## Next

[Step 01 preview.]

## AI-use note

[See NOTES.md.]
