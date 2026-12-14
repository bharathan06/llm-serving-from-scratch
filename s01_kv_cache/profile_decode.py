import torch

from common.model import Config, load, make_prompt
from s01_kv_cache.engine import KVCache, forward, rope_tables

DEVICE = "cuda"
PROMPT_TOKENS = 128
DECODE_STEPS = 20


def prefill_and_decode(
    input_ids: torch.Tensor,
    weights: dict[str, torch.Tensor],
    config: Config,
    use_nvtx: bool,
) -> None:
    max_len = PROMPT_TOKENS + DECODE_STEPS
    dtype = weights["model.embed_tokens.weight"].dtype
    cache = KVCache(config, max_len, DEVICE, dtype)
    cos_all, sin_all = rope_tables(max_len, config.head_dim, config.rope_theta, input_ids.device, dtype)

    if use_nvtx:
        torch.cuda.nvtx.range_push("prefill")
    logits = forward(input_ids, weights, config, cache, cos_all, sin_all)
    next_token = torch.argmax(logits, dim=-1)
    next_token.item()
    if use_nvtx:
        torch.cuda.nvtx.range_pop()

    for _ in range(DECODE_STEPS):
        if use_nvtx:
            torch.cuda.nvtx.range_push("decode_step")
        logits = forward(next_token.view(1), weights, config, cache, cos_all, sin_all)
        next_token = torch.argmax(logits, dim=-1)
        next_token.item()
        if use_nvtx:
            torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()


def main() -> None:
    _, weights, tokenizer, config = load(device=DEVICE)
    input_ids = make_prompt(tokenizer, PROMPT_TOKENS, DEVICE)
    with torch.inference_mode():
        prefill_and_decode(input_ids, weights, config, use_nvtx=False)
        prefill_and_decode(input_ids, weights, config, use_nvtx=True)


if __name__ == "__main__":
    main()
