import pytest
import torch

from common.model import load, make_prompt
from s00_baseline.engine import Step00Engine
from s00_baseline.engine import forward as step00_forward
from s01_kv_cache.engine import KVCache, Step01Engine, apply_rope, forward, rms_norm, rope_tables

PROMPT_LENGTHS = [8, 60, 300]
GREEDY_TOKENS = 32
LOGITS_TOLERANCE = 1e-4
KV_TOLERANCE = 1e-4
DECODE_STEPS = 16
CACHE_CHECK_PROMPT_TOKENS = 60
CACHE_CHECK_DECODE_STEPS = 5
CACHE_LENGTH_NEW_TOKENS = [1, GREEDY_TOKENS]
CACHE_OVERFLOW_MAX_LEN = 4
QWEN_FP32_KV_BYTES_PER_TOKEN = 24576
FLOAT32_BYTES = 4


@pytest.fixture(scope="module")
def model() -> tuple:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hf_model, weights, tokenizer, config = load(device=device)
    return hf_model, weights, tokenizer, config, device


@pytest.mark.parametrize("prompt_len", PROMPT_LENGTHS)
def test_prefill_logits_match_step00(model, prompt_len: int) -> None:
    _, weights, tokenizer, config, device = model
    token_ids = make_prompt(tokenizer, prompt_len, device)
    with torch.inference_mode():
        cache = KVCache(config, prompt_len, device, torch.float32)
        cos_all, sin_all = rope_tables(prompt_len, config.head_dim, config.rope_theta, device, torch.float32)
        mine = forward(token_ids, weights, config, cache, cos_all, sin_all, last_only=True)
        expected = step00_forward(token_ids, weights, config, last_only=True)
    max_difference = (mine - expected).abs().max().item()
    print(f"\nprefill logits, {prompt_len} tokens: max abs diff {max_difference:.2e}")
    assert mine.shape == (config.vocab_size,)
    assert cache.length == prompt_len
    assert torch.allclose(mine, expected, atol=LOGITS_TOLERANCE, rtol=LOGITS_TOLERANCE)


@pytest.mark.parametrize("prompt_len", PROMPT_LENGTHS)
def test_decode_logits_match_full_recompute(model, prompt_len: int) -> None:
    _, weights, tokenizer, config, device = model
    token_ids = make_prompt(tokenizer, prompt_len, device)
    max_len = prompt_len + DECODE_STEPS
    step_differences = []
    with torch.inference_mode():
        cache = KVCache(config, max_len, device, torch.float32)
        cos_all, sin_all = rope_tables(max_len, config.head_dim, config.rope_theta, device, torch.float32)
        logits = forward(token_ids, weights, config, cache, cos_all, sin_all, last_only=True)
        sequence = token_ids
        for step_index in range(DECODE_STEPS):
            next_token = torch.argmax(logits, dim=-1).view(1)
            sequence = torch.cat([sequence, next_token])
            logits = forward(next_token, weights, config, cache, cos_all, sin_all, last_only=True)
            expected = step00_forward(sequence, weights, config, last_only=True)
            step_difference = (logits - expected).abs().max().item()
            step_differences.append(step_difference)
            matches = torch.allclose(logits, expected, atol=LOGITS_TOLERANCE, rtol=LOGITS_TOLERANCE)
            assert matches, f"decode step {step_index}: max abs diff {step_difference:.2e}"
    print(f"\ndecode logits, {prompt_len}-token prompt: max abs diff {max(step_differences):.2e}")
    assert cache.length == prompt_len + DECODE_STEPS


@pytest.mark.parametrize("prompt_len", PROMPT_LENGTHS)
def test_tokens_match_step00(model, prompt_len: int) -> None:
    _, weights, tokenizer, config, device = model
    token_ids = make_prompt(tokenizer, prompt_len, device)
    mine = Step01Engine(weights, config).generate(token_ids, GREEDY_TOKENS).tolist()
    expected = Step00Engine(weights, config).generate(token_ids, GREEDY_TOKENS).tolist()
    assert len(mine) == GREEDY_TOKENS
    assert mine == expected


def test_cached_keys_match_recomputed_keys(model) -> None:
    _, weights, tokenizer, config, device = model
    token_ids = make_prompt(tokenizer, CACHE_CHECK_PROMPT_TOKENS, device)
    engine = Step01Engine(weights, config)
    generated = engine.generate(token_ids, CACHE_CHECK_DECODE_STEPS + 1)
    cache = engine.last_cache
    fed_ids = torch.cat([token_ids, generated[:CACHE_CHECK_DECODE_STEPS]])
    num_fed = fed_ids.shape[0]
    assert cache.length == num_fed

    prefix = "model.layers.0.self_attn"
    with torch.inference_mode():
        hidden = weights["model.embed_tokens.weight"][fed_ids]
        hidden = rms_norm(hidden, weights["model.layers.0.input_layernorm.weight"], config.rms_norm_eps)
        keys = hidden @ weights[f"{prefix}.k_proj.weight"].T + weights[f"{prefix}.k_proj.bias"]
        values = hidden @ weights[f"{prefix}.v_proj.weight"].T + weights[f"{prefix}.v_proj.bias"]
        keys = keys.view(num_fed, config.num_kv_heads, config.head_dim).transpose(0, 1)
        values = values.view(num_fed, config.num_kv_heads, config.head_dim).transpose(0, 1)
        cos, sin = rope_tables(num_fed, config.head_dim, config.rope_theta, device, torch.float32)
        keys = apply_rope(keys, cos, sin)

    cached_keys = cache.keys[0, :, : cache.length]
    cached_values = cache.values[0, :, : cache.length]
    key_difference = (cached_keys - keys).abs().max().item()
    value_difference = (cached_values - values).abs().max().item()
    print(f"\nlayer 0 cache: keys max abs diff {key_difference:.2e}, values max abs diff {value_difference:.2e}")
    assert torch.allclose(cached_keys, keys, atol=KV_TOLERANCE, rtol=KV_TOLERANCE)
    assert torch.allclose(cached_values, values, atol=KV_TOLERANCE, rtol=KV_TOLERANCE)


@pytest.mark.parametrize("new_tokens", CACHE_LENGTH_NEW_TOKENS)
@pytest.mark.parametrize("prompt_len", PROMPT_LENGTHS)
def test_cache_length_after_generate(model, prompt_len: int, new_tokens: int) -> None:
    _, weights, tokenizer, config, device = model
    token_ids = make_prompt(tokenizer, prompt_len, device)
    engine = Step01Engine(weights, config)
    generated = engine.generate(token_ids, new_tokens)
    assert generated.shape == (new_tokens,)
    assert generated.dtype == torch.long
    assert engine.last_cache.length == prompt_len + new_tokens - 1


def test_cache_overflow_raises(model) -> None:
    _, _, _, config, _ = model
    cache = KVCache(config, CACHE_OVERFLOW_MAX_LEN, "cpu", torch.float32)
    fits = torch.zeros(config.num_kv_heads, CACHE_OVERFLOW_MAX_LEN, config.head_dim)
    cache.write(0, fits, fits)
    cache.advance(CACHE_OVERFLOW_MAX_LEN)
    one_more = torch.zeros(config.num_kv_heads, 1, config.head_dim)
    with pytest.raises(ValueError):
        cache.write(0, one_more, one_more)

    fresh_cache = KVCache(config, CACHE_OVERFLOW_MAX_LEN, "cpu", torch.float32)
    too_many = torch.zeros(config.num_kv_heads, CACHE_OVERFLOW_MAX_LEN + 1, config.head_dim)
    with pytest.raises(ValueError):
        fresh_cache.write(0, too_many, too_many)


def test_kv_bytes_per_token(model) -> None:
    _, _, _, config, _ = model
    cache = KVCache(config, 1, "cpu", torch.float32)
    from_config = 2 * config.num_layers * config.num_kv_heads * config.head_dim * FLOAT32_BYTES
    assert cache.bytes_per_token() == from_config
    assert cache.bytes_per_token() == QWEN_FP32_KV_BYTES_PER_TOKEN


def test_kv_cache_has_kv_heads_not_query_heads(model) -> None:
    _, _, _, config, _ = model
    max_len = 8
    cache = KVCache(config, max_len, "cpu", torch.float32)
    expected_shape = (config.num_layers, config.num_kv_heads, max_len, config.head_dim)
    assert cache.keys.shape == expected_shape
    assert cache.values.shape == expected_shape
    assert cache.keys.shape[1] == config.num_kv_heads
    assert cache.keys.shape[1] < config.num_heads
    assert cache.allocated_bytes() == max_len * cache.bytes_per_token()
