import pytest
import torch
import torch.nn.functional as F

from common.model import Config, load, make_prompt
from s00_baseline.engine import (
    Step00Engine,
    apply_rope,
    attention,
    decoder_layer,
    forward,
    rms_norm,
    rope_tables,
    stable_softmax,
)

PROMPT_LENGTHS = [8, 60, 300]
GREEDY_TOKENS = 32
LOGITS_TOLERANCE = 1e-4
HIDDEN_ABSOLUTE_TOLERANCE = 1e-3
HIDDEN_RELATIVE_TOLERANCE = 1e-4
ROPE_TABLE_LENGTH = 16
SEED = 0


@pytest.fixture(scope="module")
def model() -> tuple:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hf_model, weights, tokenizer, config = load(device=device)
    return hf_model, weights, tokenizer, config, device


def test_stable_softmax_matches_torch() -> None:
    inputs = torch.tensor([
        [1.0, 2.0, 3.0],
        [1000.0, 1000.0, 999.0],
        [-1000.0, 0.0, 1000.0],
    ])
    naive_exponentials = torch.exp(inputs)
    naive = naive_exponentials / naive_exponentials.sum(dim=-1, keepdim=True)
    assert torch.isnan(naive).any()

    for dim in [0, -1]:
        mine = stable_softmax(inputs, dim=dim)
        expected = torch.softmax(inputs, dim=dim)
        assert not torch.isnan(mine).any()
        assert torch.allclose(mine, expected)


def test_rope_preserves_length(model) -> None:
    _, _, _, config, _ = model
    generator = torch.Generator().manual_seed(SEED)
    vectors = torch.randn(config.num_heads, ROPE_TABLE_LENGTH, config.head_dim, generator=generator)
    cos, sin = rope_tables(ROPE_TABLE_LENGTH, config.head_dim, config.rope_theta, "cpu", torch.float32)
    rotated = apply_rope(vectors, cos, sin)
    assert torch.allclose(rotated.norm(dim=-1), vectors.norm(dim=-1), atol=1e-4, rtol=1e-5)


def rope_score(
    query: torch.Tensor,
    key: torch.Tensor,
    query_position: int,
    key_position: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    rotated_query = apply_rope(query, cos[query_position], sin[query_position])
    rotated_key = apply_rope(key, cos[key_position], sin[key_position])
    return torch.dot(rotated_query, rotated_key)


def test_rope_score_depends_only_on_position_difference(model) -> None:
    _, _, _, config, _ = model
    generator = torch.Generator().manual_seed(SEED)
    query = torch.randn(config.head_dim, generator=generator)
    key = torch.randn(config.head_dim, generator=generator)
    cos, sin = rope_tables(ROPE_TABLE_LENGTH, config.head_dim, config.rope_theta, "cpu", torch.float32)
    near_score = rope_score(query, key, 5, 3, cos, sin)
    far_score = rope_score(query, key, 12, 10, cos, sin)
    other_offset_score = rope_score(query, key, 12, 3, cos, sin)
    assert torch.allclose(near_score, far_score, atol=1e-4)
    assert not torch.allclose(near_score, other_offset_score, atol=1e-4)


def sdpa_attention(
    hidden: torch.Tensor,
    layer: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    weights: dict[str, torch.Tensor],
    config: Config,
) -> torch.Tensor:
    prefix = f"model.layers.{layer}.self_attn"
    seq_len = hidden.shape[0]
    queries = F.linear(hidden, weights[f"{prefix}.q_proj.weight"], weights[f"{prefix}.q_proj.bias"])
    keys = F.linear(hidden, weights[f"{prefix}.k_proj.weight"], weights[f"{prefix}.k_proj.bias"])
    values = F.linear(hidden, weights[f"{prefix}.v_proj.weight"], weights[f"{prefix}.v_proj.bias"])
    queries = queries.view(seq_len, config.num_heads, config.head_dim).transpose(0, 1)
    keys = keys.view(seq_len, config.num_kv_heads, config.head_dim).transpose(0, 1)
    values = values.view(seq_len, config.num_kv_heads, config.head_dim).transpose(0, 1)
    queries = apply_rope(queries, cos, sin)
    keys = apply_rope(keys, cos, sin)
    attn_output = F.scaled_dot_product_attention(queries, keys, values, is_causal=True, enable_gqa=True)
    attn_output = attn_output.transpose(0, 1).reshape(seq_len, config.hidden_size)
    return F.linear(attn_output, weights[f"{prefix}.o_proj.weight"])


@pytest.mark.parametrize("prompt_len", PROMPT_LENGTHS)
def test_attention_layer0_matches_sdpa(model, prompt_len: int) -> None:
    _, weights, tokenizer, config, device = model
    token_ids = make_prompt(tokenizer, prompt_len, device)
    with torch.inference_mode():
        hidden = weights["model.embed_tokens.weight"][token_ids]
        hidden = rms_norm(hidden, weights["model.layers.0.input_layernorm.weight"], config.rms_norm_eps)
        cos, sin = rope_tables(prompt_len, config.head_dim, config.rope_theta, token_ids.device, hidden.dtype)
        mine = attention(hidden, 0, cos, sin, weights, config)
        expected = sdpa_attention(hidden, 0, cos, sin, weights, config)
    max_difference = (mine - expected).abs().max().item()
    print(f"\nattention layer 0, {prompt_len} tokens: max abs diff {max_difference:.2e}")
    assert torch.allclose(mine, expected, atol=1e-4, rtol=1e-4)


def my_hidden_states(token_ids: torch.Tensor, weights: dict[str, torch.Tensor], config: Config) -> list[torch.Tensor]:
    hidden = weights["model.embed_tokens.weight"][token_ids]
    seq_len = token_ids.shape[0]
    cos, sin = rope_tables(seq_len, config.head_dim, config.rope_theta, token_ids.device, hidden.dtype)
    states = [hidden]
    for layer in range(config.num_layers):
        hidden = decoder_layer(hidden, layer, cos, sin, weights, config)
        states.append(hidden)
    states[-1] = rms_norm(hidden, weights["model.norm.weight"], config.rms_norm_eps)
    return states


def state_name(index: int, num_layers: int) -> str:
    if index == 0:
        return "embeddings"
    if index == num_layers:
        return f"layer {index - 1} (after final norm)"
    return f"layer {index - 1}"


@pytest.mark.parametrize("prompt_len", PROMPT_LENGTHS)
def test_hidden_states_match_hf_layer_by_layer(model, prompt_len: int) -> None:
    hf_model, weights, tokenizer, config, device = model
    token_ids = make_prompt(tokenizer, prompt_len, device)
    with torch.inference_mode():
        hf_output = hf_model(input_ids=token_ids.unsqueeze(0), use_cache=False, output_hidden_states=True)
        hf_states = [state[0] for state in hf_output.hidden_states]
        mine = my_hidden_states(token_ids, weights, config)
    assert len(mine) == len(hf_states)

    first_failure = None
    for index, (my_state, hf_state) in enumerate(zip(mine, hf_states)):
        max_difference = (my_state - hf_state).abs().max().item()
        name = state_name(index, config.num_layers)
        print(f"{prompt_len} tokens, {name}: max abs diff {max_difference:.2e}")
        matches = torch.allclose(
            my_state,
            hf_state,
            atol=HIDDEN_ABSOLUTE_TOLERANCE,
            rtol=HIDDEN_RELATIVE_TOLERANCE,
        )
        if not matches and first_failure is None:
            first_failure = f"{name} (max abs diff {max_difference:.2e})"
    assert first_failure is None, f"first hidden state that differs: {first_failure}"


@pytest.mark.parametrize("prompt_len", PROMPT_LENGTHS)
def test_logits_match_hf(model, prompt_len: int) -> None:
    hf_model, weights, tokenizer, config, device = model
    token_ids = make_prompt(tokenizer, prompt_len, device)
    with torch.inference_mode():
        expected = hf_model(input_ids=token_ids.unsqueeze(0), use_cache=False).logits[0]
        mine = forward(token_ids, weights, config, last_only=False)
    assert mine.shape == (prompt_len, config.vocab_size)
    max_difference = (mine - expected).abs().max().item()
    print(f"\nlogits, {prompt_len} tokens: max abs diff {max_difference:.2e}")
    assert torch.allclose(mine, expected, atol=LOGITS_TOLERANCE, rtol=LOGITS_TOLERANCE)

    last_only = forward(token_ids, weights, config, last_only=True)
    assert last_only.shape == (config.vocab_size,)
    assert torch.allclose(last_only, mine[-1], atol=LOGITS_TOLERANCE, rtol=LOGITS_TOLERANCE)


@pytest.mark.parametrize("prompt_len", PROMPT_LENGTHS)
def test_greedy_tokens_match_hf(model, prompt_len: int) -> None:
    hf_model, weights, tokenizer, config, device = model
    token_ids = make_prompt(tokenizer, prompt_len, device)
    batch = token_ids.unsqueeze(0)
    with torch.inference_mode():
        hf_sequence = hf_model.generate(
            input_ids=batch,
            attention_mask=torch.ones_like(batch),
            max_new_tokens=GREEDY_TOKENS,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=False,
        )
    hf_tokens = hf_sequence[0, prompt_len:].tolist()
    mine = Step00Engine(weights, config).generate(token_ids, GREEDY_TOKENS).tolist()
    if len(hf_tokens) < GREEDY_TOKENS:
        print(f"\nHF stopped at EOS after {len(hf_tokens)} tokens; comparing that prefix")
    assert len(hf_tokens) > 0
    assert mine[: len(hf_tokens)] == hf_tokens
