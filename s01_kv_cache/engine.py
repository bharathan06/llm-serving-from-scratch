import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from common.model import Config


def stable_softmax(inputs: torch.Tensor, dim: int) -> torch.Tensor:
    max_values = inputs.amax(dim=dim, keepdim=True)
    shifted = inputs - max_values
    exponentials = torch.exp(shifted)
    totals = exponentials.sum(dim=dim, keepdim=True)
    return exponentials / totals


def rms_norm(hidden: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    mean_square = hidden.pow(2).mean(dim=-1, keepdim=True)
    normalized = hidden / torch.sqrt(mean_square + eps)
    return normalized * weight


def rope_tables(
    seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    pair_indices = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
    speeds = 1.0 / theta ** (pair_indices / head_dim)
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, speeds)
    angles = torch.cat([angles, angles], dim=-1)
    cos = angles.cos().to(dtype)
    sin = angles.sin().to(dtype)
    return cos, sin


def rotate_half(vectors: torch.Tensor) -> torch.Tensor:
    half = vectors.shape[-1] // 2
    first_half = vectors[..., :half]
    second_half = vectors[..., half:]
    return torch.cat([-second_half, first_half], dim=-1)


def apply_rope(vectors: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return vectors * cos + rotate_half(vectors) * sin


class KVCache:
    def __init__(self, config: Config, max_len: int, device: torch.device | str, dtype: torch.dtype) -> None:
        cache_shape = (config.num_layers, config.num_kv_heads, max_len, config.head_dim)
        self.keys = torch.zeros(cache_shape, device=device, dtype=dtype)
        self.values = torch.zeros(cache_shape, device=device, dtype=dtype)
        self.length: int = 0
        self.max_len = max_len

    def write(self, layer: int, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        num_new = keys.shape[1]
        end = self.length + num_new
        if end > self.max_len:
            raise ValueError(
                f"KV cache overflow: writing {num_new} tokens at position {self.length} "
                f"needs {end} slots, but max_len is {self.max_len}"
            )
        self.keys[layer, :, self.length:end] = keys
        self.values[layer, :, self.length:end] = values
        return self.keys[layer, :, :end], self.values[layer, :, :end]

    def advance(self, n_new: int) -> None:
        self.length += n_new

    def bytes_per_token(self) -> int:
        num_layers, num_kv_heads, _, head_dim = self.keys.shape
        return 2 * num_layers * num_kv_heads * head_dim * self.keys.element_size()

    def allocated_bytes(self) -> int:
        return self.keys.nbytes + self.values.nbytes


def attention(
    hidden: torch.Tensor,
    layer: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    weights: dict[str, torch.Tensor],
    config: Config,
    cache: KVCache,
) -> torch.Tensor:
    prefix = f"model.layers.{layer}.self_attn"
    start = cache.length
    num_new = hidden.shape[0]

    #score : q, k, v calculation. 
    queries = hidden @ weights[f"{prefix}.q_proj.weight"].T + weights[f"{prefix}.q_proj.bias"]
    keys = hidden @ weights[f"{prefix}.k_proj.weight"].T + weights[f"{prefix}.k_proj.bias"]
    values = hidden @ weights[f"{prefix}.v_proj.weight"].T + weights[f"{prefix}.v_proj.bias"]

    queries = queries.view(num_new, config.num_heads, config.head_dim).transpose(0, 1)
    keys = keys.view(num_new, config.num_kv_heads, config.head_dim).transpose(0, 1)
    values = values.view(num_new, config.num_kv_heads, config.head_dim).transpose(0, 1)

    #add the positional information to the calculated q, k values (v skipped) 
    queries = apply_rope(queries, cos, sin)
    keys = apply_rope(keys, cos, sin)

    keys, values = cache.write(layer, keys, values)
    total = start + num_new

    #grouped query attention. 
    group_size = config.num_heads // config.num_kv_heads
    keys = keys.repeat_interleave(group_size, dim=0)
    values = values.repeat_interleave(group_size, dim=0)

    #scale : divide the q.k values by sqrt(head_dim).
    attn_scores = queries @ keys.transpose(-2, -1) / math.sqrt(config.head_dim)
    all_positions = torch.ones(num_new, total, dtype=torch.bool, device=hidden.device)
    future_positions = torch.triu(all_positions, diagonal=start + 1)
    attn_scores = attn_scores.masked_fill(future_positions, float("-inf"))
    attn_weights = stable_softmax(attn_scores, dim=-1)                                  #apply softmax to each score 
    attn_output = attn_weights @ values                                                 #blend softmax result to v vectors

    attn_output = attn_output.transpose(0, 1).reshape(num_new, config.hidden_size)      #convert to same shape as (h)
    return attn_output @ weights[f"{prefix}.o_proj.weight"].T                           #output projection : add blend output to the weights.


def mlp(hidden: torch.Tensor, layer: int, weights: dict[str, torch.Tensor]) -> torch.Tensor:
    prefix = f"model.layers.{layer}.mlp"
    gate = hidden @ weights[f"{prefix}.gate_proj.weight"].T
    up = hidden @ weights[f"{prefix}.up_proj.weight"].T
    activated = F.silu(gate) * up
    return activated @ weights[f"{prefix}.down_proj.weight"].T


#transfomer logic
def decoder_layer(
    hidden: torch.Tensor,
    layer: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    weights: dict[str, torch.Tensor],
    config: Config,
    cache: KVCache,
) -> torch.Tensor:
    prefix = f"model.layers.{layer}"

    #attention block
    residual = hidden
    hidden = rms_norm(hidden, weights[f"{prefix}.input_layernorm.weight"], config.rms_norm_eps)
    hidden = attention(hidden, layer, cos, sin, weights, config, cache)         #shape : i.e input=10 tokens: [10, 896]
    hidden = residual + hidden                                                  #update the global (x) with new values

    #mlp block
    residual = hidden
    hidden = rms_norm(hidden, weights[f"{prefix}.post_attention_layernorm.weight"], config.rms_norm_eps)
    hidden = mlp(hidden, layer, weights)
    hidden = residual + hidden
    return hidden


def forward(
    token_ids: torch.Tensor,
    weights: dict[str, torch.Tensor],
    config: Config,
    cache: KVCache,
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    last_only: bool = True,
) -> torch.Tensor:
    embedding = weights["model.embed_tokens.weight"]        #embedding = reference to embedding table : shape [151936, 896]
    hidden = embedding[token_ids]                           #hidden = picks out only the token_ids from table i.e 10 tokens: shape [10, 896]

    start = cache.length
    num_new = token_ids.shape[0]
    cos = cos_all[start:start + num_new]
    sin = sin_all[start:start + num_new]

    #for each layer run the attention + mlp logic
    for layer in range(config.num_layers):
        hidden = decoder_layer(hidden, layer, cos, sin, weights, config, cache)

    cache.advance(num_new)

    #final normalization, LM head, logic return step
    hidden = rms_norm(hidden, weights["model.norm.weight"], config.rms_norm_eps)
    if last_only:
        hidden = hidden[-1]
    logits = hidden @ embedding.T
    return logits


class Step01Engine:
    def __init__(self, weights: dict[str, torch.Tensor], config: Config) -> None:
        self.weights = weights
        self.config = config
        self.last_cache: KVCache | None = None

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        on_token: Callable[[int, int], None] | None = None,
    ) -> torch.Tensor:
        with torch.inference_mode():
            self.last_cache = None
            prompt_len = input_ids.shape[0]
            max_len = prompt_len + max_new_tokens
            dtype = self.weights["model.embed_tokens.weight"].dtype
            cache = KVCache(self.config, max_len, input_ids.device, dtype)
            cos_all, sin_all = rope_tables(max_len, self.config.head_dim, self.config.rope_theta, input_ids.device, dtype)

            logits = forward(input_ids, self.weights, self.config, cache, cos_all, sin_all, last_only=True)
            new_tokens = []
            for step_index in range(max_new_tokens):
                next_token = torch.argmax(logits, dim=-1)                                   #greedy decoding
                new_tokens.append(next_token)
                if on_token is not None:
                    on_token(step_index, next_token.item())
                if step_index < max_new_tokens - 1:
                    logits = forward(next_token.view(1), self.weights, self.config, cache, cos_all, sin_all, last_only=True)
            self.last_cache = cache
            return torch.stack(new_tokens)
