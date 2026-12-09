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


def causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    all_positions = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)
    return torch.triu(all_positions, diagonal=1)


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


def attention(
    hidden: torch.Tensor,
    layer: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    weights: dict[str, torch.Tensor],
    config: Config,
) -> torch.Tensor:
    prefix = f"model.layers.{layer}.self_attn"
    seq_len = hidden.shape[0]

    #score : q, k, v calculation. 
    queries = hidden @ weights[f"{prefix}.q_proj.weight"].T + weights[f"{prefix}.q_proj.bias"]
    keys = hidden @ weights[f"{prefix}.k_proj.weight"].T + weights[f"{prefix}.k_proj.bias"]
    values = hidden @ weights[f"{prefix}.v_proj.weight"].T + weights[f"{prefix}.v_proj.bias"]

    queries = queries.view(seq_len, config.num_heads, config.head_dim).transpose(0, 1)
    keys = keys.view(seq_len, config.num_kv_heads, config.head_dim).transpose(0, 1)
    values = values.view(seq_len, config.num_kv_heads, config.head_dim).transpose(0, 1)

    #add the positional information to the calculated q, k values (v skipped) 
    queries = apply_rope(queries, cos, sin)
    keys = apply_rope(keys, cos, sin)

    #grouped query attention. 
    group_size = config.num_heads // config.num_kv_heads
    keys = keys.repeat_interleave(group_size, dim=0)
    values = values.repeat_interleave(group_size, dim=0)

    #this is around the place where you would need a k, v cache

    #scale : divide the q.k values by sqrt(head_dim).
    attn_scores = queries @ keys.transpose(-2, -1) / math.sqrt(config.head_dim)
    future_positions = causal_mask(seq_len, hidden.device)                              #masks the future positions with -infinity
    attn_scores = attn_scores.masked_fill(future_positions, float("-inf"))
    attn_weights = stable_softmax(attn_scores, dim=-1)                                  #apply softmax to each score 
    attn_output = attn_weights @ values                                                 #blend softmax result to v vectors

    attn_output = attn_output.transpose(0, 1).reshape(seq_len, config.hidden_size)      #convert to same shape as (h)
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
) -> torch.Tensor:
    prefix = f"model.layers.{layer}"

    #attention block
    residual = hidden
    hidden = rms_norm(hidden, weights[f"{prefix}.input_layernorm.weight"], config.rms_norm_eps)
    hidden = attention(hidden, layer, cos, sin, weights, config)                #shape : i.e input=10 tokens: [10, 896]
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
    last_only: bool = False,
) -> torch.Tensor:
    embedding = weights["model.embed_tokens.weight"]        #embedding = reference to embedding table : shape [151936, 896]
    hidden = embedding[token_ids]                           #hidden = picks out only the token_ids from table i.e 10 tokens: shape [10, 896]

    seq_len = token_ids.shape[0]
    cos, sin = rope_tables(seq_len, config.head_dim, config.rope_theta, token_ids.device, hidden.dtype)

    #for each layer run the attention + mlp logic
    for layer in range(config.num_layers):
        hidden = decoder_layer(hidden, layer, cos, sin, weights, config)                    

    #final normalization, LM head, logic return step
    hidden = rms_norm(hidden, weights["model.norm.weight"], config.rms_norm_eps)
    if last_only:
        hidden = hidden[-1]
    logits = hidden @ embedding.T
    return logits


class Step00Engine:
    def __init__(self, weights: dict[str, torch.Tensor], config: Config) -> None:
        self.weights = weights
        self.config = config

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        on_token: Callable[[int, int], None] | None = None,
    ) -> torch.Tensor:
        with torch.inference_mode():
            token_ids = input_ids
            for step_index in range(max_new_tokens):
                logits = forward(token_ids, self.weights, self.config, last_only=True)
                next_token = torch.argmax(logits, dim=-1)                                   #greedy decoding
                token_ids = torch.cat([token_ids, next_token.view(1)])
                if on_token is not None:
                    on_token(step_index, next_token.item())
            prompt_len = input_ids.shape[0]
            return token_ids[prompt_len:]                                                   #holds the prompt + new tokens, end loop. 
