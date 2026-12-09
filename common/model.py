from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

PROMPT_PARAGRAPH = (
    "The library opened early on Saturday mornings, and the first visitors were usually "
    "students carrying heavy bags and cups of coffee. They walked past the long wooden "
    "tables, found a quiet corner near the windows, and spread their notes across the desk. "
    "Outside, the market was setting up: farmers unloaded crates of apples, a baker arranged "
    "warm bread on a narrow shelf, and a small band tuned their instruments for the day. "
)


@dataclass
class Config:
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    rope_theta: float
    rms_norm_eps: float


def read_rope_theta(hf_model: PreTrainedModel) -> float:
    hf_config = hf_model.config
    rope_parameters = getattr(hf_config, "rope_parameters", None)
    if rope_parameters is not None and "rope_theta" in rope_parameters:
        return float(rope_parameters["rope_theta"])
    return float(hf_config.rope_theta)


def config_from_hf(hf_model: PreTrainedModel) -> Config:
    hf_config = hf_model.config
    return Config(
        hidden_size=hf_config.hidden_size,
        num_layers=hf_config.num_hidden_layers,
        num_heads=hf_config.num_attention_heads,
        num_kv_heads=hf_config.num_key_value_heads,
        head_dim=hf_config.hidden_size // hf_config.num_attention_heads,
        intermediate_size=hf_config.intermediate_size,
        vocab_size=hf_config.vocab_size,
        rope_theta=read_rope_theta(hf_model),
        rms_norm_eps=hf_config.rms_norm_eps,
    )


def load(
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> tuple[PreTrainedModel, dict[str, torch.Tensor], PreTrainedTokenizerBase, Config]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=dtype,
        attn_implementation="eager",
    )
    hf_model = hf_model.to(device)
    hf_model.eval()
    weights = dict(hf_model.state_dict())
    config = config_from_hf(hf_model)
    return hf_model, weights, tokenizer, config


def print_weights(weights: dict[str, torch.Tensor]) -> None:
    for name, tensor in weights.items():
        shape = tuple(tensor.shape)
        print(f"{name:60s} {shape}")


#Takes number of tokens and cuts off the prompt to be used by each run. Returns the token IDs (tensor). 
def make_prompt(tokenizer: PreTrainedTokenizerBase, num_tokens: int, device: str) -> torch.Tensor:
    paragraph_ids = tokenizer(PROMPT_PARAGRAPH, add_special_tokens=False)["input_ids"]
    token_ids = []
    while len(token_ids) < num_tokens:
        token_ids.extend(paragraph_ids)
    token_ids = token_ids[:num_tokens]
    return torch.tensor(token_ids, dtype=torch.long, device=device)
