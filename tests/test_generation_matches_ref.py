import pytest
import torch

from common.model import load, make_prompt
from s00_baseline.engine import Step00Engine
from s01_kv_cache.engine import Step01Engine

ENGINES = [Step00Engine, Step01Engine]
PROMPT_LENGTHS = [8, 60, 300]
GREEDY_TOKENS = 32


@pytest.fixture(scope="module")
def model() -> tuple:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hf_model, weights, tokenizer, config = load(device=device)
    return hf_model, weights, tokenizer, config, device


@pytest.mark.parametrize("prompt_len", PROMPT_LENGTHS)
@pytest.mark.parametrize("engine_class", ENGINES, ids=lambda engine_class: engine_class.__name__)
def test_generation_matches_hf(model, engine_class: type, prompt_len: int) -> None:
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
    mine = engine_class(weights, config).generate(token_ids, GREEDY_TOKENS).tolist()
    if len(hf_tokens) < GREEDY_TOKENS:
        print(f"\nHF stopped at EOS after {len(hf_tokens)} tokens; comparing that prefix")
    assert len(hf_tokens) > 0
    assert mine[: len(hf_tokens)] == hf_tokens
