from collections.abc import Callable
from pathlib import Path

import torch
from transformers import PreTrainedModel

from common.bench import measure, save_json
from common.model import load, make_prompt

RESULTS_FOLDER = Path(__file__).parent / "results"
PROMPT_TOKENS = 10
NEW_TOKENS = 50


class HfNoCacheEngine:
    def __init__(self, hf_model: PreTrainedModel) -> None:
        self.hf_model = hf_model

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        on_token: Callable[[int, int], None] | None = None,
    ) -> torch.Tensor:
        with torch.inference_mode():
            token_ids = input_ids
            for step_index in range(max_new_tokens):
                batch = token_ids.unsqueeze(0)
                logits = self.hf_model(input_ids=batch, use_cache=False).logits
                last_logits = logits[0, -1]
                next_token = torch.argmax(last_logits, dim=-1)
                token_ids = torch.cat([token_ids, next_token.view(1)])
                if on_token is not None:
                    on_token(step_index, next_token.item())
            prompt_len = input_ids.shape[0]
            return token_ids[prompt_len:]


def print_step_table(prompt_len: int, step_ms: list[float]) -> None:
    print(f"{'step':>6} {'seq len':>8} {'ms':>10}")
    for step_index, milliseconds in enumerate(step_ms):
        seq_len = prompt_len + step_index
        print(f"{step_index:>6} {seq_len:>8} {milliseconds:>10.2f}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hf_model, _, tokenizer, _ = load(device=device)
    input_ids = make_prompt(tokenizer, PROMPT_TOKENS, device)
    engine = HfNoCacheEngine(hf_model)

    result = measure(engine, input_ids, NEW_TOKENS, device)
    print_step_table(PROMPT_TOKENS, result["step_ms"])

    prompt_text = tokenizer.decode(input_ids.tolist())
    generated_text = tokenizer.decode(result["output_ids"])
    print(f"\nprompt:    {prompt_text!r}")
    print(f"generated: {generated_text!r}")

    result["prompt_text"] = prompt_text
    result["generated_text"] = generated_text
    path = save_json(result, RESULTS_FOLDER, "part_a_hf_no_cache")
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
