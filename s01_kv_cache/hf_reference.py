from collections.abc import Callable

import torch
from transformers import PreTrainedModel


class HfCacheEngine:
    def __init__(self, hf_model: PreTrainedModel) -> None:
        self.hf_model = hf_model

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        on_token: Callable[[int, int], None] | None = None,
    ) -> torch.Tensor:
        with torch.inference_mode():
            batch = input_ids.unsqueeze(0)
            output = self.hf_model(input_ids=batch, use_cache=True)
            past_key_values = output.past_key_values
            last_logits = output.logits[0, -1]
            new_tokens = []
            for step_index in range(max_new_tokens):
                next_token = torch.argmax(last_logits, dim=-1)
                new_tokens.append(next_token)
                if on_token is not None:
                    on_token(step_index, next_token.item())
                if step_index < max_new_tokens - 1:
                    output = self.hf_model(
                        input_ids=next_token.view(1, 1),
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    past_key_values = output.past_key_values
                    last_logits = output.logits[0, -1]
            return torch.stack(new_tokens)
