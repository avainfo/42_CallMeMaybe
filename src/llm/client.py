"""Thin project wrapper around the provided LLM SDK."""

from typing import Any

import numpy as np

from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]


class LLMClient:
    """Expose token and continuation-scoring helpers."""

    def __init__(self) -> None:
        self._model = Small_LLM_Model(device="cpu")

    def encode(self, text: str) -> list[int]:
        """Encode text and return a flat list of token ids."""
        encoded: Any = self._model.encode(text)
        token_rows: list[list[int]] = encoded.tolist()
        if not token_rows:
            return []
        return token_rows[0]

    def decode(self, token_ids: list[int]) -> str:
        """Decode token ids using the SDK tokenizer."""
        return str(self._model.decode(token_ids))

    def logits_for_next_token(self, input_ids: list[int]) -> np.ndarray:
        """Return next-token logits as a numpy array."""
        return np.asarray(
            self._model.get_logits_from_input_ids(input_ids),
            dtype=np.float64,
        )

    def best_token(self, input_ids: list[int]) -> int:
        """Return the id of the highest-logit next token."""
        logits = self.logits_for_next_token(input_ids)
        return int(np.argmax(logits))

    def score_continuation(self, prompt: str, continuation: str) -> float:
        """Score a continuation with mean next-token log probabilities."""
        context_ids = self.encode(prompt)
        continuation_ids = self.encode(continuation)
        if not continuation_ids:
            raise RuntimeError("Cannot score an empty continuation")

        log_probabilities: list[float] = []
        for token_id in continuation_ids:
            logits = self.logits_for_next_token(context_ids)
            shifted_logits = logits - np.max(logits)
            log_probs = shifted_logits - np.log(np.sum(np.exp(shifted_logits)))
            log_probabilities.append(float(log_probs[token_id]))
            context_ids.append(token_id)
        return float(np.mean(log_probabilities))
