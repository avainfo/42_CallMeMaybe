"""Minimal LLM client built only on top of the public llm_sdk API."""

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]


class LLMClient:
    """Small wrapper around the provided Small_LLM_Model SDK."""

    def __init__(self) -> None:
        """Load the SDK model."""
        self._model: Any = Small_LLM_Model()
        self._vocabulary: dict[str, Any] | None = None

    def encode(self, text: str) -> list[int]:
        """Encode text into a flat list of token ids.

        Args:
            text: Text to encode.

        Returns:
            Flat list of token ids expected by the SDK.
        """
        raw_input_ids = self._model.encode(text)
        return self._normalize_input_ids(raw_input_ids)

    def get_logits(self, input_ids: list[int]) -> NDArray[np.float64]:
        """Get logits from input ids as a NumPy array.

        Args:
            input_ids: Flat list of token ids.

        Returns:
            Logits converted to a NumPy array.
        """
        logits = self._model.get_logits_from_input_ids(input_ids)
        return self._to_numpy(logits)

    def best_token_id(self, logits: NDArray[np.float64]) -> int:
        """Return the highest-scoring next token id.

        Args:
            logits: Raw logits as a NumPy array.

        Returns:
            Best next token id.
        """
        next_token_logits = self._last_token_logits(logits)
        return int(np.argmax(next_token_logits))

    def decode_token(self, token_id: int) -> str:
        """Decode one token id into text.

        Args:
            token_id: Token id to decode.

        Returns:
            Decoded token text.
        """
        if hasattr(self._model, "decode"):
            decoded = self._model.decode([token_id])
            if isinstance(decoded, str):
                return decoded

        return self._decode_token_from_vocabulary(token_id)

    def generate_greedy(self, prompt: str, max_tokens: int) -> str:
        """Generate text by always selecting the highest-scoring token.

        Args:
            prompt: Prompt to send to the model.
            max_tokens: Maximum number of generated tokens.

        Returns:
            Generated text.
        """
        current_text = prompt
        generated = ""

        for _ in range(max_tokens):
            input_ids = self.encode(current_text)
            logits = self.get_logits(input_ids)
            token_id = self.best_token_id(logits)
            token_text = self.decode_token(token_id)

            generated += token_text
            current_text += token_text

        return generated

    def smoke_test(self, prompt: str) -> None:
        """Print a minimal encode/logits/decode test.

        Args:
            prompt: Prompt used for the test.
        """
        input_ids = self.encode(prompt)
        logits = self.get_logits(input_ids)
        token_id = self.best_token_id(logits)
        token_text = self.decode_token(token_id)

        print("Prompt:", prompt)
        print("Input ids:", input_ids)
        print("Logits shape:", logits.shape)
        print("Best token id:", token_id)
        print("Best token text:", repr(token_text))

        generated = self.generate_greedy(prompt, max_tokens=10)
        print("Generated:", repr(generated))

    def _normalize_input_ids(self, raw_input_ids: object) -> list[int]:
        """Normalize SDK encode output into a flat list of token ids.

        Args:
            raw_input_ids: Raw value returned by the SDK encode method.

        Returns:
            Flat list of token ids.

        Raises:
            RuntimeError: If the format cannot be normalized.
        """
        value = raw_input_ids

        if hasattr(value, "tolist"):
            value = value.tolist()

        if isinstance(value, dict):
            input_ids = value.get("input_ids")
            if input_ids is None:
                raise RuntimeError("Encoded value does not contain input_ids")
            return self._normalize_input_ids(input_ids)

        if isinstance(value, tuple):
            value = list(value)

        if isinstance(value, list):
            if len(value) == 1 and isinstance(value[0], list):
                return self._normalize_input_ids(value[0])

            result: list[int] = []

            for item in value:
                if hasattr(item, "item"):
                    item = item.item()

                if isinstance(item, bool):
                    raise RuntimeError("Boolean token id is invalid")

                if isinstance(item, np.integer):
                    result.append(int(item))
                    continue

                if isinstance(item, int):
                    result.append(item)
                    continue

                raise RuntimeError(
                    f"Invalid token id {item!r} of type {type(item).__name__}"
                )

            return result

        valueType = type(value).__name__
        raise RuntimeError(f"Unsupported encoded value type: {valueType}")

    def _to_numpy(self, value: object) -> NDArray[np.float64]:
        """Convert SDK tensor-like values to a NumPy array.

        Args:
            value: Tensor-like value returned by the SDK.

        Returns:
            NumPy representation.
        """
        if hasattr(value, "tolist"):
            return np.asarray(value.tolist(), dtype=np.float64)

        return np.asarray(value, dtype=np.float64)

    def _last_token_logits(
        self,
        logits: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Extract logits for the next token.

        Args:
            logits: Logits array.

        Returns:
            One-dimensional logits array for the next token.

        Raises:
            RuntimeError: If the logits shape is unsupported.
        """
        if logits.ndim == 3:
            return logits[0, -1, :]

        if logits.ndim == 2:
            return logits[-1, :]

        if logits.ndim == 1:
            return logits

        raise RuntimeError(f"Unexpected logits shape: {logits.shape}")

    def _decode_token_from_vocabulary(self, token_id: int) -> str:
        """Decode a token using the SDK vocabulary JSON.

        Args:
            token_id: Token id to decode.

        Returns:
            Token string if found, otherwise an empty string.
        """
        vocabulary = self._load_vocabulary()

        token_by_id = vocabulary.get(str(token_id))
        if isinstance(token_by_id, str):
            return token_by_id

        for token, value in vocabulary.items():
            if value == token_id:
                return token

        return ""

    def _load_vocabulary(self) -> dict[str, Any]:
        """Load the vocabulary JSON exposed by the SDK.

        Returns:
            Vocabulary dictionary.
        """
        if self._vocabulary is not None:
            return self._vocabulary

        path = Path(self._model.get_path_to_vocabulary_json())
        with path.open("r", encoding="utf-8") as file:
            raw_vocabulary = json.load(file)

        if not isinstance(raw_vocabulary, dict):
            raise RuntimeError("SDK vocabulary must be a JSON object")

        self._vocabulary = raw_vocabulary
        return raw_vocabulary

    def log_probability_of_continuation(
        self,
        prompt: str,
        continuation: str,
    ) -> float:
        """Score how likely a continuation is after a prompt.

        Args:
            prompt: Context already given to the model.
            continuation: Candidate text to score.

        Returns:
            Average log probability of the continuation.
        """
        current_ids = self.encode(prompt)
        continuation_ids = self.encode(continuation)

        if not continuation_ids:
            return float("-inf")

        score = 0.0

        for token_id in continuation_ids:
            logits = self.get_logits(current_ids)
            next_token_logits = self._last_token_logits(logits)

            if token_id >= len(next_token_logits):
                return float("-inf")

            log_probs = self._log_softmax(next_token_logits)
            score += float(log_probs[token_id])
            current_ids.append(token_id)

        return score / len(continuation_ids)

    def _log_softmax(
        self,
        logits: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute log softmax with NumPy.

        Args:
            logits: Raw logits for the next token.

        Returns:
            Log probabilities.
        """
        max_logit = float(np.max(logits))
        shifted = logits - max_logit
        log_sum = float(np.log(np.sum(np.exp(shifted))))
        return shifted - log_sum
