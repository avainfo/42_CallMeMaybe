"""Validated access to the SDK's public API, with byte-exact vocabulary."""

import os
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from src.io_utils import read_json


def byte_alphabet() -> dict[str, int]:
    """Invert the reversible ByteLevel alphabet used by Qwen's BPE vocab."""
    visible = list(range(33, 127)) + list(range(161, 173))
    visible += list(range(174, 256))
    mapping = {chr(value): value for value in visible}
    missing = (value for value in range(256) if value not in visible)
    for index, value in enumerate(missing):
        mapping[chr(256 + index)] = value
    return mapping


def load_token_bytes(path: Path) -> dict[int, bytes]:
    """Read a public tokenizer JSON and exclude special/control tokens."""
    raw = read_json(path, max_bytes=32 * 1024 * 1024)
    if not isinstance(raw, dict):
        raise RuntimeError("Invalid tokenizer JSON")
    decoder = raw.get("decoder")
    if not isinstance(decoder, dict) or decoder.get("type") != "ByteLevel":
        raise RuntimeError("Only ByteLevel tokenizers are supported")
    model = raw.get("model")
    if not isinstance(model, dict) or not isinstance(model.get("vocab"), dict):
        raise RuntimeError("Tokenizer vocabulary is missing")
    excluded = {
        entry["id"]
        for entry in raw.get("added_tokens", [])
        if entry.get("special", False)
    }
    alphabet = byte_alphabet()
    result: dict[int, bytes] = {}
    for token, index in model["vocab"].items():
        if index in excluded:
            continue
        if not isinstance(index, int) or index < 0:
            raise RuntimeError("Invalid vocabulary token id")
        try:
            decoded = bytes(alphabet[char] for char in token)
        except KeyError as error:
            raise RuntimeError("Unsupported token byte alphabet") from error
        if decoded:
            result[index] = decoded
    if not result:
        raise RuntimeError("Empty tokenizer vocabulary")
    return result


class LLMClient(BaseModel):
    """Own one model instance and validate configuration before SDK loading."""

    model_config = ConfigDict(extra="forbid")
    device: str = "cpu"
    threads: int = Field(default=4, ge=1, le=64)
    max_context_tokens: int = Field(default=8192, ge=128, le=32768)
    _sdk: Any = PrivateAttr(default=None)
    _token_bytes: dict[int, bytes] = PrivateAttr(default_factory=dict)
    _calls: int = PrivateAttr(default=0)
    _processed_input_tokens: int = PrivateAttr(default=0)

    def model_post_init(self, context: Any) -> None:
        """Load Qwen once without importing or reaching into SDK internals."""
        os.environ.setdefault("OMP_NUM_THREADS", str(self.threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(self.threads))
        try:
            from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]

            self._sdk = Small_LLM_Model(device=self.device)
            path = Path(self._sdk.get_path_to_tokenizer_file())
            self._token_bytes = load_token_bytes(path)
        except Exception as error:
            raise RuntimeError(f"Unable to initialize LLM: {error}") from error

    @property
    def token_bytes(self) -> dict[int, bytes]:
        """Expose only ordinary tokens with their original,
        possibly partial bytes."""
        return self._token_bytes

    @property
    def calls(self) -> int:
        """Count model forward passes for reproducible benchmarks."""
        return self._calls

    @property
    def processed_input_tokens(self) -> int:
        """Count input tokens across successful model forward passes."""
        return self._processed_input_tokens

    def encode(self, text: str) -> list[int]:
        """Tokenize through the public SDK and validate the returned shape."""
        try:
            rows = self._sdk.encode(text).tolist()
            if len(rows) != 1 or not all(type(i) is int for i in rows[0]):
                raise ValueError("SDK returned invalid token ids")
            return list(rows[0])
        except Exception as error:
            raise RuntimeError(f"LLM tokenization failed: {error}") from error

    def logits_for_next_token(
        self,
        input_ids: list[int],
    ) -> NDArray[np.float64]:
        """Obtain a finite next-token distribution through the public SDK."""
        if len(input_ids) > self.max_context_tokens:
            raise RuntimeError("Model context exceeds 8192 tokens")
        try:
            raw = self._sdk.get_logits_from_input_ids(input_ids)
            logits = np.asarray(raw, dtype=np.float64)
            if logits.ndim != 1 or not np.all(np.isfinite(logits)):
                raise ValueError("SDK returned invalid or nonfinite logits")
            self._calls += 1
            self._processed_input_tokens += len(input_ids)
            return logits
        except Exception as error:
            raise RuntimeError(f"LLM inference failed: {error}") from error
