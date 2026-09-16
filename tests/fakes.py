"""Deterministic token-level SDK stand-in; never import or load a real
model."""

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field, PrivateAttr


class ScriptedClient(BaseModel):
    """Prefer invalid tokens, then the next byte of a prescribed
    valid answer."""

    targets: list[bytes]
    token_bytes: dict[int, bytes] = Field(default_factory=lambda: {
        **{index: bytes([index]) for index in range(256)},
        256: b"NaN", 257: b'"}garbage', 258: b"\xff",
    })
    _target: bytes = PrivateAttr(default=b"")
    _prefix_length: int = PrivateAttr(default=0)
    _cursor: int = PrivateAttr(default=0)
    _prompt: bytes = PrivateAttr(default=b"")

    def encode(self, text: str) -> list[int]:
        """Encode byte tokens and recognize the start of each
        inference task."""
        data = text.encode("utf-8")
        if (text.startswith("<|im_start|>") or text == "TEST") and (
            not self._prompt or not data.startswith(self._prompt)
        ):
            self._prompt = data
            self._target = self.targets[self._cursor]
            self._cursor += 1
            self._prefix_length = len(data)
        return list(data)

    def logits_for_next_token(self, ids: list[int]) -> NDArray[np.float64]:
        """Make malformed tokens win unless the decoder actually masks them."""
        output = b"".join(self.token_bytes[index]
                          for index in ids[self._prefix_length:])
        assert self._target.startswith(output), (output, self._target)
        logits = np.full(260, -1000.0)
        logits[256:] = [100.0, 90.0, 80.0, 70.0]
        # NaN and other alphabetic tokens are valid inside a string: only
        # make them adversarial where the grammar must exclude them.
        if output.count(b'"') % 2:
            logits[256:] = -1000.0
        logits[self._target[len(output)]] = 50.0
        return logits
