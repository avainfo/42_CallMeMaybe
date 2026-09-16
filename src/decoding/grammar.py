"""Prefix recognition for schema-ordered JSON objects and finite choices.

A token can contain punctuation, several fields, or only part of UTF-8.
Every byte must extend a valid prefix. No natural-language parsing lives here.
"""

import codecs
import json

from pydantic import BaseModel, ConfigDict

from src.io_utils import MAX_NUMBER_CHARS, parse_number, schema_string
from src.models import FunctionDefinition, ScalarType

HEX = b"0123456789abcdefABCDEF"
NUMBER_TRANSITIONS = {
    "start": {"-": "sign", "0": "zero", "digit": "int"},
    "sign": {"0": "zero", "digit": "int"},
    "zero": {".": "dot", "e": "exp", "E": "exp"},
    "int": {"0": "int", "digit": "int", ".": "dot",
            "e": "exp", "E": "exp"},
    "dot": {"0": "frac", "digit": "frac"},
    "frac": {"0": "frac", "digit": "frac", "e": "exp", "E": "exp"},
    "exp": {"+": "esign", "-": "esign", "0": "edigit", "digit": "edigit"},
    "esign": {"0": "edigit", "digit": "edigit"},
    "edigit": {"0": "edigit", "digit": "edigit"},
}


def string_end(data: bytes, start: int) -> int | None:
    """Recognize JSON strings, including split UTF-8 and surrogate pairs."""
    if data[start] != 34:
        raise ValueError("Expected a JSON string")
    # Validate all raw bytes, but permit a token ending inside a UTF-8 scalar.
    codecs.utf_8_decode(data[start:], "strict", False)
    index = start + 1
    while index < len(data):
        char = data[index]
        if char == 34:
            text = json.loads(data[start:index + 1])
            text.encode("utf-8", errors="strict")
            return index + 1
        if char < 32:
            raise ValueError("Unescaped control character")
        if char != 92:
            index += 1
            continue
        index += 1
        if index == len(data):
            return None
        if data[index] in b'"\\/bfnrt':
            index += 1
            continue
        if data[index] != ord("u"):
            raise ValueError("Invalid JSON escape")
        digits = data[index + 1:index + 5]
        if any(digit not in HEX for digit in digits):
            raise ValueError("Invalid Unicode escape")
        if len(digits) >= 2 and 0xDC <= int(digits[:2], 16) <= 0xDF:
            raise ValueError("Unpaired low surrogate prefix")
        if len(digits) < 4:
            return None
        code = int(digits, 16)
        index += 5
        if 0xDC00 <= code <= 0xDFFF:
            raise ValueError("Unpaired low surrogate")
        if 0xD800 <= code <= 0xDBFF:
            tail = data[index:index + 6]
            if not b"\\u".startswith(tail[:2]):
                raise ValueError("High surrogate requires a low surrogate")
            if len(tail) < 2:
                return None
            digits = tail[2:]
            if any(digit not in HEX for digit in digits):
                raise ValueError("Invalid low surrogate escape")
            if len(digits) < 4:
                # Disallow prefixes which cannot possibly be low surrogates.
                if not any(f"{n:04x}".startswith(digits.decode().lower())
                           for n in range(0xDC00, 0xE000)):
                    raise ValueError("Invalid low surrogate prefix")
                return None
            if not 0xDC00 <= int(digits, 16) <= 0xDFFF:
                raise ValueError("Invalid surrogate pair")
            index += 6
    return None


def number_end(data: bytes, start: int, integer: bool) -> int | None:
    """Recognize finite JSON numbers, preserving incomplete exponent states."""
    state = "start"
    index = start
    while index < len(data):
        char = chr(data[index])
        key = "digit" if "1" <= char <= "9" else char
        next_state = NUMBER_TRANSITIONS[state].get(key)
        if next_state is None or (integer and char in ".eE"):
            break
        state = next_state
        index += 1
        if index - start > MAX_NUMBER_CHARS:
            raise ValueError("Number exceeds supported size")
    if index == len(data):
        if state == "edigit":
            # More exponent digits cannot repair overflow or underflow.
            parse_number(data[start:index].decode("ascii"))
        if index - start == MAX_NUMBER_CHARS and state in {
            "sign", "dot", "exp", "esign",
        }:
            raise ValueError("No room to complete this number")
        return None
    if state not in {"zero", "int", "frac", "edigit"}:
        raise ValueError("Incomplete JSON number")
    parse_number(data[start:index].decode("ascii"))
    return index


def scalar_end(data: bytes, start: int, kind: ScalarType) -> int | None:
    """Recognize a typed scalar, returning its end or an incomplete prefix."""
    if kind == "string":
        return string_end(data, start)
    if kind in {"number", "integer"}:
        return number_end(data, start, kind == "integer")
    choices = (b"true", b"false") if kind == "boolean" else (b"null",)
    tail = data[start:]
    for choice in choices:
        if tail.startswith(choice):
            return start + len(choice)
        if choice.startswith(tail):
            return None
    raise ValueError(f"Expected {kind}")


class GrammarPart(BaseModel):
    """Represent either exact structural bytes or a schema scalar."""

    model_config = ConfigDict(frozen=True)
    literal: bytes | None = None
    kind: ScalarType = "null"


class ObjectGrammar(BaseModel):
    """Recognize an exact set of required keys in deterministic
    schema order."""

    parts: list[GrammarPart]

    @classmethod
    def from_function(cls, function: FunctionDefinition) -> "ObjectGrammar":
        """Compile punctuation and parameter types without
        function heuristics."""
        parts: list[GrammarPart] = []
        entries = function.parameters.items()
        for index, (name, definition) in enumerate(entries):
            parts.extend([
                GrammarPart(literal=b"{" if index == 0 else b","),
                GrammarPart(literal=schema_string(name).encode("ascii")),
                GrammarPart(literal=b":"),
                GrammarPart(kind=definition.type),
            ])
        if not parts:
            parts.append(GrammarPart(literal=b"{"))
        parts.append(GrammarPart(literal=b"}"))
        return cls(parts=parts)

    def inspect(self, data: bytes) -> tuple[bool, bytes]:
        """Recognize a prefix and legal whitespace between grammar parts."""
        index = 0
        for position, part in enumerate(self.parts):
            while index < len(data) and data[index] in b" \t\r\n":
                index += 1
            if part.literal is not None:
                tail = data[index:index + len(part.literal)]
                if not part.literal.startswith(tail):
                    raise ValueError("Unexpected JSON structure or key")
                if len(tail) < len(part.literal):
                    forced = part.literal[len(tail):]
                    for following in self.parts[position + 1:]:
                        if following.literal is None:
                            break
                        forced += following.literal
                    return False, forced
                index += len(part.literal)
            else:
                if index == len(data):
                    return False, b""
                end = scalar_end(data, index, part.kind)
                if end is None:
                    return False, b""
                index = end
        if data[index:].strip(b" \t\r\n"):
            raise ValueError("Trailing bytes after complete JSON")
        return True, b""


class ChoiceGrammar(BaseModel):
    """Allow exactly one JSON-encoded function name from the input
    catalogue."""

    choices: list[bytes]

    def inspect(self, data: bytes) -> tuple[bool, bytes]:
        """Restrict every token to a still-possible name,
        including prefixes."""
        data = data.lstrip(b" \t\r\n")
        for choice in self.choices:
            if data.startswith(choice) and not data[len(choice):].strip(
                b" \t\r\n",
            ):
                return True, b""
        remaining = [choice[len(data):] for choice in self.choices
                     if choice.startswith(data)]
        if not remaining:
            raise ValueError("Not a permitted function name")
        if b"" in remaining:
            return True, b""
        if len(remaining) == 1:
            return False, remaining[0]
        # Let the model choose BPE pieces even in shared name prefixes.
        # Forcing a partial word can create an unnatural token boundary.
        return False, b""
