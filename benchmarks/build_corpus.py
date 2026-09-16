"""Rebuild 160 labelled requests independently of production generation.

Templates and expected values are constructed together from known operands;
no production parser or model is used to derive the expected answers.
"""

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent


def quote(text: str) -> str:
    """Quote human-readable Unicode independently of production code."""
    return json.dumps(text, ensure_ascii=False)


def build() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create varied requests and a novel catalogue, without sample names."""
    definitions: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []

    def define(
        function_name: str, description: str, **parameters: str,
    ) -> None:
        """Record a function with only scalar parameter types."""
        definitions.append({
            "name": function_name, "description": description,
            "parameters": {key: {"type": kind}
                           for key, kind in parameters.items()},
            "returns": {"type": "string"},
        })

    def case(
        group: str, prompt: str, function_name: str, **parameters: Any,
    ) -> None:
        """Attach a stable ID and independently known expected arguments."""
        cases.append({
            "id": f"{group}-{sum(c['category'] == group for c in cases):02d}",
            "category": group, "prompt": prompt,
            "expected": {"name": function_name, "parameters": parameters},
        })

    define("sum_values", "Add two numbers a and b.", a="number", b="number")
    define("subtract_values", "Subtract b from a; compute a minus b.",
           a="number", b="number")
    define("reverse_text", "Reverse the characters of text.", text="string")
    define("uppercase_text", "Convert text to uppercase.", text="string")
    define("lowercase_text", "Convert text to lowercase.", text="string")
    define("welcome_person", "Greet a person by their full name.",
           name="string")
    define("configure_flags",
           "Set two independent options: enabled and public.",
           enabled="boolean", public="boolean")
    define("deliver_message", "Send body from sender to recipient.",
           sender="string", recipient="string", body="string")
    define("repeat_text", "Repeat text count times.", text="string",
           count="integer")
    define("regex_replace",
           "Replace matches of pattern in source with replacement.",
           source="string", pattern="string", replacement="string")

    unicode_values = [
        "café", "東京", "naïve façade", "Olá João", "Привет", "مرحبا",
        "你好世界", "😀🚀", "e\u0301", "Straße", "Ångström", "서울",
        "Ελλάδα", "résumé", "mañana", "Zürich",
    ]
    escaped_values = [
        'say "hello"', "it's fine", "a\\b", "line1\nline2", "x\ty", "",
        "{}[],:", "quote: \" and slash: \\", " leading", "trailing ",
        "two  spaces", "42 and 99", "C:\\tmp\\file", "a\rb", "a\bb", "a\fb",
    ]
    names = [
        "Mary Jane", "Jean-Luc Picard", "Ada Lovelace", "João Silva",
        "Anne Marie", "李 明", "José García", "O'Connor", "Renée Dupont",
        "Grace Hopper", "Alan Turing", "Niels Bohr", "Marie Curie",
        "Katherine Johnson", "Sofia Costa", "Lin Chen",
    ]
    for index in range(16):
        a = (-1 if index % 2 else 1) * (index + 2.25)
        b = index * 0.5 - 3
        prompts = [f"Add {a} and {b}.", f"What is the sum of {a} and {b}?",
                   f"Calculate {a} plus {b}.", f"Sum a={a}, b={b}."]
        case("signed_decimals", prompts[index % 4], "sum_values", a=a, b=b)
        left = f"{index + 1}e{index % 5 - 2:+d}"
        right = f"-{index + 2}.5E-2"
        case("scientific", f"Add {left} and {right}.", "sum_values",
             a=float(left), b=float(right))
        case("unicode", "Reverse the characters of "
             f"{quote(unicode_values[index])}.",
             "reverse_text", text=unicode_values[index])
        case("escapes", "Reverse this JSON-encoded string: "
             + json.dumps(escaped_values[index]),
             "reverse_text", text=escaped_values[index])
        case("full_names", f"Greet {names[index]}.", "welcome_person",
             name=names[index])
        enabled = index % 2 == 0
        public = index % 4 < 2
        enabled_text = "enabled" if enabled else "not enabled"
        public_text = "public" if public else "not public"
        flag_requests = [
            "Configure the flags: it should be",
            "Set both flags so the feature is",
            "Please configure this feature to be",
            "The feature flags must make it",
        ]
        case("negated_booleans", flag_requests[index // 4]
             + f" {enabled_text} and {public_text}.",
             "configure_flags", enabled=enabled, public=public)
        sender, recipient = names[index], names[(index + 3) % 16]
        body = unicode_values[index]
        case("same_type_reordered",
             f"Send {quote(body)} to {quote(recipient)} "
             f"from {quote(sender)}.",
             "deliver_message", sender=sender, recipient=recipient, body=body)
        text = f"room {index + 40}"
        case("mixed_types", f"Repeat {json.dumps(text)} {index + 2} times.",
             "repeat_text", text=text, count=index + 2)
        case("reversed_numbers", f"Subtract b={index + 1} "
             f"from a={index + 20}.",
             "subtract_values", a=index + 20, b=index + 1)
        if index < 8:
            replacement = ["X", "#", "", "N", "ID", "_", "zero", "😀"][index]
            source = f"Room {index + 40}, floor {index + 1}"
            case("similar_descriptions",
                 "Using a regex, replace each sequence of digits in "
                 f"{quote(source)} with {quote(replacement)}.",
                 "regex_replace", source=source, pattern=r"\d+",
                 replacement=replacement)
        else:
            operation = "uppercase" if index % 2 else "lowercase"
            text = f"MiXeD {unicode_values[index]}"
            case("similar_descriptions", f"Convert {quote(text)} "
                 f"to {operation}.",
                 operation + "_text", text=text)
    return definitions, cases


def main() -> None:
    """Write deterministic fixtures; never run this during model evaluation."""
    definitions, cases = build()
    files = [("functions.json", definitions), ("cases.json", cases)]
    for name, data in files:
        (ROOT / name).write_text(
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
    print(f"Built {len(cases)} cases across 10 categories")


if __name__ == "__main__":
    main()
