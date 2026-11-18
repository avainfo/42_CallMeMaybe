"""Terminal visualization for constrained decoding events."""

import sys


def format_trace_event(
    kind: str,
    data: bytes,
    tk_id: int | None,
) -> str:
    """Format a decoding event without losing raw token bytes."""
    if kind == "complete":
        return f"[trace] COMPLETE json={data!r}"

    token = str(tk_id) if tk_id is not None else "-"
    return f"[trace] {kind.upper():8} token={token} bytes={data!r}"


def print_trace(
    kind: str,
    data: bytes,
    tk_id: int | None,
) -> None:
    """Print decoding events to stderr without affecting stdout."""
    print(
        format_trace_event(kind, data, tk_id),
        file=sys.stderr,
        flush=True,
    )
