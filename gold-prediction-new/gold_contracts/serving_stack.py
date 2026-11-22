"""Shared startup selection for the API and dashboard."""
import os

def selected_stack() -> str:
    stack = os.environ.get("GOLD_SERVING_STACK", "v2")
    if stack not in ("v2", "legacy"):
        raise ValueError(f"Invalid GOLD_SERVING_STACK={stack!r}; expected 'v2' or 'legacy'.")
    return stack
