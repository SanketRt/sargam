"""
Token accounting for model calls.

A caller opens a `metering()` block and every model call made inside it is
recorded under the stage that made it: extract, render, ground. Outside a
block, recording is a no-op, so the library pays nothing for it.

This is the measurement that pricing rests on. What a memoir costs is not
knowable from the code: it depends on how long fragments are, how many events
already exist (extraction sends the whole catalogue every time), and how often
the render cache hits.

A context variable rather than a global, because the hosted server handles
several accounts at once and one account's calls must never be billed to
another's block.
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager

_calls: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "sargam_meter", default=None)


@contextmanager
def metering():
    calls: list[dict] = []
    token = _calls.set(calls)
    try:
        yield calls
    finally:
        _calls.reset(token)


def record(stage: str, response) -> None:
    calls = _calls.get()
    if calls is None:
        return
    u = getattr(response, "usage", None)
    n = lambda f: int(getattr(u, f, 0) or 0)
    calls.append({"stage": stage, "model": getattr(response, "model", "?"),
                  "input": n("input_tokens"), "output": n("output_tokens"),
                  "cache_read": n("cache_read_input_tokens"),
                  "cache_write": n("cache_creation_input_tokens")})


def totals(calls: list[dict]) -> dict[str, dict]:
    """Sum per stage, plus an `all` row."""
    out: dict[str, dict] = {}
    for c in calls:
        for k in (c["stage"], "all"):
            t = out.setdefault(k, {"calls": 0, "input": 0, "output": 0,
                                   "cache_read": 0, "cache_write": 0})
            t["calls"] += 1
            for f in ("input", "output", "cache_read", "cache_write"):
                t[f] += c[f]
    return out
