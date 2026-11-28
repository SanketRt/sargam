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


# Dollars per million tokens: input, output, cache read. Cache writes bill at
# 1.25x input. Copied from Anthropic's price list on 2026-11-27. A model not
# listed here is counted in tokens and shown without a price, rather than
# priced as something it is not.
PRICES = {
    "claude-opus-5":     (5.00, 25.00, 0.50),
    "claude-opus-5-5":   (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5":  (0.10, 0.50, 0.01),
}


def dollars(t: dict, model: str) -> float | None:
    p = PRICES.get(model)
    if p is None:
        return None
    i, o, r = p
    return (t["input"] * i + t["output"] * o + t["cache_read"] * r
            + t["cache_write"] * i * 1.25) / 1e6


@contextmanager
def metering():
    calls: list[dict] = []
    token = _calls.set(calls)
    try:
        yield calls
    finally:
        _calls.reset(token)


@contextmanager
def metered(store):
    """Meter a block and save what it spent to the store, even when the block
    fails part way: calls made before the failure were still billed."""
    with metering() as calls:
        try:
            yield calls
        finally:
            if calls:
                store.record_usage(calls)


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
    """Sum per stage, plus an `all` row. Each row carries `dollars`, which is
    None as soon as any call in it used a model without a known price -- a
    partial sum would read as the whole bill."""
    out: dict[str, dict] = {}
    for c in calls:
        d = dollars(c, c["model"])
        for k in (c["stage"], "all"):
            t = out.setdefault(k, {"calls": 0, "input": 0, "output": 0,
                                   "cache_read": 0, "cache_write": 0,
                                   "dollars": 0.0})
            t["calls"] += 1
            for f in ("input", "output", "cache_read", "cache_write"):
                t[f] += c[f]
            t["dollars"] = None if d is None or t["dollars"] is None \
                else t["dollars"] + d
    return out
