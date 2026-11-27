#!/usr/bin/env python3
"""
What one memoir costs to build, by stage.

Runs a corpus through the same path `sargam add` and `sargam compile` take --
extract each fragment against the events already known, then compile with
grounding -- and meters every model call. A second compile follows, which
must make no calls at all: if it does, the render cache is broken and every
recompile is being billed in full.

    .venv/bin/python bench/cost.py                      # lata corpus, SARGAM_MODEL
    .venv/bin/python bench/cost.py --model claude-sonnet-5-5
    .venv/bin/python bench/cost.py --offline            # plumbing only, no calls

This spends real money unless --offline. Results go to bench/results/.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Dollars per million tokens: input, output, cache read. Cache writes bill at
# 1.25x input. Copied from Anthropic's price list on 2026-11-27; re-check it
# before trusting a figure for a pricing decision.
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="lata")
    ap.add_argument("--model")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--no-ground", action="store_true")
    a = ap.parse_args()

    if a.offline:
        os.environ["SARGAM_BACKEND"] = "offline"
    else:
        os.environ.setdefault("SARGAM_BACKEND", "api")

    from sargam import entities as E, extract, meter, render as R
    from sargam import workspace as W

    if a.model:
        extract.MODEL = a.model
    model = "offline" if a.offline else extract.MODEL
    corpus = json.loads((ROOT / "bench" / "corpus" / f"{a.corpus}.json").read_text())
    frags = corpus["fragments"]

    stats = {"events": 0, "landed": 0, "rejected": 0, "unresolved": 0,
             "needs_placement": 0, "extract_failed": 0}
    per_fragment: list[dict] = []
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory() as tmp, meter.metering() as calls:
        st = W.for_user("bench", pathlib.Path(tmp)).create().open()
        for i, body in enumerate(frags):
            fid = st.add_fragment(body)
            known = {e.id: e.summary for e in st.tl.events.values()}
            before = len(calls)
            try:
                out = extract.extract(body, known)
            except Exception as exc:
                stats["extract_failed"] += 1
                print(f"  extraction failed on fragment {i}: {exc}")
                continue
            rep = extract.apply(st, out, fid)
            E.sweep(st)
            E.harvest_referring(st)
            st.mark_dirty(set(rep["events"]))
            for k in ("events", "rejected", "unresolved", "needs_placement"):
                stats[k] += len(rep[k])
            stats["landed"] += rep["landed"]
            c = calls[before:]
            per_fragment.append({"known": len(known),
                                 "input": sum(x["input"] for x in c),
                                 "output": sum(x["output"] for x in c)})
            print(f"  {i + 1:>2}/{len(frags)}  {len(rep['events'])} event(s)  "
                  f"known {len(known):>3}", flush=True)

        t_extract = time.monotonic() - t0
        book = R.compile_book(st, do_ground=not a.no_ground)
        first_compile = len(calls)
        book2 = R.compile_book(st, do_ground=not a.no_ground)
        recompile_calls = len(calls) - first_compile
        st.close()

    elapsed = time.monotonic() - t0
    tot = meter.totals(calls)
    if tot:
        print(f"\n{'stage':<9}{'calls':>6}{'input':>10}{'output':>10}{'$':>9}")
        for stage in ("extract", "render", "ground", "all"):
            t = tot.get(stage)
            if not t:
                continue
            d = dollars(t, model)
            print(f"{stage:<9}{t['calls']:>6}{t['input']:>10}{t['output']:>10}"
                  f"{'' if d is None else f'{d:9.4f}'}")
    paras = sum(len(c["paragraphs"]) for c in book["chapters"])
    print(f"\n{len(frags)} fragments -> {stats['events']} events, "
          f"{stats['landed']} constraints landed, {stats['rejected']} rejected, "
          f"{stats['unresolved']} unresolved, {stats['needs_placement']} need placement")
    print(f"{len(book['chapters'])} chapters, {paras} paragraphs; "
          f"recompile made {recompile_calls} call(s), rendered {book2['rendered']}")
    print(f"{elapsed:.0f}s total, {t_extract:.0f}s extracting")
    if per_fragment:
        f0, fn = per_fragment[0], per_fragment[-1]
        print(f"extract input grows {f0['input']} -> {fn['input']} tokens "
              f"as known events go {f0['known']} -> {fn['known']}")

    result = {"corpus": a.corpus, "model": model, "date": datetime.date.today().isoformat(),
              "grounded": not a.no_ground, "fragments": len(frags), "stats": stats,
              "chapters": len(book["chapters"]), "paragraphs": paras,
              "recompile_calls": recompile_calls, "seconds": round(elapsed, 1),
              "totals": tot, "dollars": {k: dollars(v, model) for k, v in tot.items()},
              "per_fragment": per_fragment}
    if not a.offline:
        out = ROOT / "bench" / "results"
        out.mkdir(exist_ok=True)
        path = out / f"{a.corpus}-{model}-{result['date']}.json"
        path.write_text(json.dumps(result, indent=1) + "\n")
        print(f"wrote {path.relative_to(ROOT)}")
    if recompile_calls:
        print("FAIL  recompiling unchanged material called the model")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
