"""
Building a memoir from a corpus, the way `sargam add` does it: each fragment
is extracted against the events already known, landed, and swept for
entities. Shared by cost.py and quality.py so that what is priced and what is
scored are the same run.
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def corpus(name: str) -> dict:
    return json.loads((ROOT / "bench" / "corpus" / f"{name}.json").read_text())


def build(st, frags: list[str], calls: list | None = None,
          verbose: bool = True) -> tuple[dict, list[dict], list[str]]:
    """Land every fragment in `st`. Returns (stats, per-fragment tokens, the
    fragment id of each fragment in order). `calls` is the open meter, if any."""
    from sargam import entities as E, extract

    stats = {"events": 0, "landed": 0, "rejected": 0, "unresolved": 0,
             "needs_placement": 0, "extract_failed": 0}
    per_fragment: list[dict] = []
    fids: list[str] = []
    calls = calls if calls is not None else []
    for i, body in enumerate(frags):
        fid = st.add_fragment(body)
        fids.append(fid)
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
        if verbose:
            print(f"  {i + 1:>2}/{len(frags)}  {len(rep['events'])} event(s)  "
                  f"known {len(known):>3}", flush=True)
    return stats, per_fragment, fids
