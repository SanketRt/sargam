#!/usr/bin/env python3
"""
How well a memoir comes out, scored against a corpus's known chronology.

Builds the corpus as `sargam add` would, then measures:

  found     true events that extraction produced at all
  placed    found events the product counts as placed: narrowed to two years
            or less, or given a year by the person ("around 1985")
  decade    placed events in the right decade
  wrong     found events whose proven window excludes the true year -- the
            solver stating something false with confidence. Must be zero.
  order     pairs of found events the network puts in order: how many of
            those orderings are right, and how many are wrong (must be zero)

Then a simulated person answers the placement questions from the true years
and the same scores are taken again, along with how many questions it took.
Two people, on two fresh builds:

  remembers  answers "when was it?" with "around <year>", rounded -- roughly
             right, never exact
  orders     never knows a year, so says so and answers orderings only

The gap between them is what a typed year is worth, and what the question
picker costs someone who cannot recall dates.

    .venv/bin/python bench/quality.py --offline        # free, no calls
    .venv/bin/python bench/quality.py                  # spends money
    .venv/bin/python bench/quality.py --model claude-sonnet-5-5

Results go to bench/results/ unless --offline.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bench"))

# Truth years are approximate ("about twelve", "a couple of years before"), so
# a window counts as wrong only when it misses the true year by more than this.
FUZZ = 0.75
# A pair is only scored for order when the truth separates it clearly.
CLEAR_GAP = 1.0


def match(st, truth: list[dict], fids: list[str]) -> dict[str, str]:
    """truth id -> event id. For each truth event, the first event created
    from its fragment whose summary contains one of its keys, keys tried in
    the order given."""
    rows = st.db.execute("SELECT id, summary, created_from FROM events "
                         "ORDER BY rowid").fetchall()
    out: dict[str, str] = {}
    taken: set[str] = set()
    for t in truth:
        fid = fids[t["fragment"]] if t["fragment"] < len(fids) else None
        cands = [r for r in rows if r["created_from"] == fid
                 and r["id"] in st.tl.events and r["id"] not in taken]
        for k in t["keys"]:
            hit = next((r for r in cands if k in r["summary"].lower()), None)
            if hit:
                out[t["id"]] = hit["id"]
                taken.add(hit["id"])
                break
    return out


def score(st, truth: list[dict], m: dict[str, str]) -> dict:
    from sargam.timeline import YEAR, as_date

    def frac(x: float) -> float:
        d = as_date(x)
        return d.year + (d.timetuple().tm_yday - 1) / 365.2425

    tl = st.tl
    settled = st.skips()["settled"]
    year = {t["id"]: t["year"] for t in truth}
    placed = decade = 0
    wrong: list[str] = []
    errors: list[float] = []
    for tid, eid in m.items():
        lo, hi = tl.event_bounds(eid)
        y = year[tid]
        lo_y = frac(lo) if lo > -1e17 else -1e9
        hi_y = frac(hi) if hi < 1e17 else 1e9
        if y < lo_y - FUZZ or y > hi_y + FUZZ:
            wrong.append(tid)
        if tl.slack(eid) <= 2 * YEAR or eid in settled:
            placed += 1
            mid = (lo_y + hi_y) / 2
            errors.append(abs(mid - y))
            decade += int(mid // 10) == int(y // 10)

    right = bad = unknown = 0
    bad_pairs: list[str] = []
    ids = list(m)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if abs(year[a] - year[b]) < CLEAR_GAP:
                continue
            rel = tl.relation(m[a], m[b])
            if rel == "unknown":
                unknown += 1
            elif (rel == "before") == (year[a] < year[b]):
                right += 1
            else:
                bad += 1
                bad_pairs.append(f"{a}/{b}")
    errors.sort()
    return {"found": len(m), "of": len(truth), "placed": placed,
            "decade": decade, "wrong": wrong,
            "median_error_years": round(errors[len(errors) // 2], 2) if errors else None,
            "order_right": right, "order_wrong": bad, "order_unknown": unknown,
            "wrong_pairs": bad_pairs}


def ask_until_done(st, truth: list[dict], m: dict[str, str],
                   person: str = "remembers", budget: int = 200) -> dict:
    """Answer placement questions as `person` would, from the true years. An
    event with no truth (an aside the extractor made into an event) is
    skipped, as a person would skip a question that makes no sense."""
    from sargam import ask as A
    from sargam import placement as P

    year = {m[t["id"]]: t["year"] for t in truth if t["id"] in m}
    asked = on_truth = conflicts = typed = 0
    while asked < budget:
        nxt = A.next_placement(st)
        if nxt is None:
            break
        eid, q = nxt
        asked += 1
        if eid not in year:
            A.skip(st, eid)
            continue
        on_truth += 1
        if q.mode == "year":
            if person == "remembers":
                typed += 1
                ok, msg = A.place_typed(st, eid, f"around {round(year[eid])}")
            else:
                ok, msg = A.apply_placement(st, q, 0)
            conflicts += "contradicts" in msg
            continue
        anchor = q.options[0].anchor_id
        if anchor not in year:
            choice = next(i for i, o in enumerate(q.options) if o.kind == P.UNSURE)
        else:
            d = year[eid] - year[anchor]
            kind = P.DURING if abs(d) < 0.5 else P.BEFORE if d < 0 else P.AFTER
            choice = next(i for i, o in enumerate(q.options) if o.kind == kind)
        ok, msg = A.apply_placement(st, q, choice)
        conflicts += "contradicts" in msg
    return {"asked": asked, "about_true_events": on_truth, "typed": typed,
            "conflicts": conflicts, "exhausted": asked >= budget}


def run(corpus_name: str = "lata", verbose: bool = True) -> dict:
    from sargam import workspace as W
    from build import build, corpus

    c = corpus(corpus_name)
    out: dict = {"corpus": corpus_name}
    # A fresh build per person: answers change the network, and the second
    # person must not inherit the first one's.
    for person in PEOPLE:
        with tempfile.TemporaryDirectory() as tmp:
            st = W.for_user("bench", pathlib.Path(tmp)).create().open()
            stats, _, fids = build(st, c["fragments"],
                                   verbose=verbose and person == PEOPLE[0])
            m = match(st, c["truth"], fids)
            out.setdefault("stats", stats)
            out.setdefault("missing", [t["id"] for t in c["truth"] if t["id"] not in m])
            out.setdefault("extracted", score(st, c["truth"], m))
            out[person] = {"questions": ask_until_done(st, c["truth"], m, person),
                           "score": score(st, c["truth"], m)}
            st.close()
    return out


PEOPLE = ("remembers", "orders")


def report(r: dict) -> None:
    def line(name: str, s: dict) -> None:
        n = s["found"]
        print(f"{name:<10} found {n}/{s['of']}  placed {s['placed']}/{n}  "
              f"decade {s['decade']}/{s['placed']}  "
              f"wrong {len(s['wrong'])}  "
              f"order {s['order_right']} right, {s['order_wrong']} wrong, "
              f"{s['order_unknown']} unknown  "
              f"median error {s['median_error_years']} y")
    print()
    line("extracted", r["extracted"])
    for p in PEOPLE:
        q = r[p]["questions"]
        print(f"{p:<10} {q['asked']} questions, {q['about_true_events']} about "
              f"real events, {q['typed']} typed, {q['conflicts']} conflicts"
              + ("  (budget ran out)" if q["exhausted"] else ""))
        line("", r[p]["score"])
    if r["missing"]:
        print(f"not found: {', '.join(r['missing'])}")
    for k, s in [("extracted", r["extracted"])] + [(p, r[p]["score"]) for p in PEOPLE]:
        if s["wrong"]:
            print(f"WRONG DATES ({k}): {', '.join(s['wrong'])}")
        if s["wrong_pairs"]:
            print(f"WRONG ORDER ({k}): {', '.join(s['wrong_pairs'])}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="lata")
    ap.add_argument("--model")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    os.environ["SARGAM_BACKEND"] = "offline" if a.offline else \
        os.environ.get("SARGAM_BACKEND", "api")

    from sargam import extract
    if a.model:
        extract.MODEL = a.model
    model = "offline" if a.offline else extract.MODEL

    r = run(a.corpus)
    report(r)
    r.update(model=model, date=datetime.date.today().isoformat())
    if not a.offline:
        out = ROOT / "bench" / "results"
        out.mkdir(exist_ok=True)
        path = out / f"quality-{a.corpus}-{model}-{r['date']}.json"
        path.write_text(json.dumps(r, indent=1) + "\n")
        print(f"wrote {path.relative_to(ROOT)}")
    scores = [r["extracted"]] + [r[p]["score"] for p in PEOPLE]
    bad = any(s["wrong"] or s["wrong_pairs"] for s in scores)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
