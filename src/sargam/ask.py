"""
The human loop, wired to the store.

placement.py deliberately knows nothing about persistence: it takes a Timeline
and returns a Question. This module is the adapter -- it picks what to ask
next, writes the question and the answer to the store, and lands the resulting
constraint through Store.assert_constraint so a contradicting answer is
recorded as a conflict instead of raising into the UI.

Two queues feed it, and they interleave on purpose. A placement question is
worth more once the entities are resolved, because anchor salience counts
mentions per entity -- so entity questions go first when both are pending.
"""

from __future__ import annotations

from . import placement as P
from . import entities as E
import datetime as _dt
import re

from .timeline import INF, PROV_USER_PLACED, YEAR, days

# The message a rejected answer carries; the UI keys the undo offer on it.
CONTRADICTS = "contradicts what is already known"


def loosest(store, tolerance_days: float = 2 * YEAR) -> list[str]:
    """Unplaced events, loosest first -- the ones where an answer buys most.
    An event someone settled ("around 1990") is placed, however wide."""
    settled = store.skips()["settled"]
    evs = [ev for ev in store.tl.unplaced(tolerance_days) if ev.id not in settled]
    return [ev.id for ev in sorted(evs, key=lambda e: -store.tl.slack(e.id))]


def next_placement(store, exclude: frozenset[str] = frozenset()):
    """(event_id, Question) or None. Skipped events are passed over, and an
    anchor someone was not sure about is not offered for that event again."""
    sk = store.skips()
    skipped, gave_up = sk["skip"], sk["anchor"]
    for eid in loosest(store):
        if eid in skipped:
            continue
        q = P.next_question(store.tl, eid,
                            exclude=exclude | gave_up.get(eid, frozenset()),
                            ask_year=eid not in sk["no_year"])
        if q is not None:
            return eid, q
    return None


def skip(store, event_id: str) -> None:
    store.add_skip(event_id, "skip")


_BORN = re.compile(r"\b(i was born|my birth)\b", re.I)


def birth(store):
    """The narrator's own birth, if it is placed: what an age is counted from."""
    tl = store.tl
    cands = [ev for ev in tl.events.values()
             if _BORN.search(ev.summary or "") and tl.slack(ev.id) <= 2 * YEAR]
    return min(cands, key=lambda ev: tl.slack(ev.id), default=None)


def place_typed(store, event_id: str, text: str) -> tuple[bool, str]:
    """Land a typed answer -- a year, a decade, or an age. The question is
    recorded like any other, so it counts as answered and its constraint
    carries the question's id."""
    w = P.parse_when(text)
    if w is None:
        return False, "try a year (1985), a decade (the 1980s), or an age (12)"
    kind, lo, hi = w
    tl = store.tl
    ev = tl.events[event_id]
    if kind == "age":
        b = birth(store)
        if b is None:
            return False, ("an age needs your birth year first: add a memory "
                           "like \u201cI was born in 1962\u201d")
        x, y = ev.s, b.s
        # Whole days: 12 * YEAR falls a fraction short of twelve calendar
        # years, which would print a birthday in 1962 as age 12 in 1973.
        lo_d, hi_d = round(lo * YEAR), round(hi * YEAR) - 1
    else:
        x, y = ev.s, 0
        lo_d, hi_d = days(_dt.date(int(lo), 1, 1)), days(_dt.date(int(hi), 1, 1)) - 1
    qid = store.record_question(event_id, f"When was \u201c{ev.summary}\u201d?",
                                [{"kind": "typed", "anchor": None, "label": text}])
    store.record_answer(qid, 0)
    ok, _ = store.assert_constraint(x, y, lo_d, hi_d, provenance=PROV_USER_PLACED,
                                    question_id=qid, note=f"user typed: {text}")
    if not ok:
        return False, f"that {CONTRADICTS}"
    # As precise as they know it: stop asking, even when the window is wide.
    store.add_skip(event_id, "settled")
    return True, "placed"


def blocking(store, answers: list[dict]) -> list[dict]:
    """Of `answers`, the ones that each alone stand in the way of the
    assertion the store last rejected: drop that one answer and it would fit.
    Offering only these keeps "take one back" from listing answers that are
    fine. If no single answer is to blame, all of them are offered."""
    import copy
    from .store import _dec
    rej = store.db.execute("SELECT x_point, y_point, lo_days, hi_days FROM conflicts "
                           "ORDER BY id DESC LIMIT 1").fetchone()
    if rej is None or not answers:
        return answers
    x, y, lo, hi = rej["x_point"], rej["y_point"], _dec(rej["lo_days"]), _dec(rej["hi_days"])
    rows = {r["id"]: r for r in store.db.execute(
        f"SELECT id, x_point, y_point, lo_days, hi_days FROM constraints "
        f"WHERE id IN ({','.join('?' * len(answers))})", [a["id"] for a in answers])}
    out = []
    for a in answers:
        r = rows[a["id"]]
        key = (r["x_point"], r["y_point"], _dec(r["lo_days"]), _dec(r["hi_days"]))
        tl = copy.deepcopy(store.tl)
        c = next((k for k in tl.constraints if (k.x, k.y, k.lo, k.hi) == key), None)
        if c is None:
            continue
        tl.retract(c)
        if tl._admits(x, y, lo, hi):
            out.append(a)
    return out or answers


def apply_placement(store, q, choice: int,
                    question_id: int | None = None) -> tuple[bool, str]:
    """Land one answer. Returns (changed, message)."""
    opt = q.options[choice]
    tl = store.tl
    if opt.kind == P.NO_YEAR:
        store.add_skip(q.event_id, "no_year")
        return False, "comparing it with other memories instead"
    if opt.kind == P.UNSURE:
        # Not sure about this anchor: the next question tries another one.
        anchor = next((o.anchor_id for o in q.options if o.anchor_id), None)
        store.add_skip(q.event_id, "anchor", anchor)
        return False, "asking against something else"

    a = tl.events[q.event_id]
    b = tl.events[opt.anchor_id]
    note = "user placement"
    kw = dict(provenance=PROV_USER_PLACED, question_id=question_id,
              note=note)

    if opt.kind == P.BEFORE:
        ok, res = store.assert_constraint(b.s, a.e, 1.0, INF, **kw)
    elif opt.kind == P.AFTER:
        ok, res = store.assert_constraint(a.s, b.e, 1.0, INF, **kw)
    elif opt.kind == P.DURING:
        ok, res = store.assert_constraint(a.s, b.s, -YEAR / 2, YEAR / 2, **kw)
    elif opt.kind == P.COINCIDENT:
        ok, res = store.assert_constraint(a.s, b.s, -30.0, 30.0, **kw)
    else:
        return False, "unknown option"

    if not ok:
        return False, f"that {CONTRADICTS}"
    return True, "placed"


def pending(store) -> dict:
    loose, skipped = set(loosest(store)), store.skips()["skip"]
    return {
        "placement": len(loose - skipped),
        "skipped": len(loose & skipped),
        "entity": len(store.unresolved(kind="entity")),
        "time": len(store.unresolved(kind="time")),
        "conflicts": len(store.conflicts()),
        "flagged": len(store.flagged()),
    }


def next_entity(store):
    rows = store.unresolved(kind="entity")
    if not rows:
        return None
    return E.entity_question(store, rows[0])


def question_stream(store, limit: int = 20):
    """Yield questions until the budget runs out or nothing is left to ask.
    Entities first: resolving 'my wife' into Meera improves every subsequent
    placement question that uses Meera as an anchor."""
    asked = 0
    seen: set[str] = set()
    while asked < limit:
        eq = next_entity(store)
        if eq is not None:
            yield ("entity", eq)
            asked += 1
            continue
        nxt = next_placement(store, exclude=frozenset(seen))
        if nxt is None:
            return
        eid, q = nxt
        anchor = q.options[0].anchor_id
        if anchor is not None:
            if anchor in seen:
                return
            seen.add(anchor)
        yield ("placement", q)
        asked += 1
