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


def _admits_without(store, rows, x: int, y: int, lo: float, hi: float) -> bool:
    """Would x - y in [lo, hi] fit if the live constraints `rows` were gone?
    Worked on a copy: the real network is untouched. Costs a full rebuild, so
    callers ask about a handful of candidates, never the whole network."""
    import copy
    from .store import _dec
    rows = rows if isinstance(rows, (list, tuple)) else [rows]
    tl = copy.deepcopy(store.tl)
    for row in rows:
        key = (row["x_point"], row["y_point"], _dec(row["lo_days"]), _dec(row["hi_days"]))
        c = next((k for k in tl.constraints if (k.x, k.y, k.lo, k.hi) == key), None)
        if c is None:
            return False
        tl.constraints.remove(c)
    tl.rebuild()
    return tl._admits(x, y, lo, hi)


def _rejected(row) -> tuple[int, int, float, float]:
    from .store import _dec
    return row["x_point"], row["y_point"], _dec(row["lo_days"]), _dec(row["hi_days"])


def blocking(store, answers: list[dict]) -> list[dict]:
    """Of `answers`, the ones that each alone stand in the way of the
    assertion the store last rejected: drop that one answer and it would fit.
    Offering only these keeps "take one back" from listing answers that are
    fine. If no single answer is to blame, all of them are offered."""
    rej = store.db.execute("SELECT * FROM conflicts ORDER BY id DESC LIMIT 1").fetchone()
    if rej is None or not answers:
        return answers
    rows = {r["id"]: r for r in store.db.execute(
        f"SELECT * FROM constraints WHERE id IN ({','.join('?' * len(answers))})",
        [a["id"] for a in answers])}
    out = [a for a in answers if _admits_without(store, rows[a["id"]], *_rejected(rej))]
    return out or answers


# ------------------------------------------------------- clashes in the writing

def _events_of(store, points) -> list[str]:
    own = store.tl._point_owner
    return list(dict.fromkeys(own[p][0] for p in points if p in own))


def describe(store, x: int, y: int, lo: float, hi: float) -> str:
    """One fact in words: "“the wedding” in 1986", "“the move” 1-3 years
    after “the wedding”"."""
    from .timeline import as_date
    own, evs = store.tl._point_owner, store.tl.events
    name = lambda p: f"\u201c{evs[own[p][0]].summary}\u201d" if p in own and own[p][0] in evs else "an event"
    if y == 0:
        a, b = as_date(lo).year, as_date(hi).year
        return f"{name(x)} in {a}" if a == b else f"{name(x)} between {a} and {b}"
    if lo < 0 < hi:
        return f"{name(x)} around the same time as {name(y)}"
    if hi == INF or hi > 200 * YEAR:
        return f"{name(x)} after {name(y)}"
    unit, size = ("month", 30.44) if hi < YEAR else ("year", YEAR)
    a, b = max(0, round(lo / size)), round(hi / size)
    span = f"about {round((lo + hi) / 2 / size)}" if a == b or a == 0 and b <= 1 else f"{a}-{b}"
    plural = "" if span.endswith(" 1") else "s"
    return f"{name(x)} {span} {unit}{plural} after {name(y)}"


def clash(store) -> dict | None:
    """The newest open contradiction that came from the person's writing, as
    they would describe it: what they wrote, and which event it was about.
    Contradictions from answers are left to the question card."""
    for r in store.conflicts():
        if not r["source"]:
            continue
        evs = [e for e in _events_of(store, (r["x_point"], r["y_point"]))
               if e in store.tl.events]
        if not evs:
            continue
        n = sum(1 for k in store.conflicts() if k["source"])
        return {"id": r["id"], "wrote": store.fragment(r["source"]) or "",
                "fact": describe(store, *_rejected(r)),
                "about": [store.tl.events[e].summary for e in evs], "open": n}
    return None


def clash_blockers(store, conflict_id: int, limit: int = 40) -> list[dict]:
    """The live facts that each alone keep a rejected one out, described by
    where they came from. Candidates are facts on the clashing events and on
    events one step away from them; the date origin is not a step, or every
    stated year would be a neighbour of every other."""
    rej = store.db.execute("SELECT * FROM conflicts WHERE id = ?",
                           (conflict_id,)).fetchone()
    if rej is None:
        return []
    own = store.tl._point_owner
    rows = store.db.execute(
        "SELECT c.*, q.event_id AS q_event, q.options, q.answer FROM constraints c "
        "LEFT JOIN questions q ON q.id = c.question_id "
        "WHERE c.retracted = 0 AND (c.source IS NOT NULL OR c.question_id IS NOT NULL) "
        "ORDER BY c.id").fetchall()
    evs = lambda r: {own[p][0] for p in (r["x_point"], r["y_point"]) if p in own}
    near = set(_events_of(store, (rej["x_point"], rej["y_point"])))
    for r in rows:
        if evs(r) & near:
            near |= evs(r)
    # One stated fact can be several rows -- a year bounds an event's start
    # and its end -- and removing half of it proves nothing. Rows from the
    # same source, with the same note, on the same events are one fact.
    facts: dict[tuple, list] = {}
    for r in rows:
        if evs(r) & near:
            k = (r["source"], r["question_id"], r["note"], frozenset(evs(r)))
            facts.setdefault(k, []).append(r)
    out = []
    for group in list(facts.values())[:limit]:
        if not _admits_without(store, group, *_rejected(rej)):
            continue
        r = group[0]
        about = [store.tl.events[e].summary for e in evs(r) if e in store.tl.events]
        from .store import _dec
        # The tightest row of the fact says it best: for a stated year, the
        # start's bounds, not the end's.
        fact = describe(store, r["x_point"], r["y_point"], _dec(r["lo_days"]), _dec(r["hi_days"]))
        ids = [g["id"] for g in group]
        if r["question_id"]:
            label = next((a["label"] for a in store.user_answers({r["q_event"]})
                          if a["id"] == r["id"]), "")
            out.append({"id": ids[0], "ids": ids, "from": "answer", "text": label,
                        "fact": fact, "about": about})
        else:
            out.append({"id": ids[0], "ids": ids, "from": "writing",
                        "text": store.fragment(r["source"]) or "", "fact": fact,
                        "about": about})
    return out


def resolve_clash(store, conflict_id: int, overrule: int | None = None) -> tuple[bool, str]:
    """Settle a contradiction. Without `overrule`, what was there stands and
    the new fact is set aside. With it, that one fact is retracted -- the
    writing it came from is untouched -- and the new fact lands in its place."""
    rej = store.db.execute("SELECT * FROM conflicts WHERE id = ? AND resolution IS NULL",
                           (conflict_id,)).fetchone()
    if rej is None:
        return False, "already settled"
    if overrule is None:
        store.resolve_conflict(conflict_id, "kept")
        return True, "kept what was there"
    fact = next((b for b in clash_blockers(store, conflict_id) if b["id"] == overrule), None)
    if fact is None:
        return False, "that is not what it clashes with"
    eid = None
    for i in fact["ids"]:
        eid = store.retract_constraint(i, f"overruled by conflict {conflict_id}") or eid
    x, y, lo, hi = _rejected(rej)
    ok, _ = store.assert_constraint(x, y, lo, hi, provenance=rej["provenance"],
                                    source=rej["source"] or "", note=rej["note"] or "")
    store.resolve_conflict(conflict_id, "dropped" if ok else "kept")
    if ok:
        store.mark_dirty(set(_events_of(store, (x, y))) | ({eid} if eid else set()))
        return True, "changed"
    # Unreachable while blockers are tested on an exact copy, but if it ever
    # happens the new attempt is itself a conflict row, shown next.
    return False, "something else still contradicts it"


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
