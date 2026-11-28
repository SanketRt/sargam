"""
Turning an under-constrained event into the smallest number of questions.

Principle: never ask about an event, ask about the loosest *pair*. After each
answer the network propagates, so one answer can resolve many pairs at once.
Asking against a pivot near the median of the unknown set makes the number of
questions logarithmic in the number of anchors rather than linear.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .timeline import INF, PROV_USER_PLACED, YEAR, Event, Timeline, as_date

# Answer kinds an option can carry.
BEFORE, AFTER, DURING, COINCIDENT, UNSURE, NO_YEAR = (
    "before", "after", "during", "coincident", "unsure", "no_year")


@dataclass
class Option:
    kind: str
    anchor_id: str | None
    label: str


@dataclass
class Question:
    event_id: str
    prompt: str
    options: list[Option]
    guess: int | None = None     # index into options
    rationale: str = ""
    # "order": pick before / around / after an anchor. "year": type when it
    # was, with NO_YEAR as the way out to ordering questions.
    mode: str = "order"


def salience(tl: Timeline, ev: Event) -> float:
    """How good an anchor is: tightly dated and often referenced.
    A vague event makes a terrible pivot even if it sits at the median."""
    slack_years = tl.slack(ev.id) / YEAR
    return ev.mentions / (1.0 + slack_years)


def anchors(tl: Timeline, target: str, max_slack_years: float = 1.5,
            exclude: frozenset[str] = frozenset()) -> list[Event]:
    """Placed events whose order relative to the target is not yet provable.
    `exclude` holds anchors already asked about: an 'around the same time'
    answer leaves the pair overlapping, so without this the search would ask
    about the same anchor forever."""
    out = [ev for ev in tl.events.values()
           if ev.id != target
           and ev.id not in exclude
           and tl.slack(ev.id) <= max_slack_years * YEAR
           and tl.relation(target, ev.id) == "unknown"]
    out.sort(key=lambda ev: tl.bounds(ev.s)[0])
    return out


def _pivot(tl: Timeline, cands: list[Event]) -> Event:
    """Most memorable candidate in the middle third. Median position keeps the
    search logarithmic; salience keeps the question answerable."""
    n = len(cands)
    if n <= 2:
        return max(cands, key=lambda ev: salience(tl, ev))
    mid = n // 2
    lo, hi = n // 3, max(n // 3 + 1, (2 * n) // 3)
    window = list(range(lo, hi)) or [mid]
    # Salience first, then closeness to the median. Equal-salience anchors give
    # a true 1/2 split; a standout anchor is worth an off-median split, but only
    # inside the middle third, which bounds the damage to the search.
    best = max(window, key=lambda i: (salience(tl, cands[i]), -abs(i - mid)))
    return cands[best]


def ordering_width(tl: Timeline, event_id: str,
                   max_slack_years: float = 1.5) -> float:
    """Roughly how wide the event's window ends up if every ordering question
    is answered: its current window split by the dated anchors inside it.
    Ordering can only squeeze an event between anchors, so where anchors are
    years apart no number of before/after answers will place it."""
    pts = sorted((tl.bounds(ev.s)[0] + tl.bounds(ev.s)[1]) / 2
                 for ev in tl.events.values()
                 if ev.id != event_id and tl.slack(ev.id) <= max_slack_years * YEAR)
    if not pts:
        return INF
    # Only the stretch the anchors cover counts. Past the last anchor there is
    # nothing to order against, and that case is the empty-candidates one in
    # next_question.
    lo, hi = tl.event_bounds(event_id)
    lo, hi = max(lo, pts[0]), min(hi, pts[-1])
    if hi <= lo:
        return 0.0
    inside = sum(lo <= p <= hi for p in pts)
    return (hi - lo) / (inside + 1)


def _span(tl: Timeline, event_id: str) -> str:
    lo, hi = tl.event_bounds(event_id)
    if lo > -INF and hi < INF:
        return f"somewhere between {as_date(lo).year} and {as_date(hi).year}"
    if lo > -INF:
        return f"after {as_date(lo).year}"
    if hi < INF:
        return f"before {as_date(hi).year}"
    return ""


def next_question(tl: Timeline, event_id: str,
                  tolerance_days: float = 2 * YEAR,
                  exclude: frozenset[str] = frozenset(),
                  ask_year: bool = True) -> Question | None:
    """None when the event is placed tightly enough, or when nothing is left
    to ask. Asks for the year outright when ordering answers could not place
    the event -- anchors too sparse, or none left to compare against;
    `ask_year=False` once the person has said they do not know it."""
    if tl.slack(event_id) <= tolerance_days:
        return None
    ev = tl.events[event_id]
    cands = anchors(tl, event_id, exclude=exclude)
    if ask_year and (not cands
                     or ordering_width(tl, event_id) > 2 * tolerance_days):
        span = _span(tl, event_id)
        return Question(
            event_id=event_id,
            prompt=f"When was \u201c{ev.summary or ev.id}\u201d?",
            options=[Option(NO_YEAR, None, "I don\u2019t know the year")],
            rationale=f"From what you have said, {span}." if span else "",
            mode="year")
    if not cands:
        return None

    piv = _pivot(tl, cands)
    lo, hi = tl.bounds(piv.s)
    when = as_date(lo).year
    label = piv.summary or piv.id
    opts = [
        Option(BEFORE, piv.id, f"Before {label}"),
        Option(DURING, piv.id, f"Around the same time as {label}"),
        Option(AFTER, piv.id, f"After {label}"),
        Option(UNSURE, None, "Not sure"),
    ]
    guess, why = _guess(tl, ev, piv)
    return Question(
        event_id=event_id,
        prompt=f"Where does \u201c{ev.summary or ev.id}\u201d sit relative to "
               f"{label} ({when})?",
        options=opts,
        guess=guess,
        rationale=why,
    )


def _guess(tl: Timeline, ev: Event, piv: Event) -> tuple[int | None, str]:
    """Weak prior from entity overlap and from whatever bounds already exist.
    Shown to the user so answering is confirmation rather than recall."""
    shared = ev.entities & piv.entities
    e_lo, _ = tl.bounds(ev.s)
    p_lo, _ = tl.bounds(piv.s)
    if shared:
        return 1, f"both mention {', '.join(sorted(shared))}"
    if e_lo < p_lo - YEAR:
        return 0, "current lower bound sits earlier"
    if e_lo > p_lo + YEAR:
        return 2, "current lower bound sits later"
    return None, ""


def apply_answer(tl: Timeline, q: Question, choice: int, source: str = "") -> bool:
    """Returns False for 'not sure', which leaves the event floating rather
    than guessing. A floating event renders into a holding section."""
    opt = q.options[choice]
    kw = dict(provenance=PROV_USER_PLACED, source=source, note="user placement")
    if opt.kind == BEFORE:
        tl.before(q.event_id, opt.anchor_id, **kw)
    elif opt.kind == AFTER:
        tl.after(q.event_id, opt.anchor_id, **kw)
    elif opt.kind == DURING:
        a, b = tl.events[q.event_id], tl.events[opt.anchor_id]
        tl.add(a.s, b.s, -YEAR / 2, YEAR / 2, **kw)
    elif opt.kind == COINCIDENT:
        a, b = tl.events[q.event_id], tl.events[opt.anchor_id]
        tl.add(a.s, b.s, -30.0, 30.0, **kw)
    else:
        return False
    return True


_ABOUT = r"(?:about|around|roughly|maybe|c\.?|ca\.?|~)?\s*"
_YEAR_RE = re.compile(r"^" + _ABOUT + r"(?:the\s+)?(\d{4})(s)?$")
_AGE_RE = re.compile(r"^(?:when\s+i\s+was\s+|at\s+)?" + _ABOUT
                     + r"(?:age\s+|aged\s+)?(\d{1,3})(?:\s*(?:years?\s+old|yo))?$")


def parse_when(text: str) -> tuple[str, float, float] | None:
    """A typed answer to "when was this?", as ("year", lo, hi) in calendar
    years or ("age", lo, hi) in years since birth, hi exclusive. None when it
    reads as neither: a guess at an unreadable answer would land a false fact
    the solver then treats as the person's own word.

        1985 | around 1985 | the 1980s | 12 | age 12 | about 12 | when I was 12
    """
    t = " ".join(text.lower().replace(",", " ").split())
    if not t:
        return None
    about = bool(re.search(r"\b(about|around|roughly|maybe)\b|^(c\.|ca\.|~)", t))
    m = _YEAR_RE.match(t)
    if m:
        y = int(m.group(1))
        if not 1000 <= y <= 2200:
            return None
        if m.group(2):
            if y % 10:
                return None
            return "year", y, y + 10
        return ("year", y - 2, y + 3) if about else ("year", y, y + 1)
    m = _AGE_RE.match(t)
    if m:
        n = int(m.group(1))
        if n > 120:
            return None
        return ("age", max(0, n - 1), n + 2) if about else ("age", n, n + 1)
    return None


def question_budget(n_anchors: int) -> int:
    """Worst case for a fully unconstrained event."""
    return max(1, math.ceil(math.log2(max(n_anchors, 1) + 1)))


def place(tl: Timeline, event_id: str, oracle, max_questions: int = 12) -> int:
    """Drive the ordering search to completion. `oracle(question) -> int`
    picks an option. Returns questions asked. Orderings only: this is the
    search whose cost is logarithmic, and a year question is not part of it."""
    asked, seen = 0, set()
    while asked < max_questions:
        q = next_question(tl, event_id, exclude=frozenset(seen), ask_year=False)
        if q is None:
            break
        choice = oracle(q)
        asked += 1
        seen.add(q.options[0].anchor_id)
        if not apply_answer(tl, q, choice):
            break
    return asked
