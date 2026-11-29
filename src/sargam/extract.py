"""
The only three jobs the model is allowed to do: turn text into candidate
events, turn prose back into a grounding verdict, and write a paragraph
(render.py owns that last one). It never manages state -- it emits candidates,
the solver decides what is true.

Two backends:

  api      the real thing. Needs `pip install anthropic` and a credential
           (ANTHROPIC_API_KEY, or an `ant auth login` profile).
  offline  a rule-based extractor with no network. Deliberately narrow: it
           reads explicit dates, ages, and relative phrasings against an
           event it can name unambiguously, and pushes everything else onto
           the unresolved queue. It exists so the
           pipeline is runnable and testable without a key, not to compete
           with the model.

Set SARGAM_BACKEND=offline to force the rule-based path.
"""

from __future__ import annotations

import json
import os
import re

from . import meter
from .timeline import PROV_ABSOLUTE, PROV_STATED, YEAR

MODEL = os.environ.get("SARGAM_MODEL", "claude-opus-5")


def sdk_available() -> bool:
    """Whether the model client is installed at all. Distinguishing this from
    a bad credential matters: one is the deployment's fault and the other is
    the user's, and telling someone their key was rejected when the package
    is missing sends them to fix the wrong thing."""
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def backend(api_key: str | None = None) -> str:
    """Which path a call will take. `api_key` is the caller's own credential --
    in a hosted, multi-tenant setting the key arrives per request rather than
    from the process environment, and a user who supplied one is on the api
    path regardless of how the server itself is configured."""
    b = os.environ.get("SARGAM_BACKEND")
    if b == "offline":
        return b
    if api_key:
        # A key with no client to use it cannot reach the API. Degrade to the
        # offline path rather than raising: plainer prose is a far better
        # outcome for a memoir than a failed compile.
        return "api" if sdk_available() else "offline"
    if b:
        return b
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return "api" if sdk_available() else "offline"
    # No credential of any kind. Having the client installed is not a reason
    # to take the API path: on a server that turns "this account has not added
    # a key" into a failed compile, when the honest answer is plainer prose.
    # A local user relying on an `ant auth login` profile, which cannot be
    # detected cheaply from here, sets SARGAM_BACKEND=api.
    return "offline"


EXTRACT_SYSTEM = """\
You convert one piece of autobiographical text into temporal facts.

Rules:
- `of`/`from`/`to`/`a`/`b` may be a tmp_id from this response or an existing
  event id supplied in the user turn. Never invent an id.
- Widen rather than guess. "a couple of years" is [1.5, 3.0], not [2.0, 2.0].
- A reference you cannot ground goes in `unresolved` verbatim. Do not fabricate
  a constraint to make the text look placed.
- Split compound recollections into separate events. One event, one happening.
- `entities` names the people, places, organisations and things involved.
  Repeat in `places` every one of those that is not a person, so a question
  asking "who" never offers a city.
- `granularity` is `moment` only for something over within a month: a birth,
  a death, a wedding, a move, a first meeting. Anything with duration -- a job,
  school, an illness, living somewhere -- is an `episode`, and a whole phase
  of life is an `era`. A moment is held to a month, so calling a job a moment
  makes every later date about it contradict.
- `gap` is measured from the end of `from` to the start of `to`.
- Fields that do not apply to a constraint kind are null. `absolute` uses
  of/lo/hi as ISO dates; `gap` uses from/to/lo_years/hi_years; `before` and
  `during` use a/b.
"""

GROUND_SYSTEM = """\
You check rendered prose against its sources.

supported   = the claim appears in a source fragment
inferred    = a reasonable reading of the sources but not stated in them
unsupported = not derivable from the sources at all

Names, dates, places, numbers and quoted speech must be `supported` or they are
`unsupported`. There is no middle verdict for a fact of that kind.
"""

_S = {"type": ["string", "null"]}
_N = {"type": ["number", "null"]}

EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "tmp_id": {"type": "string"},
                    "summary": {"type": "string"},
                    "granularity": {"type": "string",
                                    "enum": ["moment", "episode", "era"]},
                    "entities": {"type": "array", "items": {"type": "string"}},
                    "places": {"type": "array", "items": {"type": "string"}},
                    "span": {"type": "string"},
                },
                "required": ["tmp_id", "summary", "granularity", "entities",
                             "places", "span"],
                "additionalProperties": False,
            },
        },
        "constraints": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string",
                             "enum": ["absolute", "gap", "before", "during"]},
                    "of": _S, "from": _S, "to": _S, "a": _S, "b": _S,
                    "lo": _S, "hi": _S, "lo_years": _N, "hi_years": _N,
                },
                "required": ["kind", "of", "from", "to", "a", "b", "lo", "hi",
                             "lo_years", "hi_years"],
                "additionalProperties": False,
            },
        },
        "unresolved": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["events", "constraints", "unresolved"],
    "additionalProperties": False,
}

GROUND_SCHEMA = {
    "type": "object",
    "properties": {
        "sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ix": {"type": "integer"},
                    "verdict": {"type": "string",
                                "enum": ["supported", "inferred", "unsupported"]},
                    "evidence": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["ix", "verdict", "evidence"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["sentences"],
    "additionalProperties": False,
}


def _client(api_key: str | None = None):
    import anthropic
    if api_key:
        return anthropic.Anthropic(api_key=api_key)
    # Zero-arg: resolves ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, or an
    # `ant auth login` profile, in that order.
    return anthropic.Anthropic()


def json_call(system: str, user: str, schema: dict, stage: str,
              max_tokens: int = 16000, api_key: str | None = None) -> dict:
    """One structured call. `output_config.format` guarantees the response
    parses, so there is no fence-stripping and no retry-on-bad-JSON path.

    Note there is no `temperature`: it was removed on current models and
    sending it is a 400. Determinism for rendering comes from the render
    cache in render.py, not from sampling settings.
    """
    r = _client(api_key).messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"format": {"type": "json_schema", "schema": schema}},
    )
    meter.record(stage, r)
    if r.stop_reason == "refusal":
        raise RuntimeError(
            f"model declined: {getattr(r.stop_details, 'category', None)}")
    text = next(b.text for b in r.content if b.type == "text")
    return json.loads(text)


# --------------------------------------------------------------- extraction

def extract(fragment_body: str, known_events: dict[str, str],
            api_key: str | None = None) -> dict:
    """known_events maps existing event id -> summary, so the model can attach
    new material to what is already there instead of duplicating it."""
    if backend(api_key) == "offline":
        return offline_extract(fragment_body, known_events)
    catalogue = "\n".join(f"- {k}: {v}" for k, v in known_events.items())
    return json_call(
        EXTRACT_SYSTEM,
        f"Existing events:\n{catalogue or '(none)'}\n\nText:\n{fragment_body}",
        EXTRACT_SCHEMA, "extract", api_key=api_key,
    )


_MONTHS = ("january february march april may june july august september "
           "october november december").split()
_STOP = {"i", "we", "my", "the", "a", "an", "it", "that", "this", "then",
         "after", "before", "when", "and", "but", "so", "he", "she", "they",
         "there", "here", "later", "earlier", "one", "two", "three"}

# Referring expressions the offline path should surface rather than swallow.
# The API extractor emits these itself; matching them here keeps the entity
# queue exercised on the offline path too.
_REFERRING = re.compile(
    r"\b((?:my|his|her|their|our)\s+"
    r"(?:wife|husband|mother|father|brother|sister|son|daughter|uncle|aunt|"
    r"cousin|friend|boss|neighbour|neighbor|teacher))\b", re.I)

# A capitalised run after a locative preposition: "in Nagpur", "on Jangli
# Maharaj Road", "outside Nagpur". Not "to" or "from", because "handed it over
# to Arjun" names a person. Enough to keep cities out of "who is my wife?";
# anything it misses is still offered, which costs a click, not a fact.
_PLACE = re.compile(r"\b(?:in|at|near|on|outside|into)\s+"
                    r"((?:[A-Z][\w']+\s?)+)")
_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MON_YEAR = re.compile(r"\b(" + "|".join(_MONTHS) + r")\s+(\d{4})\b", re.I)
_YEAR = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")
_REL = re.compile(
    r"\b(?:about\s+|around\s+|roughly\s+)?"
    r"(a couple of|a few|one|two|three|four|five|six|seven|eight|nine|ten|\d+)"
    r"\s+(year|month)s?\s+(later|earlier|before|after)\b", re.I)
# "two years later than the wedding" names its own anchor. Resolving which
# event that is needs the model; guessing the previous sentence would be
# exactly the fabrication the design forbids, so it goes to unresolved.
_HAS_REFERENT = re.compile(r"\b(?:than|after|before)\s+(?:the|my|our|his|her)\b",
                           re.I)
_WORDNUM = {"a couple of": 2, "a few": 3, "one": 1, "two": 2, "three": 3,
            "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10}


def _month_span(y: int, m: int) -> tuple[str, str]:
    import calendar
    return f"{y:04d}-{m:02d}-01", f"{y:04d}-{m:02d}-{calendar.monthrange(y, m)[1]:02d}"


_NUMWORDS = ("zero one two three four five six seven eight nine ten eleven twelve "
             "thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
             "twenty").split()
_NUM = r"(\d{1,3}|" + "|".join(_NUMWORDS[1:]) + r"|a couple of|a few|an?)"
# Same meaning, different word: what lets "the wedding" find "I got married".
_SAME = {"wedding": "marry", "married": "marry", "marriage": "marry",
         "marry": "marry", "died": "die", "passed": "die", "death": "die",
         "dies": "die", "birth": "born", "moved": "move", "move": "move"}
_REF_STOP = _STOP | {"was", "were", "did", "had", "has", "is", "to", "in", "of",
                     "on", "at", "his", "her", "our", "their", "got", "away"}
_EVENTFUL = re.compile(r"\b(born|birth)\b", re.I)
# A quantity, then a direction, then what it is measured from.
_REL_REF = re.compile(
    r"\b(?:about\s+|around\s+|roughly\s+|almost\s+)?" + _NUM
    + r"\s+(year|month)s?(\s+or\s+so)?\s+(before|after|later\s+than|"
    r"earlier\s+than)\s+([^,.;]+)", re.I)
_YEAR_AFTER = re.compile(r"\bthe\s+year\s+(before|after)\s+([^,.;]+)", re.I)
_LEADING = re.compile(r"^(before|after)\s+([^,.;]+)", re.I)
# Case-sensitive on purpose, so the name group only takes a capitalised word;
# "when" itself may open the sentence.
_AGE = re.compile(r"\b(?i:when)\s+(I|[A-Z][\w']+)\s+was\s+(about\s+|around\s+)?"
                  + _NUM + r"(?:\s+or\s+" + _NUM + r")?\b")
# Verbs of things that happen on a day rather than over years.
_MOMENT = re.compile(r"\b(born|died|passed|married|moved|met|left|retired|"
                     r"handed|graduated|arrived)\b", re.I)
# A sentence opening on one of these continues the one before it -- "She
# worked at the library" is about Meera, not a new thing that happened.
_CONTINUES = re.compile(r"^(?:he|she|it|they|this|that|there|i\s+don't|"
                        r"i\s+do\s+not|i\s+remember)\b", re.I)
# Time said loosely, with nothing to measure it from.
_VAGUE = re.compile(r"\b(?:later|earlier|afterwards?|before then|back then|"
                    r"that year|the year after|a while (?:later|before))\b", re.I)


def _says_when(sent: str) -> bool:
    """Whether the sentence says anything at all about time."""
    return any(r.search(sent) for r in (_ISO, _MON_YEAR, _YEAR, _REL, _REL_REF,
                                         _YEAR_AFTER, _LEADING, _AGE, _VAGUE))


def _elaborates(sent: str) -> bool:
    """A sentence that tells more about the event before it rather than a new
    one: it says nothing about time and has no verb of a thing that happens
    on a day. "Meera wore her mother's sari" is the wedding; "We moved to
    Pune" is not."""
    return not _says_when(sent) and not _MOMENT.search(sent)


def _qty(word: str) -> float:
    w = word.lower()
    if w.isdigit():
        return float(w)
    if w in ("a", "an"):
        return 1.0
    return float(_WORDNUM.get(w) or _NUMWORDS.index(w))


def _keys(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[\w]+", text.lower().replace("'s", "")):
        if w in _REF_STOP or w in _MONTHS or w.isdigit():
            continue
        out.append(_SAME.get(w, w))
    return out


def _resolve(ref: str, catalogue: dict[str, str], born: bool = False) -> str | None:
    """The one event `ref` names, or None. Takes the longest run of its
    leading words that still matches something, and answers only if exactly
    one event matches that -- "the mill I had wanted" is "the mill", and
    "Arjun" alone, with three events about Arjun, is nobody. A wrong guess
    here would be a fabricated date, so ambiguity is always None."""
    words = _keys(ref)[:4]
    # "born three years after Arjun" means after Arjun's birth. Only for a
    # bare name: "born two years after Priya's wedding" is after the wedding.
    born = born and len(words) == 1
    cats = {k: set(_keys(v)) for k, v in catalogue.items()}
    best: list[str] = []
    for n in range(1, len(words) + 1):
        want = set(words[:n]) | ({"born"} if born else set())
        hits = [k for k, ks in cats.items() if want <= ks]
        if not hits:
            break
        best = hits
    return best[0] if len(best) == 1 else None


def offline_extract(body: str, known_events: dict[str, str]) -> dict:
    """Rule-based fallback. One event per sentence (a pronoun-led one joins
    the last), explicit dates, dates relative to one nameable event, and an
    honest `unresolved` for everything it cannot ground."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body.strip())
                 if s.strip()]
    events, constraints, unresolved = [], [], []

    catalogue = dict(known_events)
    tmp = None
    for i, sent in enumerate(sentences):
        n_unresolved_before = len(unresolved)
        words = re.findall(r"[\w']+", sent)
        dated = bool(_ISO.search(sent) or _MON_YEAR.search(sent) or _YEAR.search(sent))
        if tmp and not dated and (_CONTINUES.match(sent) or _elaborates(sent)):
            # Part of the previous event; anything it says about time still
            # applies to that event.
            _relative(sent, tmp, catalogue, constraints)
            continue
        tmp = f"t{i + 1}"
        # words[1:]: the first token is capitalised by orthography, not because
        # it names anyone.
        ents = {w for w in words[1:]
                if w[:1].isupper() and w.lower() not in _STOP
                and w.lower() not in _MONTHS}
        ents |= {m.group(1).lower() for m in _REFERRING.finditer(sent)}
        ents = sorted(ents)
        places = sorted({w for m in _PLACE.finditer(sent)
                         for w in m.group(1).split()} & set(ents))
        events.append({
            "tmp_id": tmp,
            "summary": _summarise(words),
            "granularity": "moment" if _MOMENT.search(sent) else "episode",
            "entities": ents,
            "places": places,
            "span": sent,
        })
        catalogue[tmp] = events[-1]["summary"]

        placed = False
        if m := _ISO.search(sent):
            constraints.append(_c("absolute", of=tmp, lo=m.group(0), hi=m.group(0)))
            placed = True
        elif m := _MON_YEAR.search(sent):
            y, mon = int(m.group(2)), _MONTHS.index(m.group(1).lower()) + 1
            lo, hi = _month_span(y, mon)
            constraints.append(_c("absolute", of=tmp, lo=lo, hi=hi))
            placed = True
        elif m := _YEAR.search(sent):
            y = int(m.group(1))
            constraints.append(_c("absolute", of=tmp,
                                  lo=f"{y}-01-01", hi=f"{y}-12-31"))
            placed = True

        if _relative(sent, tmp, catalogue, constraints):
            placed = True
        elif m := _REL.search(sent):
            qty = _WORDNUM.get(m.group(1).lower())
            if qty is None:
                qty = float(m.group(1))
            yrs = qty if m.group(2).lower() == "year" else qty / 12.0
            lo_y, hi_y = yrs * 0.75, yrs * 1.25
            if _HAS_REFERENT.search(sent[m.end():]):
                unresolved.append(sent[m.start():].strip())
            elif len(events) > 1:
                prev = events[-2]["tmp_id"]
                if m.group(3).lower() in ("later", "after"):
                    constraints.append(_c("gap", **{"from": prev, "to": tmp},
                                          lo_years=lo_y, hi_years=hi_y))
                else:
                    constraints.append(_c("gap", **{"from": tmp, "to": prev},
                                          lo_years=lo_y, hi_years=hi_y))
                placed = True
            else:
                unresolved.append(m.group(0))

        if not placed and len(unresolved) == n_unresolved_before:
            # Only when the sentence contributed nothing above: a phrase that
            # already went to the queue verbatim should not also be logged as
            # a bare "later".
            hits = _VAGUE.findall(sent)
            unresolved.extend(hits or [])

    return {"events": events, "constraints": constraints,
            "unresolved": unresolved}


def _relative(sent: str, tmp: str, catalogue: dict[str, str],
              constraints: list) -> bool:
    """Time stated against another event the sentence names. Lands a
    constraint only when that event resolves to exactly one; otherwise says
    nothing, and the caller's unresolved handling takes over."""
    others = {k: v for k, v in catalogue.items() if k != tmp}
    born = bool(_EVENTFUL.search(sent))
    if m := _REL_REF.search(sent):
        ref = _resolve(m.group(5), others, born)
        if ref:
            q = _qty(m.group(1)) * (1.0 if m.group(2).lower() == "year" else 1 / 12)
            lo, hi = (0.5 * q, 1.75 * q) if m.group(3) else (0.75 * q, 1.25 * q)
            after = m.group(4).lower().startswith(("after", "later"))
            a, b = (ref, tmp) if after else (tmp, ref)
            constraints.append(_c("gap", **{"from": a, "to": b},
                                  lo_years=lo, hi_years=hi))
            return True
        return False
    if m := _YEAR_AFTER.search(sent):
        ref = _resolve(m.group(2), others, born)
        if ref:
            a, b = (ref, tmp) if m.group(1).lower() == "after" else (tmp, ref)
            constraints.append(_c("gap", **{"from": a, "to": b},
                                  lo_years=0.5, hi_years=1.5))
            return True
        return False
    if m := _AGE.search(sent):
        who = m.group(1)
        if who == "I":
            hits = [k for k, v in others.items() if re.search(r"\bI was born\b", v)]
            ref = hits[0] if len(hits) == 1 else None
        else:
            ref = _resolve(who, others, born=True)
        if ref:
            n = _qty(m.group(3))
            top = _qty(m.group(4)) if m.group(4) else n
            lo, hi = (n - 1, top + 2) if m.group(2) else (n, top + 1)
            constraints.append(_c("gap", **{"from": ref, "to": tmp},
                                  lo_years=max(0.0, lo), hi_years=hi))
            return True
        return False
    if m := _LEADING.match(sent):
        ref = _resolve(m.group(2), others, born)
        if ref:
            a, b = (tmp, ref) if m.group(1).lower() == "before" else (ref, tmp)
            constraints.append(_c("before", a=a, b=b))
            return True
    return False


_DANGLING = {"the", "a", "an", "in", "on", "at", "of", "with", "about", "to",
             "for", "and", "but", "or", "my", "our", "his", "her", "we", "i",
             "was", "were", "that", "than", "from", "by", "it"}


def _summarise(words: list[str], limit: int = 8) -> str:
    """First few words, not ending mid-phrase. "an argument with Ravi about
    the" reads as truncation; "an argument with Ravi" reads as a summary."""
    out = words[:limit]
    while len(out) > 2 and out[-1].lower() in _DANGLING:
        out.pop()
    return " ".join(out)


def _c(kind: str, **kw) -> dict:
    """Constraint dict with every field present, matching EXTRACT_SCHEMA."""
    out = {"kind": kind, "of": None, "from": None, "to": None, "a": None,
           "b": None, "lo": None, "hi": None, "lo_years": None,
           "hi_years": None}
    out.update(kw)
    return out


# ------------------------------------------------------------------- landing

def validate_key(api_key: str) -> tuple[bool, str]:
    """Cheap check that a pasted key works, so a bad one fails at paste time
    rather than half way through a compile. Never echo the key back."""
    if not sdk_available():
        return False, "no-sdk"
    try:
        _client(api_key).models.list(limit=1)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, "ok"


def apply(store, out: dict, fragment_id: str) -> dict:
    """Land an extraction into the network *and* the store. Inconsistent
    constraints are recorded as conflicts rather than forced in.

    Returns a report: new event ids, how many constraints landed, what was
    rejected, and what went on the unresolved queue.
    """
    idmap: dict[str, str] = {}
    for e in out.get("events", []):
        places = set(e.get("places") or [])
        ev = store.add_event(e["summary"], entities=e.get("entities", []),
                             kinds={n: "place" for n in places},
                             granularity=e.get("granularity", "episode"),
                             from_fragment=fragment_id)
        idmap[e["tmp_id"]] = ev.id

    def rid(k):
        return idmap.get(k, k)

    tl = store.tl
    landed, rejected = 0, []
    for c in out.get("constraints", []):
        k = c.get("kind")
        try:
            if k == "absolute":
                ok = _absolute(store, rid(c["of"]), c["lo"], c["hi"], fragment_id)
            elif k == "gap":
                ok = _gap(store, rid(c["from"]), rid(c["to"]),
                          c["lo_years"], c["hi_years"], fragment_id)
            elif k == "before":
                ok = _before(store, rid(c["a"]), rid(c["b"]), fragment_id)
            elif k == "during":
                ok = _during(store, rid(c["a"]), rid(c["b"]), fragment_id)
            else:
                continue
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append(f"{k}: bad reference ({exc})")
            continue
        if ok:
            landed += 1
        else:
            rejected.append(f"{k}: contradicts what is already known")

    for u in out.get("unresolved", []):
        store.add_unresolved(fragment_id, u)

    return {
        "events": list(idmap.values()),
        "landed": landed,
        "rejected": rejected,
        "unresolved": list(out.get("unresolved", [])),
        "needs_placement": [e for e in idmap.values()
                            if tl.slack(e) > 2 * YEAR],
    }


def _absolute(store, eid, lo, hi, src) -> bool:
    from .timeline import days
    ev = store.tl.events[eid]
    a, _ = store.assert_constraint(ev.s, 0, days(lo), days(hi),
                                   PROV_ABSOLUTE, src, "stated date")
    b, _ = store.assert_constraint(ev.e, 0, days(lo), days(hi),
                                   PROV_ABSOLUTE, src, "stated date")
    return a and b


def _gap(store, a_id, b_id, lo_y, hi_y, src) -> bool:
    A, B = store.tl.events[a_id], store.tl.events[b_id]
    ok, _ = store.assert_constraint(B.s, A.e, lo_y * YEAR, hi_y * YEAR,
                                    PROV_STATED, src, "stated gap")
    return ok


def _before(store, a_id, b_id, src) -> bool:
    from .timeline import INF
    A, B = store.tl.events[a_id], store.tl.events[b_id]
    ok, _ = store.assert_constraint(B.s, A.e, 1.0, INF,
                                    PROV_STATED, src, "stated order")
    return ok


def _during(store, a_id, b_id, src) -> bool:
    from .timeline import INF
    A, B = store.tl.events[a_id], store.tl.events[b_id]
    ok1, _ = store.assert_constraint(A.s, B.s, 0.0, INF,
                                     PROV_STATED, src, "stated containment")
    ok2, _ = store.assert_constraint(B.e, A.e, 0.0, INF,
                                     PROV_STATED, src, "stated containment")
    return ok1 and ok2


# ------------------------------------------------------------------ grounding

def ground(paragraph: str, sources: dict[str, str],
           api_key: str | None = None) -> dict:
    """Run on every rendered paragraph before it is written to the manuscript.
    Strip `unsupported` sentences; mark `inferred` ones in the UI."""
    if backend(api_key) == "offline":
        return offline_ground(paragraph, sources)
    src = "\n\n".join(f"[{k}] {v}" for k, v in sources.items())
    return json_call(GROUND_SYSTEM, f"Sources:\n{src}\n\nProse:\n{paragraph}",
                     GROUND_SCHEMA, "ground", max_tokens=4000, api_key=api_key)


def sentences_of(paragraph: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", paragraph.strip())
            if s.strip()]


def offline_ground(paragraph: str, sources: dict[str, str]) -> dict:
    """Token-overlap check. Crude on purpose: it catches a sentence that shares
    almost nothing with its sources, which is the failure mode that matters,
    and stays silent otherwise."""
    def toks(s):
        return {w for w in re.findall(r"[a-z']+", s.lower()) if len(w) > 3}

    src_toks = {k: toks(v) for k, v in sources.items()}
    out = []
    for i, sent in enumerate(sentences_of(paragraph)):
        st = toks(sent)
        if not st:
            out.append({"ix": i, "verdict": "inferred", "evidence": []})
            continue
        ev = [k for k, v in src_toks.items() if len(st & v) / len(st) >= 0.5]
        if ev:
            verdict = "supported"
        elif any(st & v for v in src_toks.values()):
            verdict = "inferred"
            ev = [k for k, v in src_toks.items() if st & v]
        else:
            verdict = "unsupported"
        out.append({"ix": i, "verdict": verdict, "evidence": ev})
    return {"sentences": out}
