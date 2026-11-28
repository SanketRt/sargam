"""
The review UI's logic, with no transport in it.

Two things serve this: `web.py`, a standard-library server for the local
single-user tool, and `server.py`, a FastAPI app for the hosted one. Neither
owns any behaviour -- they resolve who is asking, build a Ctx, and call in
here. Keeping the handlers framework-agnostic is what stops the local tool
from acquiring a web-framework dependency it has no use for, and stops the
hosted app from drifting into a second implementation of the same product.

A handler takes (ctx, body) and returns a JSON-able dict. It never reads a
global, because in the hosted case there is one store per request and the
credential belongs to whoever is asking.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass

from . import ask as A
from . import entities as E
from . import ground as G
from . import meter
from . import publish
from . import render as R
from .timeline import YEAR, as_date, fmt


@dataclass
class Ctx:
    """Everything a handler is allowed to touch."""
    store: object                       # store.Store
    manuscript: pathlib.Path
    api_key: str | None = None


def _jsonable(o):
    """Last line of defence for numpy scalars. The bounds come out of a numpy
    matrix, and a stray numpy.float64 reaching json.dumps kills the whole
    request with a 500 rather than degrading one field."""
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def dumps(obj) -> bytes:
    return json.dumps(obj, default=_jsonable).encode()


# --------------------------------------------------------------------- state

def snapshot(ctx: Ctx) -> dict:
    st = ctx.store
    tl = st.tl
    events = []
    settled = st.skips()["settled"]
    answers: dict[str, list] = {}
    for a in st.user_answers():
        answers.setdefault(a["event_id"], []).append({"id": a["id"], "label": a["label"]})
    for ev in tl.order():
        lo, hi = tl.event_bounds(ev.id)
        loose = bool(tl.slack(ev.id) > 2 * YEAR) and ev.id not in settled
        events.append({
            "id": ev.id,
            "summary": ev.summary,
            "when": fmt(lo, hi),
            "year": R.coarse_when(tl, ev.id),
            # bool(): numpy comparisons yield numpy.bool_, which json refuses.
            "loose": loose,
            "decade": None if loose else as_date((lo + hi) / 2).year // 10 * 10,
            "entities": sorted(ev.entities),
            "answers": answers.get(ev.id, []),
        })

    paras = []
    for row in st.paragraphs():
        vs = G.from_rows(st.groundings(row["id"]))
        derived = json.loads(row["derived_from"])
        paras.append({
            "id": row["id"],
            "chapter": row["chapter"],
            "ordinal": row["ordinal"],
            "frozen": bool(row["frozen"]),
            "dirty": bool(row["dirty"]),
            "derived_from": derived,
            "sentences": G.annotate(row["body"], vs),
            "sources": R.sources_for(st, derived),
        })

    q = None
    eq = A.next_entity(st)
    if eq is not None:
        q = {"kind": "entity", **eq}
    else:
        nxt = A.next_placement(st)
        if nxt is not None:
            _, pq = nxt
            q = {
                "kind": "placement",
                "event_id": pq.event_id,
                "prompt": pq.prompt,
                "rationale": pq.rationale,
                "guess": pq.guess,
                "mode": pq.mode,
                "ages": A.birth(st) is not None,
                "options": [{"kind": o.kind, "anchor_id": o.anchor_id,
                             "label": o.label} for o in pq.options],
            }

    pending = A.pending(st)
    return {
        "events": events,
        "paragraphs": paras,
        "question": q,
        "pending": pending,
        "progress": progress(st, events, paras, pending),
        "usage": usage(st),
        "conflicts": [dict(r) for r in st.conflicts()],
        "clash": A.clash(st),
        "counts": G.report(st)["counts"],
    }


def progress(st, events: list[dict], paras: list[dict], pending: dict) -> dict:
    """How far along the memoir is, in the terms a person cares about: how
    much of what they said has a place in time, how much of the prose is
    checked against their words, and which decades are still thin."""
    verdicts = {"supported": 0, "inferred": 0, "unsupported": 0, "unchecked": 0}
    for pa in paras:
        for sen in pa["sentences"]:
            verdicts[sen["verdict"]] = verdicts.get(sen["verdict"], 0) + 1
    decades: dict[int, int] = {}
    for e in events:
        if e["decade"] is not None:
            decades[e["decade"]] = decades.get(e["decade"], 0) + 1
    if decades:
        # Every decade in the span, empty ones included: a gap is the point.
        decades = {d: decades.get(d, 0)
                   for d in range(min(decades), max(decades) + 10, 10)}
    answered = st.db.execute(
        "SELECT (SELECT COUNT(*) FROM questions q WHERE answer IS NOT NULL"
        "    AND NOT EXISTS (SELECT 1 FROM constraints c"
        "                    WHERE c.question_id = q.id AND c.retracted = 1))"
        " + (SELECT COUNT(*) FROM unresolved WHERE kind = 'entity'"
        "    AND settled = 1)").fetchone()[0]
    return {
        "fragments": len(st.fragments()),
        "events": len(events),
        "placed": sum(not e["loose"] for e in events),
        "verdicts": verdicts,
        "decades": [{"decade": d, "events": n} for d, n in decades.items()],
        "questions": {"answered": answered,
                      "left": pending["placement"] + pending["entity"],
                      "skipped": pending["skipped"]},
    }


def usage(st) -> dict:
    """Model spend for this workspace: this calendar month and all time."""
    from .store import now
    month = now()[:7] + "-01"
    return {"month": meter.totals(st.usage(since=month)).get("all"),
            "all": meter.totals(st.usage())}


# ------------------------------------------------------------------- actions

def answer(ctx: Ctx, body: dict) -> dict:
    st = ctx.store
    from . import placement as P
    opts = [P.Option(o["kind"], o["anchor_id"], o["label"])
            for o in body["options"]]
    q = P.Question(event_id=body["event_id"], prompt=body["prompt"],
                   options=opts)
    qid = st.record_question(q.event_id, q.prompt,
                             [{"kind": o.kind, "anchor": o.anchor_id,
                               "label": o.label} for o in opts])
    st.record_answer(qid, body["choice"])
    changed, msg = A.apply_placement(st, q, body["choice"], question_id=qid)
    if changed:
        st.mark_dirty({q.event_id})
    out = {"ok": changed, "message": msg}
    if A.CONTRADICTS in msg:
        anchor = opts[body["choice"]].anchor_id
        out["answers"] = A.blocking(st, st.user_answers({q.event_id, anchor} - {None}))
    return out


def place(ctx: Ctx, body: dict) -> dict:
    """A typed answer to a placement question: a year, a decade, an age."""
    st = ctx.store
    eid = body.get("event_id")
    if eid not in st.tl.events:
        return {"ok": False, "message": "that event is gone"}
    ok, msg = A.place_typed(st, eid, str(body.get("text") or "")[:80])
    if ok:
        st.mark_dirty({eid})
    out = {"ok": ok, "message": msg}
    if A.CONTRADICTS in msg:
        out["answers"] = A.blocking(st, st.user_answers({eid}))
    return out


def retract(ctx: Ctx, body: dict) -> dict:
    """Take back one earlier answer."""
    try:
        cid = int(body.get("answer_id"))
    except (TypeError, ValueError):
        return {"ok": False, "message": "no such answer"}
    eid = ctx.store.retract_answer(cid)
    if eid is None:
        return {"ok": False, "message": "no such answer"}
    ctx.store.mark_dirty({eid})
    return {"ok": True, "message": "answer taken back"}


def skip(ctx: Ctx, body: dict) -> dict:
    eid = body.get("event_id")
    if eid not in ctx.store.tl.events:
        return {"ok": False, "message": "that event is gone"}
    A.skip(ctx.store, eid)
    return {"ok": True, "message": "skipped"}


def unskip(ctx: Ctx, body: dict) -> dict:
    ctx.store.clear_skips()
    return {"ok": True, "message": "skipped questions are back"}


def clash_detail(ctx: Ctx, body: dict) -> dict:
    """What a contradiction in the writing clashes with. On request rather
    than in every snapshot: each candidate costs a rebuild of the network."""
    try:
        cid = int(body.get("conflict_id"))
    except (TypeError, ValueError):
        return {"ok": False, "message": "no such contradiction"}
    return {"ok": True, "blockers": A.clash_blockers(ctx.store, cid)}


def settle_clash(ctx: Ctx, body: dict) -> dict:
    try:
        cid = int(body.get("conflict_id"))
        over = body.get("overrule")
        over = None if over is None else int(over)
    except (TypeError, ValueError):
        return {"ok": False, "message": "no such contradiction"}
    ok, msg = A.resolve_clash(ctx.store, cid, over)
    return {"ok": ok, "message": msg}


def bind_entity(ctx: Ctx, body: dict) -> dict:
    E.answer_entity(ctx.store, body["unresolved_id"], body.get("entity_id"),
                    body.get("new_name"))
    return {"ok": True}


def set_frozen(ctx: Ctx, body: dict) -> dict:
    ctx.store.set_frozen(body["paragraph_id"], bool(body["frozen"]))
    return {"ok": True}


def compile_now(ctx: Ctx, body: dict) -> dict:
    st = ctx.store
    with meter.metered(st):
        book = R.compile_book(st, style=body.get("style", "plain"),
                              api_key=ctx.api_key)
    rep = publish.write(st, book, ctx.manuscript)
    sha = publish.commit(rep["repo"], f"compile: {book['rendered']} rendered")
    st.record_compile(sha, book["rendered"], book["cached"], book["flagged"])
    return {"ok": True, "rendered": book["rendered"], "cached": book["cached"],
            "flagged": book["flagged"], "dropped": rep["dropped"],
            "commit": sha}


def capture(ctx: Ctx, body: dict) -> dict:
    """Take in a piece of writing and land what can be extracted from it.

    The fragment is stored before extraction runs, and on its own commit. If
    the model is unreachable, or declines, or the network drops, the words
    survive and `reextract` picks them up later. Losing what someone wrote
    because a downstream step failed is the one outcome this design cannot
    tolerate -- everything else is recomputable.
    """
    from . import entities as E
    from . import extract

    st = ctx.store
    text = (body.get("text") or "").strip()
    if not text:
        return {"ok": False, "message": "nothing to add"}
    if len(text) > 20000:
        return {"ok": False, "message": "that is too long for one entry"}

    fid = st.add_fragment(text)
    try:
        with meter.metered(st):
            out = extract.extract(
                text, {e.id: e.summary for e in st.tl.events.values()},
                api_key=ctx.api_key)
    except Exception as exc:
        return {"ok": True, "fragment": fid, "events": 0, "landed": 0,
                "message": f"saved, but extraction failed ({type(exc).__name__}). "
                           f"It will be picked up next time."}

    rep = extract.apply(st, out, fid)
    E.sweep(st)
    E.harvest_referring(st)
    st.mark_dirty(set(rep["events"]))
    n = len(rep["events"])
    return {"ok": True, "fragment": fid, "events": n, "landed": rep["landed"],
            "rejected": rep["rejected"], "unresolved": rep["unresolved"],
            "needs_placement": len(rep["needs_placement"]),
            "message": f"{n} event{'' if n == 1 else 's'}, "
                       f"{rep['landed']} temporal fact"
                       f"{'' if rep['landed'] == 1 else 's'}"}


ROUTES = {"/api/answer": answer, "/api/entity": bind_entity,
          "/api/freeze": set_frozen, "/api/compile": compile_now,
          "/api/add": capture, "/api/place": place, "/api/skip": skip,
          "/api/unskip": unskip, "/api/retract": retract,
          "/api/clash": clash_detail, "/api/settle": settle_clash}


# ---------------------------------------------------------------------- page

def page(base: str = "", invite_only: bool = False) -> str:
    """The UI, told where it lives.

    Behind a reverse proxy the browser's URL keeps a prefix the app never
    sees, so every fetch has to be built from that prefix rather than from
    "/". Injecting it once here is the only place that knowledge belongs --
    a page that hardcodes absolute paths works in development and breaks the
    first time it is proxied, which is the worst order to find out.
    """
    base = (base or "").rstrip("/")
    inject = (f'<script>window.__SARGAM_BASE__={json.dumps(base)};'
              f'window.__SARGAM_INVITE__={json.dumps(bool(invite_only))};</script>')
    return PAGE.replace("<script>", inject + "\n<script>", 1)


PRIVACY_UPDATED = "2026-11-29"  # bump with any change to what the page says


def privacy_page(base: str = "", contact: str = "") -> str:
    """What sargam keeps, where, and who can see it -- in the main page's own
    styles, so it reads as part of the app. Every statement here is something
    the code guarantees; a promise about how the operator behaves is not, and
    belongs to whoever runs the site, so the only one made is a contact."""
    base = (base or "").rstrip("/")
    head = PAGE[:PAGE.index("</style></head><body>")]
    head = head.replace("<title>sargam</title>", "<title>sargam privacy</title>")
    contact_html = (f'<h2>Questions</h2><p>Write to <a href="mailto:{_h(contact)}">'
                    f'{_h(contact)}</a>.</p>') if contact else ""
    return head + PRIVACY_CSS + "</style></head><body>" + PRIVACY_BODY.format(
        base=_h(base), updated=PRIVACY_UPDATED, contact=contact_html)


def _h(s: str) -> str:
    import html
    return html.escape(s, quote=True)


PRIVACY_CSS = """
main.doc{display:block;max-width:42rem;padding-top:2rem;padding-bottom:4rem}
.doc h1{font-size:1.6rem;font-weight:600;letter-spacing:-.02em;margin-bottom:.4rem;
 line-height:1.25}
.doc .updated{color:var(--faint);font-size:.8rem;margin-bottom:2rem}
.doc h2{font-size:1rem;font-weight:600;margin:2rem 0 .6rem;letter-spacing:-.01em}
.doc p,.doc li{color:var(--text-soft);font-size:.95rem;line-height:1.75}
.doc p{margin-bottom:.8rem}
.doc ul{padding-left:1.2rem;margin-bottom:.8rem}
.doc li{margin-bottom:.35rem}
.doc b{color:var(--text);font-weight:600}
.doc a{color:var(--text);text-underline-offset:2px}
.doc .lead{font-size:1.05rem;color:var(--text)}
"""

PRIVACY_BODY = """
<svg class="sprite" aria-hidden="true">
 <symbol id="i-sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/></symbol>
 <symbol id="i-moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></symbol>
 <symbol id="i-arrow-left" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m12 19-7-7 7-7"/><path d="M19 12H5"/></symbol>
</svg>
<header class="site-header"><div class="bar">
  <a class="wordmark" href="{base}/"><svg class="icon"><use href="#i-arrow-left"/></svg>sargam</a>
  <span class="spacer"></span>
  <button class="icon-btn theme-toggle" id="theme" aria-label="Switch theme">
    <svg class="icon icon-moon"><use href="#i-moon"/></svg>
    <svg class="icon icon-sun"><use href="#i-sun"/></svg></button>
</div></header>
<main class="doc">
<h1>Your material, and where it goes</h1>
<p class="updated">Last changed {updated}</p>
<p class="lead">What you write here is the most personal thing most people will
ever type into a website. This page says exactly what sargam keeps, where it
lives, what leaves the server, and how to take it all back.</p>

<h2>What is kept</h2>
<ul>
<li><b>Your memories, exactly as you typed them.</b> They are never edited,
only added to.</li>
<li><b>What is worked out from them:</b> the events, their dates, the people
named, and the book itself.</li>
<li><b>Your answers</b> to the questions sargam asks, so they can be taken back
later.</li>
<li><b>Your account:</b> the email address, name and account number Google
gives sargam when you sign in, and when you signed up and were last here.</li>
<li><b>Your Anthropic key, if you add one,</b> encrypted with a key that is
not stored in the database. Only its last four characters can be shown back.</li>
<li><b>Counts of model use:</b> how many tokens each step used, never the
text.</li>
</ul>

<h2>Where it lives</h2>
<p>On one server, run on Fly.io in Singapore, on a disk attached to it. Each
person's memoir is a separate database file. No other account can reach yours:
every request is tied to the signed-in session, and nothing in a request can
name someone else's files.</p>
<p>The person who runs this site can read files on that server, as with any
website that stores what you write.</p>
<p><b>Backups are short.</b> The host takes a snapshot of the whole disk once a
day and keeps each for five days. Nothing is kept longer than that, so export
a copy of your memoir from time to time.</p>

<h2>What leaves the server</h2>
<ul>
<li><b>Without an Anthropic key, nothing you write leaves the server.</b>
sargam reads your memories with simple rules of its own instead.</li>
<li><b>With your own key,</b> your memories and the short summaries of events
already known are sent to Anthropic's API to be read, and the relevant
memories are sent again when prose is written and checked. That happens on
your Anthropic account, under your agreement with Anthropic.</li>
<li><b>Signing in</b> goes through Google, so Google knows you signed in
here.</li>
<li><b>The typeface</b> is loaded from Google Fonts, so your browser contacts
Google when a page loads.</li>
</ul>
<p>There are no adverts, no analytics and no tracking scripts.</p>

<h2>Cookies and your browser</h2>
<p>One cookie keeps you signed in for up to thirty days, sent only to sargam's
own pages. Your browser also remembers your choice of light or dark theme and
of Read or Review view.</p>

<h2>Logs</h2>
<p>The server records each request's time, address and page, as web servers
do. Not what you wrote: that is never in a page address.</p>

<h2>Taking it back</h2>
<ul>
<li><b>Export</b> gives you a zip of everything: your memories as plain text,
one file each, the book, and the worked-out data.</li>
<li><b>Delete account</b> removes your account and every file of your memoir
at once. It cannot be undone. Copies in the daily disk snapshots expire
within five days; log lines already written are not part of it.</li>
<li><b>Remove key</b> deletes your Anthropic key from sargam.</li>
</ul>
{contact}
</main>
<script>
(function(){{
 var root=document.documentElement, t=document.getElementById('theme');
 t.addEventListener('click',function(){{
  var n=root.getAttribute('data-theme')==='dark'?'light':'dark';
  root.setAttribute('data-theme',n);
  try{{localStorage.setItem('theme',n);}}catch(e){{}}
 }});
}})();
</script></body></html>"""


# Visual language taken from the site this is proxied from: Inter, a strictly
# neutral palette, 14px radii, a translucent sticky header. It reads as part of
# that site rather than an app bolted onto it.
#
# The theme is stored under the same `theme` key the host site uses. Served
# from the same origin, that means whichever theme someone picked there is the
# one this opens in, and a change here follows them back.
#
# The palette is monochrome by design, which leaves no colour spare for
# meaning -- so the three grounding verdicts get the only hues on the page,
# kept low-chroma so they read as annotation rather than decoration.
PAGE = """<!doctype html>
<html lang="en" data-theme="light"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>sargam</title>
<meta name="color-scheme" content="light dark">
<meta name="theme-color" content="#ffffff" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#0b0b0c" media="(prefers-color-scheme: dark)">
<script>
  // Before first paint, or the page flashes the wrong theme.
  (function(){try{
    var s=localStorage.getItem('theme');
    var t=s||(window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light');
    document.documentElement.setAttribute('data-theme',t);
  }catch(e){}})();
</script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#ffffff; --bg-elev:#ffffff; --bg-soft:#f7f7f8;
  --text:#0e0e10; --text-soft:#3d3d42; --muted:#6a6a70; --faint:#9b9ba2;
  --border:#e7e7ea; --border-strong:#d6d6da;
  --shadow:0 1px 2px rgba(10,10,12,.04), 0 10px 30px rgba(10,10,12,.05);
  --radius:14px; --radius-sm:10px; --radius-pill:999px;
  --header-bg:rgba(255,255,255,.72);
  --maxw:1080px; --t:180ms cubic-bezier(.4,0,.2,1);
  --ok:#2f6f4f; --warn:#8a6d2f; --bad:#9a3b30;
  --warn-soft:rgba(138,109,47,.10); --bad-soft:rgba(154,59,48,.10);
}
[data-theme="dark"]{
  --bg:#0b0b0c; --bg-elev:#141417; --bg-soft:#131316;
  --text:#f3f3f5; --text-soft:#cfcfd4; --muted:#9a9aa1; --faint:#6c6c72;
  --border:#26262b; --border-strong:#36363d;
  --shadow:0 1px 2px rgba(0,0,0,.5), 0 10px 30px rgba(0,0,0,.35);
  --header-bg:rgba(11,11,12,.7);
  --ok:#6fbf95; --warn:#d2ae63; --bad:#e08a7d;
  --warn-soft:rgba(210,174,99,.12); --bad-soft:rgba(224,138,125,.12);
}
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
 background:var(--bg);color:var(--text);line-height:1.65;font-size:16px;
 -webkit-font-smoothing:antialiased;-moz-osx-font-smoothing:grayscale;
 text-rendering:optimizeLegibility;
 padding-bottom:env(safe-area-inset-bottom,0px)}
::selection{background:var(--text);color:var(--bg)}
a{color:inherit}
img,svg{display:block;max-width:100%}
:focus-visible{outline:2px solid var(--text-soft);outline-offset:2px;border-radius:3px}
.sprite{position:absolute;width:0;height:0;overflow:hidden}

.site-header{position:sticky;top:env(safe-area-inset-top,0px);z-index:50;
 background:var(--header-bg);-webkit-backdrop-filter:saturate(170%) blur(12px);
 backdrop-filter:saturate(170%) blur(12px);border-bottom:1px solid var(--border)}
.bar{max-width:var(--maxw);margin:0 auto;padding:.7rem 1.5rem;display:flex;
 align-items:center;gap:.9rem;flex-wrap:wrap}
.wordmark{font-weight:600;font-size:.95rem;letter-spacing:-.01em;
 text-decoration:none;display:inline-flex;align-items:center;gap:.5rem}
.wordmark .icon{width:15px;height:15px;color:var(--muted)}
.stat{color:var(--muted);font-size:.8rem}
.stat b{color:var(--text);font-weight:500;font-variant-numeric:tabular-nums}
.spacer{flex:1}

.icon-btn{display:inline-grid;place-items:center;width:32px;height:32px;
 border:1px solid var(--border);border-radius:var(--radius-sm);
 background:var(--bg-elev);color:var(--muted);cursor:pointer;
 transition:color var(--t),background var(--t),border-color var(--t)}
.icon-btn:hover{color:var(--text);background:var(--bg-soft);border-color:var(--border-strong)}
.icon-btn .icon{width:16px;height:16px}
.theme-toggle .icon-moon{display:block}
.theme-toggle .icon-sun{display:none}
[data-theme="dark"] .theme-toggle .icon-moon{display:none}
[data-theme="dark"] .theme-toggle .icon-sun{display:block}

.btn{display:inline-flex;align-items:center;gap:.5rem;padding:.52rem .95rem;
 font-size:.875rem;font-weight:500;font-family:inherit;line-height:1;
 text-decoration:none;color:var(--text);background:var(--bg-elev);
 border:1px solid var(--border-strong);border-radius:var(--radius-sm);
 cursor:pointer;transition:background var(--t),border-color var(--t),transform var(--t)}
.btn:hover{background:var(--bg-soft);border-color:var(--text-soft);transform:translateY(-1px)}
.btn:active{transform:translateY(0)}
.btn .icon{width:15px;height:15px;color:var(--muted)}
.btn-solid{background:var(--text);border-color:var(--text);color:var(--bg)}
.btn-solid .icon{color:var(--bg)}
.btn-solid:hover{background:var(--text-soft);border-color:var(--text-soft);color:var(--bg)}
.btn-sm{padding:.36rem .7rem;font-size:.8rem}

main{max-width:var(--maxw);margin:0 auto;padding:1.5rem;
 display:grid;grid-template-columns:minmax(230px,.85fr) minmax(0,2fr);
 gap:1.25rem;align-items:start}
@media(max-width:860px){main{grid-template-columns:1fr;padding:1.25rem 1rem}
 .side{order:2}}

.card{background:var(--bg-elev);border:1px solid var(--border);
 border-radius:var(--radius);padding:1.15rem;box-shadow:var(--shadow);min-width:0}
.card+.card{margin-top:1.25rem}
.section-head{display:flex;align-items:center;gap:.5rem;margin-bottom:.9rem}
.section-head h2{font-size:.72rem;letter-spacing:.09em;text-transform:uppercase;
 color:var(--muted);font-weight:600}
.section-head .icon{width:14px;height:14px;color:var(--faint)}

.ev{display:flex;gap:.7rem;padding:.4rem 0;border-bottom:1px solid var(--border);
 font-size:.875rem;line-height:1.5}
.ev:last-child{border-bottom:0}
.yr{color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap;
 min-width:5.2rem;font-size:.8rem;padding-top:.08rem}
.ev.loose .yr{color:var(--warn)}
.ev-sum{color:var(--text-soft)}
details.ev-d{margin:0;border-bottom:1px solid var(--border)}
details.ev-d:last-child{border-bottom:0}
details.ev-d>summary.ev{border-bottom:0;font-size:.875rem;color:inherit;cursor:pointer}
details.ev-d>summary.ev::before{display:none}
.n-ans{margin-left:auto;align-self:center;font-size:.66rem;color:var(--faint);
 border:1px solid var(--border);border-radius:var(--radius-pill);padding:0 .4rem;
 font-variant-numeric:tabular-nums}
.answers{list-style:none;margin:0 0 .5rem;padding:0;font-size:.78rem;color:var(--muted)}
.answers li{display:flex;justify-content:space-between;gap:.7rem;padding:.25rem 0;
 align-items:baseline}
.clash{border:1px solid var(--warn);background:var(--warn-soft);
 border-radius:var(--radius-sm);padding:.65rem .8rem;margin-bottom:.9rem;font-size:.82rem}
.clash p{margin:0 0 .35rem;color:var(--text-soft);line-height:1.5}
.clash .answers{margin:0}
.clash-card{border-color:var(--warn)}
.clash-card .src{margin:0 0 .8rem}
.blockers li{align-items:center;padding:.5rem 0;border-top:1px solid var(--border)}
.blockers b{font-weight:500;color:var(--text-soft)}
.blockers small{color:var(--faint)}
.blockers .btn{white-space:nowrap;flex:none}
.ev-d .answers{border-left:2px solid var(--border);padding-left:.7rem;margin-left:.15rem}

.para{border:1px solid var(--border);border-radius:var(--radius-sm);
 padding:1rem 1.05rem;margin-bottom:.9rem;background:var(--bg)}
.para:last-child{margin-bottom:0}
.para.frozen{border-color:var(--border-strong)}
.chap{font-size:.7rem;letter-spacing:.08em;text-transform:uppercase;
 color:var(--faint);margin-bottom:.55rem;display:flex;align-items:center;gap:.45rem}
.prose{color:var(--text-soft);line-height:1.75}
.s-inferred{border-bottom:1.5px dotted var(--warn);background:var(--warn-soft)}
.s-unsupported{background:var(--bad-soft);text-decoration:line-through;
 text-decoration-color:var(--bad)}
.s-unchecked{border-bottom:1.5px dotted var(--faint)}
.meta{margin-top:.8rem;padding-top:.7rem;border-top:1px solid var(--border);
 font-size:.78rem;color:var(--muted);display:flex;gap:.7rem;flex-wrap:wrap;
 align-items:center}
.tag{font-size:.68rem;letter-spacing:.04em;padding:.1rem .5rem;
 border-radius:var(--radius-pill);border:1px solid var(--border-strong);
 color:var(--muted);text-transform:uppercase;font-weight:500}
.tag.w{color:var(--warn);border-color:var(--warn)}
details{margin-top:.6rem}
summary{cursor:pointer;font-size:.78rem;color:var(--muted);list-style:none}
summary::-webkit-details-marker{display:none}
summary::before{content:"\\203A";display:inline-block;margin-right:.4rem;
 transition:transform var(--t)}
details[open] summary::before{transform:rotate(90deg)}
.src{margin-top:.55rem;padding:.7rem .8rem;background:var(--bg-soft);
 border-radius:var(--radius-sm);font-size:.82rem;white-space:pre-wrap;
 color:var(--text-soft)}
.src b{color:var(--faint);font-weight:500;font-size:.72rem}

.q{background:var(--bg-elev);border:1px solid var(--border-strong);
 border-radius:var(--radius);padding:1.15rem;margin-bottom:1.25rem;
 box-shadow:var(--shadow)}
.q p.prompt{margin:0 0 .9rem;font-size:1rem;font-weight:500;line-height:1.5}
.opt{display:flex;width:100%;text-align:left;margin-bottom:.45rem;
 justify-content:space-between}
.opt:last-of-type{margin-bottom:0}
.why{font-size:.78rem;color:var(--muted)}
.opt kbd{font:inherit;font-size:.68rem;color:var(--faint);border:1px solid var(--border);
 border-radius:4px;padding:0 .3rem;margin-right:.55rem;font-variant-numeric:tabular-nums}
.typed{display:flex;gap:.45rem;margin-top:.7rem}
.typed input{flex:1;min-width:0;font:inherit;font-size:.85rem;padding:.42rem .7rem;
 border:1px solid var(--border-strong);border-radius:var(--radius-sm);
 background:var(--bg);color:var(--text)}
.typed input::placeholder{color:var(--faint)}
.q-foot{display:flex;justify-content:space-between;align-items:center;
 gap:.4rem .7rem;margin-top:.75rem;flex-wrap:wrap}
.q-foot>span:last-child{white-space:nowrap;font-size:.78rem;color:var(--faint)}
.link{font:inherit;font-size:.78rem;color:var(--muted);background:none;border:0;
 padding:0;cursor:pointer;text-decoration:underline;text-underline-offset:2px;
 white-space:nowrap}
.link:hover{color:var(--text)}
@media (hover:none) and (pointer:coarse){.opt kbd{display:none}}

.keybar{background:var(--bg-elev);border:1px solid var(--border);
 border-radius:var(--radius);padding:.9rem 1.05rem;margin-bottom:1.25rem;
 display:flex;gap:.6rem;align-items:center;flex-wrap:wrap;font-size:.85rem;
 box-shadow:var(--shadow)}
.keybar input{font:inherit;font-size:.85rem;padding:.45rem .7rem;
 border:1px solid var(--border-strong);border-radius:var(--radius-sm);
 background:var(--bg);color:var(--text);min-width:13rem;flex:1}
.keybar input::placeholder{color:var(--faint)}
.keybar-title{flex-basis:100%;font-weight:600;font-size:.88rem}
.keybar-title small{font-weight:400;color:var(--faint);margin-left:.4rem}
.keybar .note a{color:var(--text-soft);text-underline-offset:2px}
.keybar .note{color:var(--muted);font-size:.78rem;flex-basis:100%;margin:0;
 line-height:1.55}

textarea#capture{width:100%;font:inherit;font-size:.9rem;line-height:1.6;
 padding:.7rem .85rem;border:1px solid var(--border-strong);
 border-radius:var(--radius-sm);background:var(--bg);color:var(--text);
 resize:vertical;min-height:4.6rem}
textarea#capture::placeholder{color:var(--faint)}
textarea#capture:disabled{opacity:.6}
.capture-row{display:flex;align-items:center;gap:.7rem;margin-top:.7rem;
 flex-wrap:wrap}
.capture-row .note{color:var(--muted);font-size:.78rem;flex:1;min-width:12rem;
 margin:0;line-height:1.5}
.notice{border:1px solid var(--warn);border-radius:var(--radius);
 padding:.8rem 1.05rem;margin-bottom:1.25rem;font-size:.85rem;
 background:var(--warn-soft);display:flex;gap:.7rem;align-items:center}
.notice .close{margin-left:auto;cursor:pointer;color:var(--muted);
 background:none;border:0;font:inherit;font-size:1.1rem;line-height:1;padding:0}
.empty{color:var(--muted);font-size:.85rem}

.meter+.meter,.legend+.meter{margin-top:.95rem}
.meter-head{display:flex;justify-content:space-between;align-items:baseline;
 font-size:.82rem;color:var(--text-soft);margin-bottom:.35rem;gap:.5rem}
.meter-head b{font-weight:600;color:var(--text);font-variant-numeric:tabular-nums}
.track{display:flex;height:6px;border-radius:var(--radius-pill);
 background:var(--bg-soft);overflow:hidden;border:1px solid var(--border)}
.track span{display:block;height:100%}
.fill{background:var(--text-soft)}
.v-supported{background:var(--ok)} .v-inferred{background:var(--warn)}
.v-unsupported{background:var(--bad)} .v-unchecked{background:var(--border-strong)}
.st-extract{background:var(--text)} .st-render{background:var(--muted)}
.st-ground{background:var(--faint)}
.legend{display:flex;gap:.2rem .8rem;flex-wrap:wrap;margin-top:.45rem;font-size:.74rem;
 color:var(--muted)}
.legend i{display:inline-block;width:7px;height:7px;border-radius:2px;
 margin-right:.35rem;vertical-align:.05rem}
.decades{display:flex;align-items:flex-end;gap:4px;height:54px;margin-top:.3rem}
.decades div{flex:1;display:flex;flex-direction:column;align-items:center;
 justify-content:flex-end;height:100%;min-width:0}
.decades .bar-v{width:100%;background:var(--text-soft);border-radius:3px 3px 0 0;
 min-height:2px}
.decades .bar-v.zero{background:var(--border-strong)}
.decades small{font-size:.66rem;color:var(--faint);margin-top:.25rem;
 font-variant-numeric:tabular-nums}
.big{font-size:1.35rem;font-weight:600;letter-spacing:-.01em;
 font-variant-numeric:tabular-nums}
.sub{font-size:.78rem;color:var(--muted)}

.decade-head{font-size:.7rem;letter-spacing:.08em;text-transform:uppercase;
 color:var(--faint);margin:.9rem 0 .15rem;font-weight:600}
.decade-head:first-child{margin-top:0}
.to-place{margin-top:.9rem;border-top:1px solid var(--border);padding-top:.6rem}
.to-place summary{font-size:.8rem;color:var(--warn)}
.q-head{display:flex;justify-content:space-between;align-items:center;
 margin-bottom:.6rem;font-size:.72rem;letter-spacing:.08em;
 text-transform:uppercase;color:var(--muted);font-weight:600}

.seg[hidden]{display:none}
.seg{display:inline-flex;border:1px solid var(--border-strong);
 border-radius:var(--radius-sm);overflow:hidden;margin-left:auto}
.seg button{font:inherit;font-size:.76rem;padding:.28rem .7rem;border:0;
 background:var(--bg-elev);color:var(--muted);cursor:pointer}
.seg button+button{border-left:1px solid var(--border-strong)}
.seg button[aria-pressed="true"]{background:var(--text);color:var(--bg)}
.chapter{margin-top:1.6rem}
.chapter:first-child{margin-top:.2rem}
.chapter h3{font-size:1.05rem;font-weight:600;letter-spacing:-.01em;
 margin-bottom:.7rem;display:flex;align-items:baseline;gap:.6rem}
.chapter h3 small{font-size:.74rem;font-weight:400;color:var(--faint)}
.reading p{color:var(--text-soft);line-height:1.85;margin-bottom:1rem;
 font-size:1.02rem;max-width:40rem}
.reading p:last-child{margin-bottom:0}
.welcome{margin-bottom:1.25rem}
.welcome h2{font-size:1.2rem;font-weight:600;letter-spacing:-.01em;margin-bottom:.5rem}
.welcome>p{color:var(--text-soft);font-size:.92rem;line-height:1.7;max-width:38rem}
.steps{list-style:none;padding:0;margin:1rem 0 0;display:grid;gap:.7rem;
 grid-template-columns:repeat(auto-fit,minmax(11rem,1fr));counter-reset:step}
.steps li{counter-increment:step;font-size:.82rem;color:var(--muted);line-height:1.55;
 padding:.75rem .85rem;border:1px solid var(--border);border-radius:var(--radius-sm);
 background:var(--bg-soft)}
.steps li::before{content:counter(step);display:block;font-weight:600;font-size:.72rem;
 color:var(--faint);margin-bottom:.2rem}
.steps b{display:block;color:var(--text);font-weight:600;margin-bottom:.1rem}
.prompts{display:flex;flex-wrap:wrap;gap:.4rem;margin-top:.75rem;align-items:center}
.prompts>span{font-size:.74rem;color:var(--faint);margin-right:.15rem}
.chip{font:inherit;font-size:.76rem;padding:.25rem .65rem;cursor:pointer;
 border:1px solid var(--border-strong);border-radius:var(--radius-pill);
 background:var(--bg);color:var(--text-soft);transition:border-color var(--t)}
.chip:hover{border-color:var(--text-soft);color:var(--text)}
.example{position:relative;opacity:.55}
.example-label{margin-bottom:.9rem}
.next-step{text-align:center;padding:1.6rem 1rem}
.next-step p{color:var(--muted);font-size:.88rem;margin-bottom:1rem;line-height:1.6}
body.out main>div,body.out #recompile{display:none}
.landing{grid-column:1/-1;max-width:46rem;margin:0 auto;width:100%}
.landing-hero{text-align:center;padding:2.5rem 0 1.5rem}
.landing-hero h1{font-size:2rem;font-weight:600;letter-spacing:-.025em;line-height:1.2;
 margin-bottom:.9rem}
.landing-hero .lead{color:var(--text-soft);font-size:1.02rem;line-height:1.7;
 max-width:36rem;margin:0 auto 1.6rem}
.landing-hero .fine{margin-top:1rem;font-size:.8rem;color:var(--muted)}
.landing-hero .fine a{color:var(--muted);text-underline-offset:2px}
.landing .steps{margin:0 0 1.25rem}
.landing .card .reading p{color:var(--muted)}
@media(max-width:860px){.landing-hero h1{font-size:1.6rem}.landing-hero{padding-top:1.5rem}}
.err{color:var(--bad);font-size:.82rem;margin-bottom:1rem}
#who{font-size:.8rem;color:var(--muted)}
#toast{position:fixed;left:50%;transform:translateX(-50%) translateY(.5rem);
 bottom:calc(1.25rem + env(safe-area-inset-bottom,0px));background:var(--text);
 color:var(--bg);padding:.5rem 1rem;border-radius:var(--radius-pill);
 font-size:.82rem;opacity:0;transition:opacity var(--t),transform var(--t);
 pointer-events:none;z-index:80;box-shadow:var(--shadow)}
#toast.on{opacity:1;transform:translateX(-50%) translateY(0)}
</style></head><body>
<svg class="sprite" aria-hidden="true">
 <symbol id="i-sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/></symbol>
 <symbol id="i-moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></symbol>
 <symbol id="i-arrow-left" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m12 19-7-7 7-7"/><path d="M19 12H5"/></symbol>
 <symbol id="i-clock" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/></symbol>
 <symbol id="i-book-open" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 7v14"/><path d="M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z"/></symbol>
 <symbol id="i-pen" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/></symbol>
 <symbol id="i-chart" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="M7 16v-3"/><path d="M12 16V8"/><path d="M17 16v-6"/></symbol>
 <symbol id="i-gauge" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/></symbol>
 <symbol id="i-refresh" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/></symbol>
</svg>

<header class="site-header">
  <div class="bar">
    <a class="wordmark" href="/projects.html"><svg class="icon"><use href="#i-arrow-left"/></svg>sargam</a>
    <span class="stat" id="stats"></span>
    <span class="spacer"></span>
    <span id="who"></span>
    <button class="btn btn-sm" id="recompile" onclick="compile()">
      <svg class="icon"><use href="#i-refresh"/></svg>Recompile</button>
    <button class="icon-btn theme-toggle" id="theme" aria-label="Switch theme">
      <svg class="icon icon-moon"><use href="#i-moon"/></svg>
      <svg class="icon icon-sun"><use href="#i-sun"/></svg>
    </button>
  </div>
</header>

<main>
  <section class="landing" id="landing" hidden></section>
  <div class="side" style="min-width:0">
    <section class="card" id="progress-card" hidden>
      <div class="section-head"><svg class="icon"><use href="#i-chart"/></svg><h2>Your memoir so far</h2></div>
      <div id="progress"></div>
    </section>
    <section class="card">
      <div class="section-head"><svg class="icon"><use href="#i-clock"/></svg><h2>Timeline</h2></div>
      <div id="timeline"></div>
    </section>
    <section class="card" id="usage-card" hidden>
      <div class="section-head"><svg class="icon"><use href="#i-gauge"/></svg><h2>Model usage</h2></div>
      <div id="usage"></div>
    </section>
  </div>
  <div style="min-width:0">
    <div id="notice"></div>
    <div id="welcome"></div>
    <section class="card" style="margin-bottom:1.25rem">
      <div class="section-head"><svg class="icon"><use href="#i-pen"/></svg>
        <h2>Add a memory</h2></div>
      <textarea id="capture" rows="3" placeholder="Whatever you remember, in whatever order it comes out. Dates if you have them, &quot;a couple of years before&quot; if you don't."></textarea>
      <div class="capture-row">
        <span class="note" id="capture-note">Written down first, understood
        second. Nothing you type is lost if the rest fails.</span>
        <button class="btn btn-sm btn-solid" onclick="capture()">Add</button>
      </div>
      <div class="prompts" id="prompts"></div>
    </section>
    <div id="keybar"></div>
    <div id="clash"></div>
    <div id="question"></div>
    <section class="card">
      <div class="section-head"><svg class="icon"><use href="#i-book-open"/></svg><h2>Manuscript</h2>
        <span class="seg" role="group" aria-label="Manuscript view">
          <button id="view-read" onclick="setView('read')">Read</button>
          <button id="view-review" onclick="setView('review')">Review</button>
        </span></div>
      <div id="paras"></div>
    </section>
    <div id="account"></div>
  </div>
</main>
<div id="toast"></div>

<script>
let S=null, ME=null;
const _b=window.__SARGAM_BASE__||'';
const BASE=_b.endsWith('/')?_b.slice(0,-1):_b;
const esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

(function(){
 var root=document.documentElement, t=document.getElementById('theme');
 t.addEventListener('click',function(){
  var n=root.getAttribute('data-theme')==='dark'?'light':'dark';
  root.setAttribute('data-theme',n);
  try{localStorage.setItem('theme',n);}catch(e){}
 });
})();

function toast(m){const t=document.getElementById('toast');t.textContent=m;
 t.classList.add('on');setTimeout(()=>t.classList.remove('on'),1900);}
async function post(path,body){
 const r=await fetch(BASE+path,{method:'POST',headers:{'content-type':'application/json'},
  body:JSON.stringify(body||{})});return r.json();}
async function postStatus(path,body){
 const r=await fetch(BASE+path,{method:'POST',
  headers:{'content-type':'application/json'},body:JSON.stringify(body||{})});
 let j={}; try{j=await r.json();}catch(e){}
 return {status:r.status, body:j};}

const ERRORS={
 closed:'That account is not on the list for this site, so it was not signed in.',
 unverified:'That Google account has no verified email address.',
 signin:'Sign-in did not complete. Please try again.'
};
function takeError(){
 const p=new URLSearchParams(location.search), err=p.get('error');
 if(!err) return null;
 // Cleared from the address bar so a refresh does not repeat the message.
 p.delete('error');
 const q=p.toString();
 history.replaceState({},'',location.pathname+(q?'?'+q:''));
 return ERRORS[err]||ERRORS.signin;
}
function showNotice(msg){
 const n=document.getElementById('notice');
 if(!n) return;
 if(!msg){n.innerHTML='';return;}
 n.innerHTML=`<div class="notice"><span>${esc(msg)}</span>
   <button class="close" onclick="showNotice(null)" aria-label="Dismiss">&times;</button></div>`;
}
async function load(quiet){
 // Read before anything awaits: a refused sign-in has to be reported whether
 // or not the browser still holds a valid session for a different account.
 const err=quiet?null:takeError();
 const r=await fetch(BASE+'/api/state');
 if(r.status===401){signedOut(err);return;}
 S=await r.json();
 try{ME=await(await fetch(BASE+'/api/me')).json();}catch(e){ME=null;}
 draw();
 showNotice(err);
}

function signedOut(msg){
 msg=msg||'';
 // Signed out, the controls of the app do nothing but fail, so they go and a
 // page that says what this is takes their place.
 document.body.classList.add('out');
 const land=document.getElementById('landing'); land.hidden=false;
 land.innerHTML=`<div class="landing-hero"><h1>Tell your life in any order.</h1>
   <p class="lead">Write down whatever you remember, as it comes back. sargam works out
   when each thing happened, asks when it cannot tell, and gives it back as a book,
   in order, with every sentence traced to your own words.</p>
   ${msg?`<p class="err">${esc(msg)}</p>`:''}
   <a class="btn btn-solid" href="${BASE}/auth/login">Continue with Google</a>
   <p class="fine">${window.__SARGAM_INVITE__?'Open to invited testers for now. ':''}<a href="${BASE}/privacy">What is kept, and where</a></p></div>
  <ol class="steps">
   <li><b>Add memories</b>A sentence or a page, in any order. &ldquo;The summer before college&rdquo; is a date.</li>
   <li><b>Answer a few questions</b>When something cannot be placed, or a name is unclear, you get a quick choice.</li>
   <li><b>Read your book</b>Chapters in order. Export it, or delete everything, whenever you like.</li>
  </ol>
  <section class="card"><div class="example-label"><span class="tag">Example</span></div>
   <div class="reading">`+EXAMPLE.map(([t,p],i)=>`<section class="chapter">
   <h3>Chapter ${i+1} <small>${t}</small></h3><p>${p}</p></section>`).join('')+`</div></section>`;
}

function keyBar(){
 if(!ME||!ME.signed_in||ME.single_user||!ME.can_store_keys) return '';
 if(ME.has_key) return `<div class="keybar">
   <span>Anthropic key <b>${esc(ME.hint)}</b></span>
   <span class="spacer"></span>
   <button class="btn btn-sm" onclick="clearKey()">Remove</button></div>`;
 return `<div class="keybar">
   <span class="keybar-title">Read with Claude <small>optional</small></span>
   <p class="note">Without a key, sargam reads your memories with simple rules: it
   catches stated years and some relative dates, asks more questions, and writes
   plain prose. With your own Anthropic key, Claude reads each memory closely,
   so it should place more by itself and ask you less, and it writes the book
   as real prose. You pay Anthropic directly for
   what it uses, and <i>Model usage</i> shows the running cost. Your memories are
   then sent to Anthropic&rsquo;s API (<a href="${BASE}/privacy">details</a>).
   Make a key at <a href="https://console.anthropic.com/settings/keys" target="_blank"
   rel="noopener">console.anthropic.com</a>.</p>
   <input id="apikey" type="password" autocomplete="off" placeholder="sk-ant-...">
   <button class="btn btn-sm btn-solid" onclick="saveKey()">Save key</button>
   <p class="note">Stored encrypted, checked before it is saved, and used only for
   your own memoir. Remove it any time.</p></div>`;
}

let VIEW='read';
try{VIEW=localStorage.getItem('sargam-view')||'read';}catch(e){}
function setView(v){VIEW=v;try{localStorage.setItem('sargam-view',v);}catch(e){}
 if(S) drawManuscript();}
const pct=(a,b)=>b?Math.round(100*a/b):0;
const plural=(n,w)=>`${n} ${w}${n===1?'':'s'}`;

function draw(){
 const p=S.pending,c=S.counts;
 document.getElementById('stats').innerHTML=
  `<b>${S.events.length}</b> events &middot; <b>${S.paragraphs.length}</b> paragraphs`
  +(p.flagged?` &middot; <b>${p.flagged}</b> flagged`:'')
  +(c.unsupported?` &middot; <b style="color:var(--bad)">${c.unsupported}</b> unsupported`:'');
 document.getElementById('who').innerHTML=(ME&&ME.signed_in&&!ME.single_user)
  ?`${esc(ME.email||ME.name||'')} &nbsp;<a href="${BASE}/auth/logout">Sign out</a>`:'';
 drawWelcome(); drawPrompts();
 drawProgress(); drawTimeline(); drawUsage(); drawClash(); drawQuestion(); drawManuscript();
 document.getElementById('keybar').innerHTML=keyBar();
 document.getElementById('account').innerHTML=accountBar();
}

function meter(label,value,bar){
 return `<div class="meter"><div class="meter-head"><span>${label}</span>${value}</div>
  <div class="track">${bar}</div></div>`;}
function seg(cls,n,total,title){
 return n?`<span class="${cls}" style="width:${100*n/total}%" title="${esc(title)}"></span>`:'';}

function drawProgress(){
 const g=S.progress, card=document.getElementById('progress-card');
 card.hidden=!g.events;
 if(!g.events) return;
 const v=g.verdicts, nv=v.supported+v.inferred+v.unsupported+v.unchecked;
 const q=g.questions, nq=q.answered+q.left;
 let h=`<div class="meter"><div class="big">${pct(g.placed,g.events)}%</div>
   <div class="sub">of ${plural(g.events,'event')} placed in time, from ${g.fragments} ${g.fragments===1?'memory':'memories'}</div></div>`;
 h+=meter('Placed in time',`<b>${g.placed} / ${g.events}</b>`,
   seg('fill',g.placed,g.events,'placed'));
 if(nv){
  h+=meter('Prose backed by your words',`<b>${pct(v.supported,nv)}%</b>`,
    ['supported','inferred','unsupported','unchecked'].map(k=>
     seg('v-'+k,v[k],nv,`${k}: ${v[k]}`)).join(''));
  h+=`<div class="legend">`+[['supported','backed'],['inferred','inferred'],
    ['unsupported','removed'],['unchecked','unchecked']].filter(([k])=>v[k]).map(([k,l])=>
    `<span><i class="v-${k}"></i>${l} ${pct(v[k],nv)}%</span>`).join('')+`</div>`;
 }
 if(nq) h+=meter('Questions answered',`<b>${q.answered} / ${nq}</b>`,
   seg('fill',q.answered,nq,'answered'));
 if(q.skipped) h+=`<div class="legend">${plural(q.skipped,'question')} skipped
   <button class="link" onclick="unskip()">Ask again</button></div>`;
 if(g.decades.length){
  const most=Math.max(...g.decades.map(d=>d.events));
  h+=`<div class="meter"><div class="meter-head"><span>Events by decade</span></div>
   <div class="decades">`+g.decades.map(d=>`<div title="${d.decade}s: ${plural(d.events,'event')}">
    <span class="bar-v ${d.events?'':'zero'}" style="height:${d.events?Math.max(8,100*d.events/most):4}%"></span>
    <small>&rsquo;${String(d.decade).slice(2)}</small></div>`).join('')+`</div></div>`;
 }
 document.getElementById('progress').innerHTML=h;
}

function drawTimeline(){
 const el=document.getElementById('timeline');
 if(!S.events.length){el.innerHTML='<p class="empty">Events appear here, in order, as you add memories.</p>';return;}
 const row=e=>{
  const body=`<span class="yr">${esc(e.year)}</span><span class="ev-sum">${esc(e.summary)}</span>`;
  if(!e.answers.length) return `<div class="ev ${e.loose?'loose':''}">${body}</div>`;
  // Events placed by an answer open to show those answers, each one undoable.
  return `<details class="ev-d"><summary class="ev ${e.loose?'loose':''}">${body}
    <span class="n-ans" title="placed by your answers">${e.answers.length}</span></summary>
    ${answerList(e.answers)}</details>`;
 };
 const placed=S.events.filter(e=>!e.loose), loose=S.events.filter(e=>e.loose);
 let h='', last=null;
 for(const e of placed){
  if(e.decade!==last){h+=`<div class="decade-head">${e.decade}s</div>`;last=e.decade;}
  h+=row(e);
 }
 if(!placed.length) h+='<p class="empty">Nothing has a date yet. Answer a question, or mention a year.</p>';
 if(loose.length) h+=`<details class="to-place"${placed.length?'':' open'}>
   <summary>To place (${loose.length})</summary>${loose.map(row).join('')}</details>`;
 el.innerHTML=h;
}

function drawUsage(){
 const u=S.usage, all=u.all.all, card=document.getElementById('usage-card');
 card.hidden=!all&&!(ME&&ME.can_store_keys);
 if(card.hidden) return;
 if(!all){document.getElementById('usage').innerHTML=`<p class="empty">No model calls yet.
   ${ME&&ME.has_key?'':'Without a key, sargam runs entirely offline and costs nothing.'}</p>`;return;}
 const money=d=>d==null?'':`$${d<0.01?d.toFixed(4):d.toFixed(2)}`;
 const tok=n=>n>=1e6?(n/1e6).toFixed(1)+'M':n>=1e3?(n/1e3).toFixed(1)+'k':String(n);
 const cost=t=>money(t.dollars)||tok(t.input+t.output)+' tokens';
 const m=u.month;
 const stages=['extract','render','ground'].filter(k=>u.all[k]);
 const tot=stages.reduce((a,k)=>a+u.all[k].input+u.all[k].output,0);
 const label={extract:'Reading memories',render:'Writing prose',ground:'Checking prose'};
 let h=`<div class="meter"><div class="big">${m?cost(m):'$0'}</div>
   <div class="sub">this month${m?`, ${plural(m.calls,'call')}`:''} &middot; ${cost(all)} all time</div></div>`;
 h+=meter('Where it went',`<b>${tok(tot)} tokens</b>`,
   stages.map(k=>seg('st-'+k,u.all[k].input+u.all[k].output,tot,label[k])).join(''));
 h+=`<div class="legend">`+stages.map(k=>{const t=u.all[k];
   return `<span title="${plural(t.calls,'call')}, ${tok(t.input)} in, ${tok(t.output)} out"><i class="st-${k}"></i>${label[k]} ${pct(t.input+t.output,tot)}%</span>`;}).join('')+`</div>`;
 document.getElementById('usage').innerHTML=h;
}

const STARTERS=[
 ['Where you were born','I was born in '],
 ['Your earliest memory','The earliest thing I remember is '],
 ['The house you grew up in','The house I grew up in '],
 ['A teacher you remember','There was a teacher who '],
 ['Leaving home','When I first left home, '],
 ['A first job','My first job was '],
 ['Someone you met','I met someone who changed things: '],
 ['A year that changed things','The year everything changed was '],
];
let PROMPTS=[];
function drawWelcome(){
 const el=document.getElementById('welcome');
 if(S.progress.fragments){el.innerHTML='';return;}
 el.innerHTML=`<section class="card welcome"><h2>Tell it in any order</h2>
  <p>Write down whatever you remember, as it comes back to you. sargam works out
  when each thing happened, asks you when it cannot tell, and keeps your memories
  as a book in the order they happened.</p>
  <ol class="steps">
   <li><b>Add memories</b>A sentence or a page. Dates help but are not needed: &ldquo;the summer before college&rdquo; works.</li>
   <li><b>Answer a few questions</b>When something cannot be placed, or a name is unclear, you get a quick choice.</li>
   <li><b>Read your book</b>Chapters in order, and every sentence traces back to your own words.</li>
  </ol></section>`;
}
function drawPrompts(){
 const g=S.progress, out=[];
 // Empty decades inside the span come first: they are the gaps in the story.
 for(const d of g.decades.filter(d=>!d.events).slice(0,2))
  out.push([`The ${d.decade}s`,`In the ${d.decade}s, `]);
 const k=g.fragments%STARTERS.length;
 PROMPTS=out.concat(STARTERS.slice(k),STARTERS.slice(0,k)).slice(0,4);
 document.getElementById('prompts').innerHTML=`<span>${g.fragments?'Need a prompt?':'Start with'}</span>`
  +PROMPTS.map((p,i)=>`<button class="chip" onclick="startWith(${i})">${esc(p[0])}</button>`).join('');
}
function startWith(i){
 const el=document.getElementById('capture'), t=PROMPTS[i][1], cur=el.value.trim();
 el.value=cur?cur+String.fromCharCode(10,10)+t:t;
 el.focus(); el.setSelectionRange(el.value.length,el.value.length);
}
const EXAMPLE=[['1962 to 1970','I was born in Nagpur in 1962, the youngest of three. The house on Dhantoli Road had a neem tree we were forbidden to climb, and all of us climbed it.'],
 ['1979 to 1984','I left for Pune in the summer of 1979 with one trunk and a letter of admission. I did not come home again until the monsoon.']];
function emptyManuscript(){
 if(S.events.length) return `<div class="next-step"><p>Your memories are in. Put them
   together into chapters to see the first draft of the book.</p>
   <button class="btn btn-sm btn-solid" onclick="compile()">Compile the book</button></div>`;
 return `<div class="example"><div class="example-label"><span class="tag">Example</span></div>
   <div class="reading">`+EXAMPLE.map(([t,p],i)=>`<section class="chapter">
   <h3>Chapter ${i+1} <small>${t}</small></h3><p>${p}</p></section>`).join('')+`</div></div>`;
}

function drawClash(){
 const c=S.clash, el=document.getElementById('clash');
 if(!c){el.innerHTML='';return;}
 el.innerHTML=`<div class="q clash-card"><div class="q-head"><span>Doesn&rsquo;t add up</span>
   <span>${plural(c.open,'thing')} to settle</span></div>
  <p class="prompt">You wrote that ${esc(c.fact)}, but that does not fit with what is already known.</p>
  <div class="src">${esc(c.wrote)}</div>
  <div id="blockers"><button class="btn btn-sm" onclick="showBlockers(${Number(c.id)})">Show what it clashes with</button></div>
  <div class="q-foot"><span class="why">Nothing you wrote is changed either way.</span>
   <button class="link" onclick="settle(${Number(c.id)},null)">Keep what was there</button></div></div>`;
}
async function showBlockers(id){
 const el=document.getElementById('blockers');
 el.innerHTML='<p class="empty">Working it out&hellip;</p>';
 const r=await post('/api/clash',{conflict_id:id});
 if(!r.ok||!r.blockers.length){
  el.innerHTML='<p class="empty">No single earlier fact is to blame; several together are.</p>';return;}
 el.innerHTML=`<p class="why">Each of these alone is in the way. If one is wrong, the new one takes its place.</p>
  <ul class="answers blockers">`+r.blockers.map(b=>`<li><span><b>${esc(b.fact)}</b><br>
   <small>${b.from==='answer'?'You answered: '+esc(b.text)
     :b.text===S.clash.wrote?'From the same memory':'You wrote: '+esc(b.text)}</small></span>
   <button class="btn btn-sm" onclick="settle(${id},${Number(b.id)})">This is wrong</button></li>`).join('')+`</ul>`;
}
async function settle(id,over){
 const r=await post('/api/settle',{conflict_id:id,overrule:over});
 toast(r.message);await load(true);}

let CLASH=null;   // {event_id, answers}: the last answer that did not fit
function answerList(answers){
 return `<ul class="answers">`+answers.map(a=>`<li><span>${esc(a.label)}</span>
   <button class="link" onclick="retract(${Number(a.id)})">Take back</button></li>`).join('')+`</ul>`;
}
function clash(){
 const q=S.question;
 if(!CLASH||!q||CLASH.event_id!==q.event_id) return '';
 return `<div class="clash"><p>That does not fit with something already known.`
  +(CLASH.answers.length?` If one of your earlier answers was wrong, take it back and answer again:</p>`
    +answerList(CLASH.answers)
   :` It comes from what you wrote, not from an answer, so it cannot be taken back here.</p>`)
  +`</div>`;
}
function drawQuestion(){
 const q=S.question,qd=document.getElementById('question');
 if(!q){qd.innerHTML='';return;}
 const left=S.progress.questions.left;
 const head=`<div class="q-head"><span>${q.kind==='entity'?'Who is this?':'When was this?'}</span>
   <span>${plural(left,'question')} left</span></div>`+clash();
 const key=i=>i<9?`<kbd>${i+1}</kbd>`:'';
 if(q.kind==='placement'&&q.mode==='year'){
  // The year box is the question here, so it leads; the one option is the
  // way out to ordering questions, and is not on a number key.
  qd.innerHTML=`<div class="q">${head}<p class="prompt">${esc(q.prompt)}</p>
   <form class="typed" onsubmit="placeTyped(event)">
     <input id="when" autocomplete="off" aria-label="When was this"
      placeholder="${q.ages?'1985, the 1980s, or age 12':'1985, or the 1980s'}">
     <button class="btn btn-sm btn-solid">Set</button></form>
   <div class="q-foot"><span class="why">${esc(q.rationale||'')}</span>
     <span><button class="link" onclick="answer(0)">${esc(q.options[0].label)}</button>
     &middot; <button class="link" onclick="skipQ()">Skip</button></span></div></div>`;
 }else if(q.kind==='placement'){
  qd.innerHTML=`<div class="q">${head}<p class="prompt">${esc(q.prompt)}</p>`
   +q.options.map((o,i)=>`<button class="btn opt" onclick="answer(${i})">
     <span>${key(i)}${esc(o.label)}</span>${q.guess===i?'<span class="tag">likely</span>':''}</button>`).join('')
   +`<form class="typed" onsubmit="placeTyped(event)">
     <input id="when" autocomplete="off" aria-label="Or type when"
      placeholder="${q.ages?'Or type: 1985, the 1980s, age 12':'Or type: 1985, the 1980s'}">
     <button class="btn btn-sm">Set</button></form>`
   +`<div class="q-foot"><span class="why">${esc(q.rationale||'')}</span>
     <button class="link" onclick="skipQ()">Skip this one</button></div></div>`;
 }else{
  qd.innerHTML=`<div class="q">${head}<p class="prompt">${esc(q.prompt)}</p>`
   +q.options.map((o,i)=>`<button class="btn opt" onclick="bind(${i})">
     <span>${key(i)}${esc(o.label)}</span>${o.n_events?`<span class="tag">${o.n_events}</span>`:''}</button>`).join('')+`</div>`;
 }
}
document.addEventListener('keydown',e=>{
 // Number keys answer the open question, unless someone is typing.
 if(!S||!S.question||e.metaKey||e.ctrlKey||e.altKey) return;
 const t=e.target.tagName;
 if(t==='INPUT'||t==='TEXTAREA'||t==='SELECT') return;
 const i=Number(e.key)-1;
 if(S.question.mode==='year'||!(i>=0&&i<S.question.options.length)) return;
 e.preventDefault();
 (S.question.kind==='placement'?answer:bind)(i);
});

function chaptersOf(paras){
 const out=[];
 for(const pa of paras){
  const last=out[out.length-1];
  if(last&&last.title===pa.chapter) last.paras.push(pa);
  else out.push({title:pa.chapter,paras:[pa]});
 }
 return out;
}
function drawManuscript(){
 document.getElementById('view-read').setAttribute('aria-pressed',VIEW==='read');
 document.getElementById('view-review').setAttribute('aria-pressed',VIEW==='review');
 const el=document.getElementById('paras');
 document.querySelector('.seg').hidden=!S.paragraphs.length;
 if(!S.paragraphs.length){el.innerHTML=emptyManuscript();return;}
 const chs=chaptersOf(S.paragraphs);
 const head=(ch,i)=>`<h3>Chapter ${i+1} <small>${esc(ch.title)}</small></h3>`;
 if(VIEW==='read'){
  // What the manuscript on disk says: removed sentences are left out there too.
  el.innerHTML=`<div class="reading">`+chs.map((ch,i)=>`<section class="chapter">${head(ch,i)}`
   +ch.paras.map(pa=>`<p>${esc(pa.sentences.filter(s=>s.verdict!=='unsupported')
     .map(s=>s.text).join(' '))}</p>`).join('')+`</section>`).join('')+`</div>`;
  return;
 }
 el.innerHTML=chs.map((ch,i)=>`<section class="chapter">${head(ch,i)}`
  +ch.paras.map(pa=>{
  const body=pa.sentences.map(s=>
    `<span class="s-${s.verdict}" title="${esc(s.verdict)}${s.evidence.length?' &larr; '+esc(s.evidence.join(', ')):''}">${esc(s.text)}</span>`).join(' ');
  const srcs=Object.entries(pa.sources).map(([k,v])=>
    `<div class="src"><b>${esc(k)}</b><br>${esc(v)}</div>`).join('');
  return `<div class="para ${pa.frozen?'frozen':''}">
   ${pa.frozen?`<div class="chap"><span class="tag">frozen</span>${pa.dirty?'<span class="tag w">sources changed</span>':''}</div>`:''}
   <div class="prose">${body}</div>
   <div class="meta">
     <button class="btn btn-sm" onclick="freeze('${pa.id}',${!pa.frozen})">${pa.frozen?'Unfreeze':'Freeze'}</button>
     <span>${plural(pa.derived_from.length,'event')}</span>
   </div>
   <details><summary>Sources</summary>${srcs||'<p class="empty">none</p>'}</details>
  </div>`;}).join('')+`</section>`).join('');
}

function accountBar(){
 if(!ME||!ME.signed_in||ME.single_user) return '';
 return `<div class="keybar" style="margin-top:1.25rem;margin-bottom:0">
   <span class="note" style="flex-basis:auto;flex:1;margin:0">Your material is
   yours. Take a copy whenever you like, or remove all of it.</span>
   <a class="btn btn-sm" href="${BASE}/privacy">Privacy</a>
   <a class="btn btn-sm" href="${BASE}/api/export">Export</a>
   <button class="btn btn-sm" onclick="deleteAccount()">Delete account</button>
 </div>`;
}
async function deleteAccount(){
 const phrase='delete everything';
 const said=prompt('This removes your account, every fragment and the whole '
  +'manuscript. It cannot be undone.\\n\\nType \"'+phrase+'\" to confirm:');
 if(said!==phrase){toast('not deleted');return;}
 const r=await postStatus('/api/account/delete',{confirm:phrase});
 if(r.status===200){location.href=BASE+'/';}
 else{toast(r.body.detail||'could not delete');}
}
async function capture(){
 const el=document.getElementById('capture'), text=(el.value||'').trim();
 if(!text){toast('write something first');return;}
 el.disabled=true; toast('reading\u2026');
 const r=await post('/api/add',{text:text});
 el.disabled=false;
 if(r.ok){el.value='';}
 toast(r.message||'added');
 if(r.ok&&r.needs_placement){toast(r.message+' \u2014 '+r.needs_placement+' to place');}
 await load(true);
 el.focus();
}
async function answer(i){const q=S.question;
 const r=await post('/api/answer',{event_id:q.event_id,prompt:q.prompt,
  options:q.options,choice:i});
 CLASH=r.answers?{event_id:q.event_id,answers:r.answers}:null;
 toast(r.message||'recorded');await load(true);}
async function retract(id){
 const r=await post('/api/retract',{answer_id:id});
 if(CLASH) CLASH.answers=CLASH.answers.filter(a=>a.id!==id);
 toast(r.message);await load(true);}
async function placeTyped(ev){ev.preventDefault();
 const el=document.getElementById('when'), text=(el.value||'').trim();
 if(!text){el.focus();return;}
 const r=await post('/api/place',{event_id:S.question.event_id,text:text});
 CLASH=r.answers?{event_id:S.question.event_id,answers:r.answers}:null;
 toast(r.message);
 if(r.ok||CLASH){await load(true);
  const again=document.getElementById('when'); if(again&&!r.ok){again.value=text;again.focus();}}
 else el.focus();}
async function skipQ(){
 const r=await post('/api/skip',{event_id:S.question.event_id});
 toast(r.message); await load(true);}
async function unskip(){const r=await post('/api/unskip',{});
 toast(r.message); await load(true);}
async function bind(i){const q=S.question,o=q.options[i];
 let name=null;
 if(o.entity_id===null){name=prompt('Name?');if(!name)return;}
 await post('/api/entity',{unresolved_id:q.unresolved_id,entity_id:o.entity_id,
  new_name:name});toast('bound');await load(true);}
async function freeze(id,f){await post('/api/freeze',{paragraph_id:id,frozen:f});
 toast(f?'frozen':'unfrozen');await load(true);}
async function saveKey(){
 const el=document.getElementById('apikey'), key=(el.value||'').trim();
 if(!key){toast('paste a key first');return;}
 el.value=''; toast('checking\\u2026');
 const r=await postStatus('/api/key',{api_key:key});
 toast(r.status===200?'key saved':(r.body.detail||'could not save that key'));
 await load(true);}
async function clearKey(){await postStatus('/api/key/clear',{});
 toast('key removed'); await load(true);}
async function compile(){toast('compiling\\u2026');const r=await post('/api/compile',{});
 toast(r.commit?`${r.rendered} rendered, ${r.cached} cached`
   :`${r.cached} cached \\u2014 no change`);await load(true);}
load();
</script></body></html>"""
