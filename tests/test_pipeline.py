"""
Properties of the store and the compiler. Run: python test_pipeline.py

test_timeline.py guards the solver. These guard the things built on top of it,
and the list is chosen the same way -- not "does it produce a book", but the
invariants that, if they broke, would let the system quietly lie to you:

  1. a reloaded network is the same network (point indices survive)
  2. recompiling changes nothing unless an input changed
  3. a frozen paragraph is never rewritten underneath the user
  4. an unsupported sentence never reaches the manuscript
  5. a contradiction is recorded, not raised, and mutates nothing
  6. merging two entities loses no event link
  7. an event with no temporal information renders into the holding section
"""


from __future__ import annotations

import pathlib as _pathlib
import sys as _sys
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "src"))

import os
import pathlib
import shutil
import tempfile

os.environ.setdefault("SARGAM_BACKEND", "offline")

import numpy as np

from sargam import entities as E
from sargam import extract
from sargam import ground as G
from sargam import publish
from sargam import render as R
from sargam import store as S
from sargam.timeline import INF, PROV_ABSOLUTE, PROV_STATED, YEAR, as_date, days


class tmp:
    """A throwaway project directory."""

    def __enter__(self):
        self.dir = pathlib.Path(tempfile.mkdtemp(prefix="sargam-test-"))
        self.st = S.Store(self.dir / "store.db")
        return self

    def __exit__(self, *exc):
        self.st.close()
        shutil.rmtree(self.dir, ignore_errors=True)
        return False

    def seed(self):
        """A small life with one dated anchor and two relative facts."""
        st = self.st
        f = st.add_fragment("I got married in April 1986. We moved to Pune "
                            "about two years earlier. The mill job was 1977.")
        w = st.add_event("my wedding", entities=["Meera"], from_fragment=f)
        p = st.add_event("moving to Pune", entities=["Pune"], from_fragment=f)
        m = st.add_event("the mill job", entities=["Nagpur"], from_fragment=f)
        st.assert_constraint(w.s, 0, days("1986-04-01"), days("1986-04-30"),
                             PROV_ABSOLUTE, f)
        st.assert_constraint(w.e, 0, days("1986-04-01"), days("1986-04-30"),
                             PROV_ABSOLUTE, f)
        st.assert_constraint(m.s, 0, days("1977-01-01"), days("1977-12-31"),
                             PROV_ABSOLUTE, f)
        st.assert_constraint(w.s, p.e, 1.5 * YEAR, 2.5 * YEAR, PROV_STATED, f)

        # Two more events sharing the wedding's entity and sitting right next
        # to it, so at least one paragraph groups several events together --
        # single-sentence paragraphs would not exercise sentence indexing.
        for summary, lo, hi in [("the reception", "1986-04-20", "1986-04-30"),
                                ("the honeymoon", "1986-05-01", "1986-05-20")]:
            ev = st.add_event(summary, entities=["Meera"], from_fragment=f)
            st.assert_constraint(ev.s, 0, days(lo), days(hi), PROV_ABSOLUTE, f)
            st.assert_constraint(ev.e, 0, days(lo), days(hi), PROV_ABSOLUTE, f)
        return f, w, p, m


# ---------------------------------------------------------------------- tests

def test_reload_is_the_same_network() -> None:
    """Point indices are the one thing a reload cannot get wrong: every
    constraint in the table addresses nodes by index, so drift by one would
    silently re-point the whole network at the wrong events."""
    with tmp() as t:
        t.seed()
        before_D = t.st.tl.D.copy()
        before = {e: t.st.tl.event_bounds(e) for e in t.st.tl.events}
        path = t.st.path
        t.st.close()

        st2 = S.Store(path)
        assert np.allclose(st2.tl.D, before_D, equal_nan=True), "matrix drifted"
        for eid, b in before.items():
            assert st2.tl.event_bounds(eid) == b, f"{eid} moved on reload"
        assert len(st2.tl.events) == len(before)
        st2.close()
        t.st = S.Store(path)          # so __exit__ has something to close
    print("ok  reload reconstructs an identical network")


def test_old_database_migrates() -> None:
    """Opening a store written by an earlier version must work. The design
    promise is that fragments are append-only and nothing written early is
    lost when the schema downstream changes -- a migration failure would break
    exactly the material that is hardest to recreate."""
    d = pathlib.Path(tempfile.mkdtemp(prefix="sargam-old-"))
    try:
        # Reconstruct the pre-Layer-4 schema: no render_cache / unresolved /
        # conflicts / compiles tables, no question_id, no event_hash.
        ddl = S.SCHEMA.read_text().split("-- Layer 4")[0]
        ddl = ddl.replace("  question_id INTEGER,"
                          "                        -- set when you answered for it\n", "")
        ddl = "\n".join(l for l in ddl.splitlines()
                        if not l.strip().startswith("event_hash"))
        ddl = ddl.replace("-- an edited summary or a moved date", "")
        ddl = ddl.replace("-- is detectable, not just membership", "")
        ddl = ddl.replace("-- hash of those events' *content*, so", "")
        import sqlite3
        con = sqlite3.connect(d / "old.db")
        con.executescript(ddl)
        con.execute("INSERT INTO fragments (id, body, captured_at, kind) "
                    "VALUES ('f1','an early memory','2020-01-01','chat')")
        con.commit()
        con.close()

        st = S.Store(d / "old.db")
        cols = {r["name"] for r in st.db.execute("PRAGMA table_info(paragraphs)")}
        assert "event_hash" in cols, "column migration did not run"
        cols = {r["name"] for r in st.db.execute("PRAGMA table_info(constraints)")}
        assert "question_id" in cols, "column migration did not run"
        tables = {r["name"] for r in st.db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        for needed in ("render_cache", "unresolved", "conflicts", "compiles"):
            assert needed in tables, f"table {needed} not created"
        assert st.fragment("f1") == "an early memory", "existing data lost"

        # And it must be a no-op the second time.
        assert st._migrate() == [], "migration is not idempotent"
        st.close()
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("ok  an older database migrates in place without losing anything")


def test_recompile_is_a_noop() -> None:
    """The cache is the determinism mechanism now that temperature is gone.
    Two compiles with nothing changed in between must render zero paragraphs
    and leave git with nothing to commit."""
    with tmp() as t:
        t.seed()
        out = t.dir / "manuscript"

        b1 = R.compile_book(t.st, do_ground=False)
        r1 = publish.write(t.st, b1, out)
        sha1 = publish.commit(r1["repo"], "first")
        first = {f: (out / f).read_text() for f in r1["files"]}
        assert sha1, "first compile should commit something"

        b2 = R.compile_book(t.st, do_ground=False)
        r2 = publish.write(t.st, b2, out)
        sha2 = publish.commit(r2["repo"], "second")

        assert b2["rendered"] == 0, f"re-rendered {b2['rendered']} paragraphs"
        assert b2["cached"] == b1["rendered"], "cache did not cover everything"
        assert sha2 is None, "a no-op compile still produced a commit"
        for f, body in first.items():
            assert (out / f).read_text() == body, f"{f} changed byte-wise"
    print("ok  recompiling with no change renders nothing and commits nothing")


def test_new_fact_reaches_the_manuscript() -> None:
    """The mirror of the previous test: the cache must not be so sticky that
    a real change is invisible."""
    with tmp() as t:
        f, w, p, m = t.seed()
        out = t.dir / "manuscript"
        R.compile_book(t.st, do_ground=False)

        # Pune is only known to within decades: its start is bounded below
        # only by the 30-year well-formedness edge. Pin it to a single year --
        # consistent with everything known, but it changes what the prose can
        # say, from a range to a date.
        before = R.coarse_when(t.st.tl, p.id)
        ok, _ = t.st.assert_constraint(p.s, 0, days("1984-01-01"),
                                       days("1984-06-30"), PROV_ABSOLUTE, f)
        assert ok, "a consistent tightening was rejected"
        assert R.coarse_when(t.st.tl, p.id) != before, "the prose did not change"

        b2 = R.compile_book(t.st, do_ground=False)
        assert b2["rendered"] > 0, "a tightened date did not invalidate the cache"
        r2 = publish.write(t.st, b2, out)
        assert publish.commit(r2["repo"], "third") is not None, \
            "a real change produced no commit"
    print("ok  a changed date does invalidate the cache")


def test_frozen_is_never_rewritten() -> None:
    with tmp() as t:
        f, w, p, m = t.seed()
        b1 = R.compile_book(t.st, do_ground=False)
        pid = b1["chapters"][0]["paragraphs"][0]["id"]
        original = t.st.paragraph(pid)["body"]
        t.st.set_frozen(pid, True)

        # Move something this paragraph is derived from.
        for eid in b1["chapters"][0]["paragraphs"][0]["derived_from"]:
            t.st.tl.events[eid].summary = "rewritten summary"
            t.st.db.execute("UPDATE events SET summary = ? WHERE id = ?",
                            ("rewritten summary", eid))
        t.st.db.commit()

        b2 = R.compile_book(t.st, do_ground=False)
        assert t.st.paragraph(pid)["body"] == original, "frozen prose was rewritten"
        assert b2["flagged"] >= 1, "changed sources under frozen prose not flagged"
        assert any(r["id"] == pid for r in t.st.flagged()), "not in review queue"
    print("ok  frozen paragraphs are flagged, never rewritten")


def test_unsupported_never_ships() -> None:
    body = ("I got married in April 1986. A brass band played for six hours.")
    verdicts = [{"ix": 0, "verdict": G.SUPPORTED, "evidence": ["f1"]},
                {"ix": 1, "verdict": G.UNSUPPORTED, "evidence": []}]
    out, dropped = G.strip_unsupported(body, verdicts)
    assert dropped == 1
    assert "brass band" not in out, "fabricated sentence reached the manuscript"
    assert "married" in out, "supported sentence was dropped too"

    # And the offline grounder must actually catch that shape.
    got = extract.offline_ground(body, {"f1": "I got married in April 1986."})
    v = {s["ix"]: s["verdict"] for s in got["sentences"]}
    assert v[0] == G.SUPPORTED, v
    assert v[1] == G.UNSUPPORTED, v
    print("ok  unsupported sentences are caught and stripped")


def test_stored_verdicts_round_trip() -> None:
    """The store spells it `sentence_ix` and JSON-encodes evidence; the rest of
    the code says `ix` and wants a list. The mismatch is invisible until a
    sentence is genuinely unsupported, so test exactly that path."""
    with tmp() as t:
        t.seed()
        R.compile_book(t.st, do_ground=False)
        rows = sorted(t.st.paragraphs(),
                      key=lambda r: -len(extract.sentences_of(r["body"])))
        pid = rows[0]["id"]
        body = rows[0]["body"]
        n = len(extract.sentences_of(body))
        assert n >= 2, f"no multi-sentence paragraph to test: {body!r}"

        t.st.set_groundings(pid, [
            {"ix": 0, "verdict": G.UNSUPPORTED, "evidence": []},
            *[{"ix": i, "verdict": G.SUPPORTED, "evidence": ["f1"]}
              for i in range(1, n)],
        ])
        vs = G.from_rows(t.st.groundings(pid))
        assert vs[0]["ix"] == 0 and vs[0]["evidence"] == []
        assert vs[1]["evidence"] == ["f1"], "evidence did not decode"

        out, dropped = G.strip_unsupported(body, vs)
        assert dropped == 1, "stored unsupported verdict was not stripped"

        book = R.compile_book(t.st, do_ground=False)
        rep = publish.write(t.st, book, t.dir / "manuscript")
        assert rep["dropped"] >= 1, "publish did not strip through the store"
        text = "\n".join((t.dir / "manuscript" / f).read_text()
                          for f in rep["files"])
        assert extract.sentences_of(body)[0] not in text, \
            "the unsupported sentence reached the manuscript"

        # And the review UI's annotation path must survive the same rows.
        ann = G.annotate(body, vs)
        assert ann[0]["verdict"] == G.UNSUPPORTED
    print("ok  stored grounding verdicts round-trip and strip correctly")


def test_conflict_is_recorded_not_raised() -> None:
    with tmp() as t:
        f, w, p, m = t.seed()
        snapshot = t.st.tl.D.copy()
        n_before = len(t.st.tl.constraints)

        # "the mill job was after the wedding" -- it was not.
        ok, res = t.st.assert_constraint(m.s, w.e, 1.0, INF, PROV_STATED, f)
        assert ok is False, "a contradiction was accepted"
        assert np.allclose(t.st.tl.D, snapshot, equal_nan=True), "state mutated"
        assert len(t.st.tl.constraints) == n_before
        rows = t.st.conflicts()
        assert len(rows) == 1, "conflict was not recorded"
        assert rows[0]["resolution"] is None, "conflict auto-resolved itself"
    print("ok  a contradiction is logged as evidence and changes nothing")


def test_merge_loses_no_links() -> None:
    with tmp() as t:
        f = t.st.add_fragment("x")
        a = t.st.add_event("the wedding", entities=["Meera"], from_fragment=f)
        b = t.st.add_event("moving house", entities=["Meera Kulkarni"],
                           from_fragment=f)
        before = {r["event_id"] for r in t.st.db.execute(
            "SELECT event_id FROM event_entities")}

        sugg = E.suggest_merges(t.st)
        assert sugg, "obvious duplicate not suggested"
        E.merge(t.st, sugg[0]["keep"], sugg[0]["drop"])

        after = {r["event_id"] for r in t.st.db.execute(
            "SELECT event_id FROM event_entities")}
        assert after == before, "merge dropped an event link"
        names = [e["name"] for e in t.st.entities()]
        assert len(names) == 1, f"merge left duplicates: {names}"
        assert "Meera Kulkarni" in E.aliases(t.st, t.st.entities()[0]["id"]), \
            "the dropped name did not survive as an alias"
        assert E.resolve(t.st, "Meera Kulkarni") is not None, \
            "the alias does not resolve"
    print("ok  merging entities preserves every event link")


def test_unplaced_goes_to_the_holding_section() -> None:
    with tmp() as t:
        t.seed()
        t.st.add_event("something with no date at all")
        book = R.compile_book(t.st, do_ground=False)
        titles = [ch["title"] for ch in book["chapters"]]
        assert "Not yet placed" in titles, titles
        holding = next(ch for ch in book["chapters"]
                       if ch["title"] == "Not yet placed")
        assert len(holding["events"]) == 1
        # And it must be last: an undated memory does not open the book.
        assert titles[-1] == "Not yet placed", titles
    print("ok  undated events render into a holding section, last")


def test_snapshot_equals_replay() -> None:
    """The solved closure is cached so an evicted store can be reopened
    without replaying every constraint. If the cached matrix ever differed
    from what a replay produces, every bound and every ordering downstream
    would be quietly wrong, so this is the property that licenses the whole
    optimisation."""
    with tmp() as t:
        f, w, p, m = t.seed()
        # Past the point threshold, or no snapshot is written at all.
        evs = []
        base = days("1990-01-01")
        for i in range(120):
            ev = t.st.add_event(f"filler {i}", from_fragment=f)
            evs.append(ev)
            t.st.assert_constraint(ev.s, 0, base + i * 40, base + i * 40 + 200,
                                   PROV_ABSOLUTE, f)
            if i:
                t.st.assert_constraint(ev.s, evs[i - 1].e, 1.0, 400.0,
                                       PROV_STATED, f)
        assert t.st.tl._n >= S.Store.SNAPSHOT_MIN_POINTS, t.st.tl._n
        path = t.st.path
        t.st.close()

        snap_store = S.Store(path)
        from_snapshot = snap_store.tl.D.copy()
        row = snap_store.db.execute(
            "SELECT n_points FROM solver_snapshot WHERE id = 1").fetchone()
        assert row is not None, "no snapshot was written"

        # Drop it and reopen without Store.close(), which would write it back.
        snap_store.db.execute("DELETE FROM solver_snapshot")
        snap_store.db.commit()
        snap_store.db.close()

        replay_store = S.Store(path)
        from_replay = replay_store.tl.D.copy()
        assert np.array_equal(from_snapshot, from_replay), \
            "the cached closure is not what a replay produces"
        assert len(replay_store.tl.constraints) == len(snap_store.tl.constraints)
        replay_store.db.close()
        t.st = S.Store(path)
    print("ok  a restored closure is bit-identical to a replay")


def test_a_stale_snapshot_is_ignored() -> None:
    """A snapshot that no longer matches the constraint rows must never be
    adopted. Rather than trusting a counter, the fingerprint is over the live
    rows themselves."""
    with tmp() as t:
        f, w, p, m = t.seed()
        base = days("1990-01-01")
        evs = []
        for i in range(120):
            ev = t.st.add_event(f"filler {i}", from_fragment=f)
            evs.append(ev)
            t.st.assert_constraint(ev.s, 0, base + i * 40, base + i * 40 + 200,
                                   PROV_ABSOLUTE, f)
        path = t.st.path
        t.st.close()

        # Tamper: keep the snapshot, change the constraint set underneath it.
        con = S.Store(path)
        fp_before = con._fingerprint()
        con.db.execute("UPDATE constraints SET retracted = 1 "
                       "WHERE id = (SELECT MAX(id) FROM constraints)")
        con.db.commit()
        assert con._fingerprint() != fp_before, "fingerprint did not move"
        assert con._snapshot_for(con.tl._n) is None, \
            "a stale snapshot was accepted"
        con.db.close()
        t.st = S.Store(path)
    print("ok  a snapshot that no longer matches its constraints is ignored")


def test_cache_key_ignores_jitter_but_not_meaning() -> None:
    """Bounds move every time a constraint lands. Only a change big enough to
    alter what the prose can say should force a re-render."""
    with tmp() as t:
        f, w, p, m = t.seed()
        ids = [w.id]
        k1 = R.event_set_hash(t.st.tl, ids)

        # Tighten the wedding by a fortnight: same year, same prose.
        t.st.assert_constraint(w.s, 0, days("1986-04-10"), days("1986-04-30"),
                               PROV_ABSOLUTE, f)
        assert R.event_set_hash(t.st.tl, ids) == k1, "sub-year jitter busted cache"

        t.st.tl.events[w.id].summary = "my wedding in the rain"
        assert R.event_set_hash(t.st.tl, ids) != k1, "a changed summary was ignored"
    print("ok  cache key tracks meaning, not bound jitter")


def _land(st, text: str) -> dict:
    f = st.add_fragment(text)
    rep = extract.apply(st, extract.offline_extract(text, {}), f)
    E.sweep(st)
    E.harvest_referring(st)
    return rep


def test_who_is_never_answered_with_a_place() -> None:
    with tmp() as t:
        _land(t.st, "I worked at the mill in Nagpur with Ravi for two years.")
        _land(t.st, "My wife Meera grew up near Satara.")
        _land(t.st, "We later lived on Jangli Maharaj Road with my wife.")
        rows = t.st.unresolved(kind="entity")
        assert rows, "no referring expression was surfaced to ask about"
        labels = {o["label"] for o in E.entity_question(t.st, rows[0])["options"]}
        for place in ("Nagpur", "Satara", "Jangli", "Maharaj", "Road"):
            assert place not in labels, f"{place} offered as a person: {labels}"
        assert {"Ravi", "Meera"} <= labels, f"a person went missing: {labels}"
    print("ok  a question about who is never answered with a place")


def test_offline_prose_states_a_date_once_and_keeps_names() -> None:
    with tmp() as t:
        _land(t.st, "Our son Arjun was born in 1989 at Prabhat Road.")
        _land(t.st, "I was born in 1962 in Nagpur.")
        # A name the extractor missed, opening a sentence in its own source:
        # only the rest of the memoir can say it is a name.
        f = t.st.add_fragment("Arjun left for college in Bangalore.")
        ev = t.st.add_event("Arjun left for college", from_fragment=f)
        for x in (ev.s, ev.e):
            t.st.assert_constraint(x, 0, days("2007-06-01"), days("2007-07-31"),
                                   PROV_ABSOLUTE, f)
        book = R.compile_book(t.st, do_ground=False)
        prose = " ".join(p["body"] for c in book["chapters"]
                         for p in c["paragraphs"])
        for y in ("1962", "1989"):
            assert prose.count(y) == 1, f"{y} stated {prose.count(y)} times: {prose}"
        assert "arjun" not in prose, f"a name was lowercased: {prose}"
    print("ok  offline prose states a date once, and never lowercases a name")


def test_usage_is_kept_per_stage_and_survives_failure() -> None:
    """A failed block still spent what it spent before failing, and a spending
    cap that forgot it would let one bad loop through."""
    from sargam import meter
    with tmp() as t:
        r = type("R", (), {"model": "claude-opus-5-5",
                           "usage": type("U", (), {"input_tokens": 100,
                                                   "output_tokens": 10})()})()
        with meter.metered(t.st):
            meter.record("extract", r)
        try:
            with meter.metered(t.st):
                meter.record("render", r)
                raise RuntimeError("network")
        except RuntimeError:
            pass
        path = t.dir / "store.db"
        t.st.close()
        t.st = S.Store(path)
        tot = meter.totals(t.st.usage())
        assert tot["extract"]["calls"] == tot["render"]["calls"] == 1, tot
        assert tot["all"]["input"] == 200 and tot["all"]["output"] == 20, tot
        assert t.st.usage(since="9999") == [], "since= did not filter"
    print("ok  model usage is kept per stage, survives a reload and a failure")


def test_progress_counts_everything_once() -> None:
    from sargam import api
    with tmp() as t:
        t.seed()
        _land(t.st, "There was a teacher, Mr Deshpande, who lent me books.")
        R.compile_book(t.st, do_ground=True)
        snap = api.snapshot(api.Ctx(t.st, t.dir / "manuscript"))
        g = snap["progress"]
        assert g["events"] == len(snap["events"])
        assert g["placed"] == sum(not e["loose"] for e in snap["events"])
        assert 0 < g["placed"] < g["events"], "seed should have both kinds"
        n_sent = sum(len(p["sentences"]) for p in snap["paragraphs"])
        assert sum(g["verdicts"].values()) == n_sent, (g["verdicts"], n_sent)
        assert sum(d["events"] for d in g["decades"]) == g["placed"]
        ds = [d["decade"] for d in g["decades"]]
        assert ds == list(range(ds[0], ds[-1] + 10, 10)), f"a decade gap was hidden: {ds}"
        assert snap["usage"]["all"] == {}, "offline compile recorded model usage"
    print("ok  progress counts every event, sentence and decade exactly once")


def test_first_visit_is_told_apart_from_an_empty_book() -> None:
    # The page shows its welcome on `fragments == 0` and its "compile" step on
    # events without paragraphs; both rest on these counts being exact.
    from sargam import api
    with tmp() as t:
        ctx = api.Ctx(t.st, t.dir / "manuscript")
        g = api.snapshot(ctx)["progress"]
        assert g["fragments"] == 0 and g["events"] == 0 and g["decades"] == [], g
        api.capture(ctx, {"text": "Nothing here has a date or a name."})
        g = api.snapshot(ctx)["progress"]
        assert g["fragments"] == 1, "a stored memory must end the first visit, events or not"
        _land(t.st, "I was born in 1962.")
        snap = api.snapshot(ctx)
        assert snap["events"] and not snap["paragraphs"]
    print("ok  a first visit is exactly a workspace with no memories in it")


def test_a_typed_answer_lands_only_what_it_says() -> None:
    from sargam import placement as P
    cases = {"1985": ("year", 1985, 1986), "the 1980s": ("year", 1980, 1990),
             "around 1985": ("year", 1983, 1988), "12": ("age", 12, 13),
             "when I was about 12": ("age", 11, 14), "aged 7": ("age", 7, 8)}
    for text, want in cases.items():
        assert P.parse_when(text) == want, (text, P.parse_when(text))
    for text in ("summer", "1985s", "300", "", "before the wedding"):
        assert P.parse_when(text) is None, text

    from sargam import api
    with tmp() as t:
        t.seed()
        ctx = api.Ctx(t.st, t.dir / "manuscript")
        _land(t.st, "There was a teacher, Mr Deshpande, who lent me books.")
        _land(t.st, "A storm took the roof off the shed.")
        loose = [e["id"] for e in api.snapshot(ctx)["events"] if e["loose"]]
        a, b = loose[:2]
        n = len(t.st.tl.constraints)
        r = api.place(ctx, {"event_id": a, "text": "sometime in summer"})
        assert not r["ok"] and len(t.st.tl.constraints) == n, \
            "an unreadable answer landed a constraint"
        r = api.place(ctx, {"event_id": a, "text": "age 12"})
        assert not r["ok"] and len(t.st.tl.constraints) == n, \
            "an age landed with no birth to count from"

        assert api.place(ctx, {"event_id": a, "text": "the 1970s"})["ok"]
        lo, hi = t.st.tl.event_bounds(a)
        assert as_date(lo).year >= 1970 and as_date(hi).year <= 1979, (lo, hi)
        snap = api.snapshot(ctx)
        ev = next(e for e in snap["events"] if e["id"] == a)
        assert not ev["loose"] and ev["decade"] == 1970, ev
        assert not (snap["question"] and snap["question"].get("event_id") == a), \
            "a decade answer was asked about again"

        _land(t.st, "I was born in 1962.")
        assert api.place(ctx, {"event_id": b, "text": "age 12"})["ok"]
        assert R.coarse_when(t.st.tl, b) == "1974-1975", R.coarse_when(t.st.tl, b)
    print("ok  a typed year, decade or age lands exactly that, and nothing else does")


def test_not_sure_and_skip_move_on_and_are_remembered() -> None:
    from sargam import api
    with tmp() as t:
        t.seed()
        for s in ("There was a teacher, Mr Deshpande, who lent me books.",
                  "A storm took the roof off the shed.",
                  "We bought a radio that never worked."):
            _land(t.st, s)
        ctx = api.Ctx(t.st, t.dir / "manuscript")
        key = lambda q: (q["event_id"], q["options"][0]["anchor_id"])
        q = api.snapshot(ctx)["question"]
        assert q and q["kind"] == "placement", q
        unsure = next(i for i, o in enumerate(q["options"]) if o["kind"] == "unsure")
        api.answer(ctx, {**q, "choice": unsure})
        q2 = api.snapshot(ctx)["question"]
        assert q2 is None or key(q2) != key(q), "not sure asked the same thing again"

        left = api.snapshot(ctx)["progress"]["questions"]["left"]
        skipped = q2["event_id"]
        api.skip(ctx, {"event_id": skipped})
        t.st.close()
        t.st = S.Store(t.dir / "store.db")
        ctx = api.Ctx(t.st, t.dir / "manuscript")
        g = api.snapshot(ctx)["progress"]["questions"]
        assert g["skipped"] == 1 and g["left"] == left - 1, g
        q3 = api.snapshot(ctx)["question"]
        assert q3 is None or q3["event_id"] != skipped, "a skip did not survive a reload"
        api.unskip(ctx, {})
        assert api.snapshot(ctx)["progress"]["questions"]["skipped"] == 0
    print("ok  not sure tries another anchor, and a skip holds across reloads until undone")


def test_the_lata_memoir_is_never_dated_or_ordered_wrongly() -> None:
    # The whole offline path against a known chronology, including a person
    # answering every placement question from the true years. Coverage is
    # allowed to be poor offline; being wrong is not.
    _sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "bench"))
    import quality
    r = quality.run("lata", verbose=False)
    ex, rem, orders = r["extracted"], r["remembers"], r["orders"]
    assert ex["found"] == ex["of"], r["missing"]
    for k, s in (("extracted", ex), ("remembers", rem["score"]),
                 ("orders", orders["score"])):
        assert not s["wrong"], f"{k}: window excludes the true year for {s['wrong']}"
        assert not s["wrong_pairs"], f"{k}: wrong order {s['wrong_pairs']}"
    for p in (rem, orders):
        assert p["questions"]["conflicts"] == 0, p["questions"]
        assert not p["questions"]["exhausted"], "the question loop did not terminate"
    assert ex["decade"] == ex["placed"], "a stated year landed in the wrong decade"
    # A floor, not a target: raise it when extraction improves.
    assert ex["placed"] >= 14, f"offline extraction placed only {ex['placed']}"
    assert rem["score"]["placed"] == ex["of"], "remembering the years left events unplaced"
    assert rem["questions"]["about_true_events"] < orders["questions"]["about_true_events"], \
        "asking for the year did not save questions"
    assert orders["score"]["order_right"] > ex["order_right"], \
        "answering orderings did not order anything"
    print("ok  the lata memoir is never dated or ordered wrongly, whoever answers")


def test_the_year_is_asked_only_where_ordering_cannot_place() -> None:
    from sargam import ask as A, placement as P
    with tmp() as t:
        st = t.st
        f = st.add_fragment("dated")
        for y in (1960, 1990):                       # thirty years, no anchor between
            ev = st.add_event(f"event of {y}", from_fragment=f)
            st.assert_constraint(ev.s, 0, days(f"{y}-01-01"), days(f"{y}-12-31"),
                                 PROV_ABSOLUTE, f)
        x = st.add_event("something in between", from_fragment=f)
        st.assert_constraint(x.s, 0, days("1961-01-01"), days("1989-12-31"),
                             PROV_ABSOLUTE, f)
        eid, q = A.next_placement(st)
        assert eid == x.id and q.mode == "year", q
        assert "1961" in q.rationale and "1989" in q.rationale, q.rationale
        assert not A.apply_placement(st, q, 0)[0]
        eid, q = A.next_placement(st)
        assert eid == x.id and q.mode == "order", \
            "I don't know the year was asked the year again"

    with tmp() as t:                                 # a dated year every 18 months
        st = t.st
        f = st.add_fragment("dated")
        for i in range(12):
            y = 1960 + i * 1.5
            ev = st.add_event(f"event {i}", from_fragment=f)
            d = as_date(days("1960-01-01") + (y - 1960) * YEAR)
            st.assert_constraint(ev.s, 0, days(d), days(d) + 60, PROV_ABSOLUTE, f)
        x = st.add_event("something undated", from_fragment=f)
        eid, q = A.next_placement(st)
        assert eid == x.id and q.mode == "order", "dense anchors still asked the year"
    print("ok  the year is asked where anchors are sparse, orderings where they are dense")


def test_a_wrong_answer_can_be_taken_back() -> None:
    from sargam import api
    with tmp() as t:
        t.seed()
        st = t.st
        ctx = api.Ctx(st, t.dir / "manuscript")
        _land(st, "I was born in 1962.")
        x = st.add_event("moving to the coast", from_fragment=st.add_fragment("x"))
        born = next(e for e in st.tl.events.values() if "born" in e.summary)

        wedding = next(e for e in st.tl.events.values() if e.summary == "my wedding")
        # A sound answer, then a mis-click: "before I was born".
        for anchor, label in ((wedding, "Before my wedding"), (born, "Before I was born")):
            q = {"event_id": x.id, "prompt": "?", "choice": 0,
                 "options": [{"kind": "before", "anchor_id": anchor.id, "label": label}]}
            assert api.answer(ctx, q)["ok"], label
            if anchor is wedding:
                only_sound = st.tl.event_bounds(x.id)
        r = api.place(ctx, {"event_id": x.id, "text": "1984"})
        assert not r["ok"], "1984 should contradict 'before 1962'"
        offered = [a["label"] for a in r["answers"]]
        assert offered == ["Before I was born"], f"offered answers that are fine: {offered}"

        assert api.retract(ctx, {"answer_id": r["answers"][0]["id"]})["ok"]
        assert st.tl.event_bounds(x.id) == only_sound, \
            "taking one answer back did not leave exactly the others"
        assert api.place(ctx, {"event_id": x.id, "text": "1984"})["ok"]

        # It stays taken back across a reload, and the typed answer is listed.
        st.close()
        t.st = st = S.Store(t.dir / "store.db")
        ctx = api.Ctx(st, t.dir / "manuscript")
        assert R.coarse_when(st.tl, x.id) == "1984", R.coarse_when(st.tl, x.id)
        ev = next(e for e in api.snapshot(ctx)["events"] if e["id"] == x.id)
        assert [a["label"] for a in ev["answers"]] == \
            ["Before my wedding", "You said \u201c1984\u201d"], ev["answers"]

        # Taking back a typed answer reopens the event to questions.
        api.retract(ctx, {"answer_id": ev["answers"][-1]["id"]})
        assert st.tl.slack(x.id) > 2 * YEAR and x.id not in st.skips()["settled"]

        # What the person wrote is not an answer, and cannot be taken back.
        stated = st.db.execute("SELECT id FROM constraints WHERE question_id IS NULL "
                               "AND retracted = 0").fetchone()["id"]
        assert not api.retract(ctx, {"answer_id": stated})["ok"]
        assert not api.retract(ctx, {"answer_id": "nonsense"})["ok"]
    print("ok  a wrong answer can be taken back, and nothing the person wrote can")


def test_a_relative_date_lands_only_against_one_named_event() -> None:
    X = extract.offline_extract
    gaps = lambda out: [(c["from"], c["to"], c["lo_years"], c["hi_years"])
                        for c in out["constraints"] if c["kind"] == "gap"]
    wed = {"w": "I got married in April 1986"}
    assert gaps(X("We moved to Pune two years before the wedding.", wed)) \
        == [("t1", "w", 1.5, 2.5)]
    two = {**wed, "w2": "Priya got married in 2016"}
    out = X("We moved to Pune two years before the wedding.", two)
    assert not gaps(out) and out["unresolved"], "an ambiguous referent landed a date"

    kids = {"a": "Our son Arjun was born in 1989",
            "c": "Arjun left for college in 2007",
            "p": "Our daughter Priya was born in 1992",
            "pw": "Priya got married in 2016"}
    assert gaps(X("Leela was born three years after Arjun.", kids)) == [("a", "t1", 2.25, 3.75)]
    assert gaps(X("Ira was born two years after Priya's wedding.", kids)) == [("pw", "t1", 1.5, 2.5)]
    assert not gaps(X("We went to the hills three years after Arjun.", kids)), \
        "a bare name with several events resolved anyway"

    me = {"b": "I was born in 1962 in Nagpur"}
    assert gaps(X("When I was about twelve we went to Bombay.", me)) == [("b", "t1", 11.0, 14.0)]
    got = gaps(X("My father died when Arjun was four.", kids))
    assert got == [("a", "t1", 4.0, 5.0)], got

    out = X("I met Meera at the library. She worked there on weekdays.", {})
    assert len(out["events"]) == 1, "a sentence about the last one became an event"
    assert X("My father died in 1993.", {})["events"][0]["granularity"] == "moment"
    print("ok  a relative date lands only against exactly one named event")


def test_detail_joins_the_event_it_describes() -> None:
    X = extract.offline_extract
    n = lambda body: len(X(body, {})["events"])
    assert n("We got married in 1986. Meera wore her mother's green sari "
             "and it rained all afternoon.") == 1, "a detail became an event"
    assert n("We started the press in 1991. We rented a garage in Kasba Peth.") == 1
    assert n("We got married in 1986. We moved to Pune.") == 2, \
        "a thing that happens on a day was folded away"
    assert n("I was born in 1962. I passed my matriculation with good marks.") == 2
    assert n("We got married in 1986. Two years later we bought a scooter.") == 2, \
        "a sentence that says when was folded away"
    print("ok  a detail joins the event it describes, a new happening does not")


def test_a_clash_in_the_writing_is_settled_by_the_person() -> None:
    from sargam import api
    with tmp() as t:
        ctx = api.Ctx(t.st, t.dir / "manuscript")
        text = "We got married in 1986. Two years later, in 1984, we moved to Pune."
        api.capture(ctx, {"text": text})
        c = api.snapshot(ctx)["clash"]
        assert c and c["wrote"] == text, c
        assert "about 2 years after" in c["fact"], c["fact"]

        blockers = api.clash_detail(ctx, {"conflict_id": c["id"]})["blockers"]
        facts = sorted(b["fact"] for b in blockers)
        assert len(facts) == 2 and facts[0].endswith("in 1984") \
            and facts[1].endswith("in 1986"), facts
        moved = next(b for b in blockers if b["fact"].endswith("in 1984"))
        assert not api.settle_clash(ctx, {"conflict_id": c["id"], "overrule": 1})["ok"], \
            "overruled something the clash does not involve"
        assert api.settle_clash(ctx, {"conflict_id": c["id"], "overrule": moved["id"]})["ok"]

        t.st.close()
        t.st = S.Store(t.dir / "store.db")
        ctx = api.Ctx(t.st, t.dir / "manuscript")
        snap = api.snapshot(ctx)
        assert snap["clash"] is None
        when = {e["summary"]: e["year"] for e in snap["events"]}
        assert when["Two years later in 1984 we moved"] == "1987-1989", when
        assert [r["body"] for r in t.st.fragments()] == [text], "the writing was edited"

        api.capture(ctx, {"text": "Arjun was born in 1989. Two years later, in 1985, the flood came."})
        c = api.snapshot(ctx)["clash"]
        assert c and "1985" in c["fact"] or "flood" in c["fact"], c
        r = api.settle_clash(ctx, {"conflict_id": c["id"]})
        assert r["ok"], r
        assert api.snapshot(ctx)["clash"] is None, "keeping what was there left the card up"
    print("ok  a clash in the writing is shown, and settled only by the person")


if __name__ == "__main__":
    test_reload_is_the_same_network()
    test_old_database_migrates()
    test_recompile_is_a_noop()
    test_new_fact_reaches_the_manuscript()
    test_frozen_is_never_rewritten()
    test_unsupported_never_ships()
    test_stored_verdicts_round_trip()
    test_conflict_is_recorded_not_raised()
    test_merge_loses_no_links()
    test_unplaced_goes_to_the_holding_section()
    test_snapshot_equals_replay()
    test_a_stale_snapshot_is_ignored()
    test_cache_key_ignores_jitter_but_not_meaning()
    test_who_is_never_answered_with_a_place()
    test_offline_prose_states_a_date_once_and_keeps_names()
    test_usage_is_kept_per_stage_and_survives_failure()
    test_progress_counts_everything_once()
    test_first_visit_is_told_apart_from_an_empty_book()
    test_a_typed_answer_lands_only_what_it_says()
    test_not_sure_and_skip_move_on_and_are_remembered()
    test_the_lata_memoir_is_never_dated_or_ordered_wrongly()
    test_the_year_is_asked_only_where_ordering_cannot_place()
    test_a_wrong_answer_can_be_taken_back()
    test_a_relative_date_lands_only_against_one_named_event()
    test_detail_joins_the_event_it_describes()
    test_a_clash_in_the_writing_is_settled_by_the_person()
    print("\nall pipeline properties hold")
