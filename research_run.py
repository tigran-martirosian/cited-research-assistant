"""The pipeline itself: research() and the fact-question loop.

Part of the research pipeline; research.py re-exports everything. See docs/architecture.md."""

import json
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from research_base import (
    ANSWER_FROM_TURN,
    ANSWER_FROM_TURN_ASKS,
    APP_VERSION,
    CANCELLED,
    CODE_COMMIT,
    COVERAGE_MODEL,
    EVIDENCE_BUDGET,
    EXACT_REUSE_SERVE,
    LEDGER_SYSTEM,
    LEGACY_RELATED_REUSE_ENABLED,
    MEMORY_SECONDARY_MAX,
    NOTEBOOK,
    NOTEBOOKLM,
    PIPELINE_POLICY_VERSION,
    PLANNER,
    PLANNER_COMMUNITY_POOL,
    REUSE_DIR,
    ResearchError,
    Run,
    claude,
    preflight,
    run_child,
)
from research_checks import (
    build_citations,
    check_synthesis,
    citation_checks,
    evidence_map,
    threshold_phrases,
    ungrounded_percentages,
    ungrounded_quantities,
    ungrounded_quotes,
    unsourced_mechanism_verbs,
)
from research_plan import (
    TURN_FILE,
    already_told,
    coverage_followup,
    normalize_asks,
    plan,
    previous_candidates,
    previous_exchange,
    turn_record,
)
from research_search import (
    BACKWARD_DONE,
    CONTINUATION_DONE,
    build_evidence,
    bypassed,
    collapse_duplicates,
    continuation_reason,
    corpus_identity,
    corpus_mismatch,
    duplicate_reason,
    fragment_start,
    gemini_task,
    hydrate,
    load_sources,
    load_titles,
    locate,
    open_memory,
    read_entry,
    referenced_recipes,
    referenced_text,
    search,
    select,
    sha256,
    too_old,
    trimmed,
    write_json_atomic,
)
from research_reuse import (
    add_established,
    add_verification_facts,
    capture_primary,
    community_keys,
    community_lookup,
    corpus_vocabulary,
    discovered_in_corpus,
    established_requirements,
    evidence_trace,
    exact_lookup,
    exact_reuse_result,
    fresh_requested,
    index_result,
    ledger_key,
    lookup_keys_for_community,
    memory_failed,
    memory_keys,
    memory_lookup,
    memory_summary,
    merge_memory_primary,
    need_shadow,
    persist_research,
    prior_answer,
    record_memory_lookup,
    result_identity,
    secondary_evidence,
    select_with_reuse,
    settle_checks,
    start_log,
    stem,
    subject_stems,
    verification_searches,
    write_need_ledger,
)
from research_answer import (
    coverage_check,
    final_coverage,
    forced_repair,
    reason,
    repair,
    repair_request,
    second_call_needed,
    stage_usage,
    tokens_by_model,
    user_text,
)


def research(question, on_event=None, cancel=None, fresh=False, follow=None):
    """Research one question and return the result (see _research).

    on_event(dict) receives progress (see Run). Setting the `cancel` threading.Event kills the
    running children and stops the research. Raises ResearchError on failure and
    ResearchCancelled after a cancel or Ctrl+C. fresh (or CRA_FRESH=1) bypasses exact reuse
    and the retrieval cache for this run; its results still replace the stored entries.
    follow: the run folder of the answer this question follows up; the planner rewrites
    the question to stand alone from that exchange, and that answer's passages are offered as
    remembered candidates.
    """
    previous = previous_exchange(follow) if follow else None
    run = Run(question.strip(), on_event, cancel, fresh_requested(fresh), previous)
    try:
        return _research(run)
    except KeyboardInterrupt:
        # Ctrl+C anywhere (between stages, or racing a child's exit) cancels the whole question.
        run.cancel.set()
        run.cancelled()


# ---- NotebookLM chat as the primary retrieval (fact questions) --------------------------
# NotebookLM asks replace the source searches and the coverage check on the normal path. The
# planner's precise fact questions are asked in numbered batches (see ask_facts). Every citation
# becomes an exact evidence passage; the replies reach the answer pass only as a lead.
# search_research is the fallback.
# Seconds: a guard against a stuck call only. A slow ask is never a reason to fall back.
ASK_TIMEOUT = 300
ASK_PARSE_VERSION = "1"  # bump when the ask path reads different reply fields (ask cache)
ASK_QUERY = "(NotebookLM ask)"  # the "query" of an ask citation in raw hits and memory
ASK_DEPTH = "normal"  # evidence budget and answer effort of the ask path
ASK_FOLLOW_UP_MAX = 3  # fact questions in the one follow-up round
CITE_MARK = re.compile(r"(\s?)\[(\d+(?:\s*[-–,]\s*\d+)*)\]")


def ask_notebooklm(run, n):
    """One `notebooklm ask --json` with the prompt saved as ask-<n>.prompt.txt; returns (reply,
    error). Every ask starts a fresh conversation (--new; the client can only start one by
    deleting the notebook's current one, --yes skips its prompt). Continuing one conversation
    across runs let NotebookLM answer a topic it had answered before from the conversation's
    history: the earlier reply restated with source titles inline and `references: []`, so no
    passage could be recovered. Each fact question is self-contained; no ask needs a prior turn."""
    path = run.dir / f"ask-{n}.prompt.txt"
    args = ["ask", "-n", NOTEBOOK, "--new", "--yes", "--json", "--prompt-file", str(path)]
    returncode, stdout, stderr, status = run_child(run, NOTEBOOKLM + args, timeout=ASK_TIMEOUT)
    if status == CANCELLED:
        run.cancelled()
    if status == "timeout":
        return None, f"NotebookLM ask stuck: no reply after {ASK_TIMEOUT}s"
    if returncode != 0:
        return None, f"NotebookLM ask failed (exit {returncode}): {(stderr or stdout)[-300:]}"
    try:
        reply = json.loads(stdout)
    except ValueError:
        return None, f"NotebookLM ask failed: output is not JSON: {stderr[-300:]}"
    if not isinstance(reply, dict) or not str(reply.get("answer") or "").strip():
        return None, "NotebookLM ask returned an empty reply"
    return reply, None


def ask_key(prompt):
    """Identity of a NotebookLM ask: the notebook, the prompt as sent (NFKC, whitespace
    collapsed) and the parse version of its reply."""
    prompt = " ".join(unicodedata.normalize("NFKC", prompt).split())
    return sha256({"request": ["ask", "-n", NOTEBOOK, prompt], "parse": ASK_PARSE_VERSION})


def ask_cache_lookup(run, prompt):
    """The stored reply of an identical ask on the same corpus identity: ({"reply", "run_id",
    "retrieved_at"}, None, key), or (None, miss reason, key)."""
    key = ask_key(prompt)
    if run.fresh:
        return None, "bypassed (fresh run)", key
    try:
        entry, reason = read_entry(REUSE_DIR / "ask" / f"{key}.json")
        if entry is None:
            return None, reason, key
        corpus = corpus_identity()
        reason = (("parse version changed" if entry.get("parse") != ASK_PARSE_VERSION else None)
                  or corpus_mismatch(entry.get("corpus"), corpus)
                  or too_old(corpus, entry.get("retrieved_ts"))
                  or (None if isinstance(entry.get("reply"), dict) else "no reply stored")
                  # A reply without citations is asked again, never reused
                  or (None if entry["reply"].get("references") else "stored reply has no citations"))
        if reason:
            return None, reason, key
        return {"reply": entry["reply"], "run_id": entry.get("run_id"),
                "retrieved_at": entry.get("retrieved_at")}, None, key
    except Exception as e:  # noqa: BLE001 - a failed lookup is a miss
        return None, f"lookup error ({e!r})"[:200], key


def ask_cache_store(run, key, prompt, reply):
    """Store one successful ask's reply and citations for an identical later ask (only
    a reply that cites something)."""
    if not reply.get("references"):
        return
    try:
        now = time.time()
        write_json_atomic(REUSE_DIR / "ask" / f"{key}.json", {
            "version": 1, "prompt": prompt, "notebook": NOTEBOOK, "parse": ASK_PARSE_VERSION,
            "corpus": corpus_identity(), "run_id": run.dir.name if run.dir else None,
            "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now)),
            "retrieved_ts": now, "reply": reply})
    except Exception as e:  # noqa: BLE001 - a failed cache write only costs a later miss
        run.log("ask_cache_write", key=key[:12], written=False, reason=f"{e!r}"[:200])


def record_ask_citations(run, candidates, questions):
    """cited_passages rows for the passages an ask cited: the run's question (and standalone
    rewrite) with the fact questions each passage was cited for (`questions` maps fact
    ids to their text) as the requirement."""
    written = run.trace["memory"]["written"]
    try:
        store = open_memory(create=True)
        if store is None:
            return
        import research_memory as rm
        with store:
            for c in candidates:
                if c.get("origin") != "notebooklm_ask":
                    continue
                answered = "; ".join(questions[q] for q in c.get("facts") or [] if q in questions)
                for uid in c.get("memory_units") or []:
                    if store.layer(uid) == rm.PRIMARY:
                        written["ask_citations"] = written.get("ask_citations", 0) + store.add_citation(
                            uid, run.dir.name, run.question, run.standalone, answered,
                            origin="notebooklm_ask")
    except Exception as e:  # noqa: BLE001 - memory is optional
        memory_failed(run, "ask-citations", e)


def ask(run, prompt, n):
    """Ask NotebookLM (ask n of this run), or reuse the stored reply of an identical ask (see
    ask_cache_lookup); returns (reply, error). reply is the `ask --json` output: answer, conversation_id and references (source_id, citation_number, cited_text,
    start_char, end_char, ...)."""
    record = {"n": n, "seconds": 0.0, "cache": False}
    run.trace["ask"]["asks"].append(record)
    start = time.monotonic()
    run.save(f"ask-{n}.prompt.txt", prompt)
    hit, miss, key = ask_cache_lookup(run, prompt)
    record["key"] = key[:12]
    if hit is not None:
        record.update(cache=True, cached_from=hit["run_id"], retrieved_at=hit["retrieved_at"])
        reply, err = hit["reply"], None
    else:
        record["miss"] = miss
        reply, err = ask_notebooklm(run, n)
        if reply is not None:
            ask_cache_store(run, key, prompt, reply)
    record["seconds"] = round(time.monotonic() - start, 1)
    record["error"] = err
    if reply is not None:
        record["citations"] = len(reply.get("references") or [])
        record["conversation_id"] = reply.get("conversation_id")
        run.save(f"ask-{n}.json", json.dumps(reply, indent=1, ensure_ascii=False))
    run.log("ask", **record)
    return reply, err


def utf16_index(text, units):
    """The index in `text` after `units` UTF-16 code units (NotebookLM citation offsets count
    them; a character outside the BMP counts two)."""
    count = 0
    for i, ch in enumerate(text):
        if count >= units:
            return i
        count += 2 if ord(ch) > 0xFFFF else 1
    return len(text)


def cited_raw(run, reply, titles, n):
    """The reply's citations as raw hits of exact source text (see search() for the shape).

    The cited text is located in the source's fulltext (exactly, then ignoring whitespace or
    markup) and the fulltext span becomes the passage; a cited text the fulltext cannot confirm
    (no fulltext, or no match) is kept as NotebookLM returned it, which is verbatim source text.
    A citation with offsets only is sliced from the fulltext at its (UTF-16) range. A citation
    with neither is not evidence."""
    refs = [r for r in (reply or {}).get("references") or []
            if isinstance(r, dict) and r.get("source_id")]
    sids = [r["source_id"] for r in refs]
    load_sources(run, sids, titles, sids)
    texts, raw, methods = run.sources["texts"], [], {}
    for i, ref in enumerate(refs, 1):
        sid, cited = ref["source_id"], str(ref.get("cited_text") or "").strip()
        content, text, start, end, method = texts.get(sid), None, None, None, None
        if cited:
            span = content and locate(content, {"text": cited, "start": None, "end": None},
                                      run.sources["aux"].setdefault(sid, {}))
            if span:
                start, end, how = span
                text, method = content[start:end].strip(), f"fulltext_{how}"
            if not text:
                text, start, end, method = cited, None, None, "cited_text"
        elif (content and isinstance(ref.get("start_char"), int)
              and isinstance(ref.get("end_char"), int)):
            start, end = utf16_index(content, ref["start_char"]), utf16_index(content, ref["end_char"])
            text, method = content[start:end].strip(), "fulltext_offsets"
        if not text:
            methods["unrecovered"] = methods.get("unrecovered", 0) + 1
            continue
        methods[method] = methods.get(method, 0) + 1
        raw.append({"raw_id": f"a{n}.{i}", "query": ASK_QUERY, "source_id": sid, "text": text,
                    "rank": ref.get("citation_number"), "start": start, "end": end,
                    "origin": "fresh", "citation": ref.get("citation_number"), "recovery": method})
    info = run.trace["ask"]
    info["citations"] += len(refs)
    info["passages_recovered"] += len(raw)
    for k, v in methods.items():
        info["recovery"][k] = info["recovery"].get(k, 0) + v
    return raw


def ask_candidates(run, raw, known=(), round_n=1):
    """Candidates from ask citations (the shape search() gives): identical or contained passages
    of one source are one candidate (the fuller text kept), and a citation repeating a `known`
    candidate adds nothing. New hit ids continue after the known ones."""
    base = max((int(c["hit_id"][1:]) for c in known if re.fullmatch(r"h\d+", c["hit_id"])),
               default=0)
    candidates = []
    for r in raw:
        found = {"query": r["query"], "rank": r["rank"], "start": r["start"], "end": r["end"]}
        facts = r.get("facts") or []  # The fact questions the citation answers
        prior = next((c for c in known if c["source_id"] == r["source_id"]
                      and duplicate_reason(c, r)), None)
        if prior:
            prior["facts"] = list(dict.fromkeys((prior.get("facts") or []) + facts))
            r.update(candidate=prior["hit_id"], merge="already found")
            continue
        for c in candidates:
            why = c["source_id"] == r["source_id"] and duplicate_reason(c, r)
            if why:
                if len(r["text"]) > len(c["text"]):
                    c.update(text=r["text"], start=r["start"], end=r["end"])
                c["found_by"].append(found)
                c["raw_ids"].append(r["raw_id"])
                c["citations"].append(r["citation"])
                c["facts"] = list(dict.fromkeys(c["facts"] + facts))
                r.update(candidate=c["hit_id"], merge=why)
                break
        else:
            hit_id = f"h{base + len(candidates) + 1}"
            candidates.append({"hit_id": hit_id, "source_id": r["source_id"], "text": r["text"],
                               "start": r["start"], "end": r["end"], "found_by": [found],
                               "raw_ids": [r["raw_id"]], "rank": r["rank"],
                               "origin": "notebooklm_ask", "citations": [r["citation"]],
                               "recovery": r["recovery"], "facts": list(facts)})
            r.update(candidate=hit_id, merge=None)
    for c in candidates:
        reason = continuation_reason(c["text"])
        c["needs_continuation"] = reason is not None
        c["continuation_reason"] = reason
    run.trace["raw"] += [dict(r, round=round_n) for r in raw]
    run.trace["candidates"] += candidates
    run.save(f"ask-citations-{round_n}.json", json.dumps({"raw_hits": raw, "candidates": candidates},
                                                         indent=1, ensure_ascii=False))
    return candidates


def mark_numbers(inside):
    """The citation numbers inside one [..] mark ("3", "1, 4", "2-5") (pure)."""
    numbers = []
    for part in re.split(r"\s*,\s*", inside):
        ends = [int(x) for x in re.split(r"\s*[-–]\s*", part) if x.strip().isdigit()]
        if len(ends) == 2 and 0 < ends[1] - ends[0] < 50:
            numbers += range(ends[0], ends[1] + 1)
        else:
            numbers += ends[:1]
    return numbers


def marks_to_ids(text, by_number, have):
    """Reply text with its [n] citation marks replaced by the evidence ids of the passages they
    cite (pure; by_number: citation number -> hit id); a mark whose passage is not in the
    evidence (`have`) is dropped."""
    def ids(m):
        hits = "".join(f"[{h}]" for h in dict.fromkeys(by_number.get(x)
                                                        for x in mark_numbers(m.group(2)))
                       if h in have)
        return m.group(1) + hits if hits else ""
    return CITE_MARK.sub(ids, text or "").strip()


def strip_marks(text):
    """Reply text without its [n] citation marks (pure)."""
    return CITE_MARK.sub("", text or "").strip()


# ---- Fact questions -----------------------------------------------------------------------
# The planner's asks go to NotebookLM as numbered batches; each citation is mapped back to the
# question whose answer carries it. A question an earlier run already asked (the ask ledger in
# research memory, matched by FTS candidates and one COVERAGE_MODEL call) reuses that run's cited
# passages instead of asking again.
# Notebooklm-py keeps one server-side conversation per notebook (a new one only by
# deleting the current one) and serializes asks in a conversation behind a lock, so separate
# concurrent asks are not possible; batches go one after another.
# A long batch can come back with inline "[Title.md]" text and an empty references list where
# single-question asks return citations, so a batch holds at most 3 questions and a question
# answered without a citation is asked again alone, once.
ASK_BATCH = 3  # numbered questions per NotebookLM ask
ASK_BATCH_PREFIX = ("Answer each numbered question briefly (at most 60 words each) from the "
                    "sources only. For each, cite every relevant source, including ones giving "
                    "timings, amounts, frequencies or conditions. No advice.")
# A section of a batch reply starts at a line beginning with its question's number.
NUMBERED_LINE = re.compile(r"^[ \t>#*_]*(?:question[ \t]*)?(\d{1,2})[ \t]*[.):]", re.I | re.M)
LEDGER_MATCH = (COVERAGE_MODEL, None)  # the Haiku fallback of the Gemini match
LEDGER_REPLY = re.compile(r"^\s*(\d+)\s*[:.)-]\s*L?(\d+|none)\b", re.I | re.M)
LEDGER_CANDIDATES = 3  # ledger rows offered per planned question


def batch_prompt(questions):
    """One NotebookLM ask for a batch of fact questions (pure)."""
    return ASK_BATCH_PREFIX + "\n\n" + "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1))


def split_numbered(answer, count):
    """A batch reply split per question (pure): one section per question ("" when it has none),
    or None when the reply is not numbered. Sections start at lines beginning with the next
    expected number (1, 2, ...), so a numbered list inside a section starts no new one."""
    if count == 1:
        return [answer.strip()]
    starts, want = [], 1
    for m in NUMBERED_LINE.finditer(answer):
        if int(m.group(1)) == want:
            starts.append(m.start())
            want += 1
            if want > count:
                break
    if len(starts) < 2:
        return None
    sections = [answer[s:e].strip() for s, e in zip(starts, starts[1:] + [len(answer)])]
    return sections + [""] * (count - len(sections))


def fact_citations(reply, count):
    """(sections, {citation number: [question positions]}) for one batch reply (pure). A reply
    that is not numbered gives every question the whole reply and every citation."""
    answer = str((reply or {}).get("answer") or "")
    sections = split_numbered(answer, count)
    if sections is None:
        sections = [answer.strip()] * count
    cites = {}
    for k, section in enumerate(sections):
        for m in CITE_MARK.finditer(section):
            for x in mark_numbers(m.group(2)):
                if k not in cites.setdefault(x, []):
                    cites[x].append(k)
    return sections, cites


def new_facts(questions, round_n, start=0):
    """Fact-question records for one round (ids q<start+1>.. continue across rounds)."""
    return [{"id": f"q{start + i}", "question": q, "round": round_n, "origin": "asked",
             "batch": None, "citations": 0, "passages": 0, "ledger_id": None, "error": None}
            for i, q in enumerate(questions, 1)]


def ledger_match(run, facts):
    """Match this round's fact questions against the ask ledger: FTS candidates (top
    LEDGER_CANDIDATES per question by its ledger key), then one COVERAGE_MODEL call for all of
    them. Returns {fact id: the matched ledger row}; empty on "Research again" (a fresh run), with
    no memory, no candidates, or any failure (every question is then asked)."""
    info = run.trace["ask"]["ledger"]
    try:
        vocab, index = corpus_vocabulary()
    except Exception as e:  # noqa: BLE001 - an unnormalized key only matches less often
        vocab, index = {}, {}
        run.log("ledger_vocabulary_failed", error=repr(e)[:200])
    for f in facts:
        f["key"] = ledger_key(f["question"], vocab, index)
    if run.fresh:
        info["status"] = "bypassed (research again)"
        return {}
    offered = {}
    try:
        store = open_memory(create=False)
        if store is None:
            info["status"] = "no memory"
            return {}
        with store:
            for f in facts:
                rows = [r for r in store.ask_fact_candidates(f["key"], LEDGER_CANDIDATES)
                        if r["unit_ids"]]
                if rows:
                    offered[f["id"]] = rows
    except Exception as e:  # noqa: BLE001 - memory is optional
        memory_failed(run, "ledger-lookup", e)
        info["status"] = "error"
        return {}
    info["offered"] += len(offered)
    if not offered:
        info["status"] = "no candidates"
        return {}
    lines = []
    for n, f in enumerate(facts, 1):
        lines.append(f"{n}. {f['question']}")
        for r in offered.get(f["id"], []):
            lines.append(f"   L{r['ledger_id']}: {r['question']}")
        if f["id"] not in offered:
            lines.append("   (no candidates)")
    prompt = "PLANNED QUESTIONS:\n" + "\n".join(lines)
    stage = f"ledger-{facts[0]['round']}"
    run.save(f"{stage}.input.txt", prompt)
    # A mechanical match, so Gemini Flash does it; Haiku only when Gemini fails.
    text = gemini_task(run, stage, "ledger", f"{LEDGER_SYSTEM}\n\n{prompt}",
                       lambda t: (t, None) if LEDGER_REPLY.search(str(t))
                       else (None, "unusable_output"))
    if text is None:
        info["fallback"] = run.gemini_fallback
        try:
            text = claude(run, stage, LEDGER_MATCH, LEDGER_SYSTEM, prompt)
        except ResearchError as e:
            run.log("ledger_match_failed", error=str(e))
            info["status"] = "match failed"
            return {}
    matched = {}
    for m in LEDGER_REPLY.finditer(str(text)):
        n, wanted = int(m.group(1)), m.group(2)
        if not 1 <= n <= len(facts) or not wanted.isdigit():
            continue
        f = facts[n - 1]
        row = next((r for r in offered.get(f["id"], []) if r["ledger_id"] == int(wanted)), None)
        if row:
            matched[f["id"]] = row
    info["status"] = "ok"
    info["matched"] += len(matched)
    run.log("ledger_match", offered={k: [r["ledger_id"] for r in v] for k, v in offered.items()},
            matched={k: r["ledger_id"] for k, r in matched.items()}, reply=str(text)[:500])
    return matched


def ledger_passages(run, facts, matched):
    """The stored primary passages of each matched fact question ([{unit_id, text, source_id,
    source_title, fact}]), found under the current corpus; a match none of whose passages is
    usable is dropped, so that question is asked. Marks the reused facts."""
    if not matched:
        return []
    out = []
    try:
        store = open_memory(create=False)
        import research_memory as rm
        corpus = corpus_identity()
        with store:
            for f in facts:
                row = matched.get(f["id"])
                if row is None:
                    continue
                got = []
                for uid in row["unit_ids"]:
                    u = store.db.execute("SELECT * FROM units WHERE unit_id = ?", (uid,)).fetchone()
                    if (u is None or u["layer"] != rm.PRIMARY or u["source_id"] is None
                            or not discovered_in_corpus(store, uid, corpus)):
                        continue
                    got.append({"unit_id": uid, "text": u["text"], "source_id": u["source_id"],
                                "source_title": u["source_title"], "fact": f["id"]})
                if got:
                    f.update(origin="reused", ledger_id=row["ledger_id"], reply=row["reply"] or "",
                             reused_from=row["run_id"], recorded_at=row["recorded_at"])
                    out += got
    except Exception as e:  # noqa: BLE001 - memory is optional; the questions are asked instead
        memory_failed(run, "ledger-passages", e)
        for f in facts:
            if f["origin"] == "reused":
                f.update(origin="asked", ledger_id=None)
        return []
    return out


def merge_ledger(run, candidates, reused, titles):
    """Add reused ledger passages to `candidates` (in place): one a candidate already holds (same
    source; identical or contained text) only adds its fact question to it; others become
    candidates with origin "ask_memory", like fresh citations."""
    for p in reused:
        probe = {"source_id": p["source_id"], "text": p["text"], "start": None, "end": None}
        same = next((c for c in candidates
                     if c["source_id"] == p["source_id"] and duplicate_reason(c, probe)), None)
        if same is not None:
            same["facts"] = list(dict.fromkeys((same.get("facts") or []) + [p["fact"]]))
            same.setdefault("memory_units", [])
            if p["unit_id"] not in same["memory_units"]:
                same["memory_units"].append(p["unit_id"])
            continue
        base = max((int(c["hit_id"][1:]) for c in candidates
                    if re.fullmatch(r"h\d+", c["hit_id"])), default=0)
        reason = continuation_reason(p["text"])
        c = {"hit_id": f"h{base + 1}", "source_id": p["source_id"], "text": p["text"],
             "start": None, "end": None,
             "found_by": [{"query": "(fact memory)", "rank": None, "start": None, "end": None}],
             "raw_ids": [], "rank": None, "needs_continuation": reason is not None,
             "continuation_reason": reason, "origin": "ask_memory",
             "memory_units": [p["unit_id"]], "facts": [p["fact"]]}
        candidates.append(c)
        run.trace["candidates"].append(c)
        if p["source_title"] and not titles.get(p["source_id"]):
            titles[p["source_id"]] = p["source_title"]


def ask_facts(run, facts, titles, known, round_n):
    """One round of fact questions: the ask-ledger match first, then the unmatched questions
    asked of NotebookLM in numbered asks of at most ASK_BATCH, one after another in the app's
    conversation (the client cannot ask concurrently). Each citation is mapped to the
    question(s) whose section carries its mark; a question whose reply section cites nothing is
    asked again alone, once. Returns (raw hits, new candidates, errors); `known`
    (earlier rounds' candidates) only gains fact ids."""
    info = run.trace["ask"]
    reused = ledger_passages(run, facts, ledger_match(run, facts))
    to_ask = [f for f in facts if f["origin"] != "reused"]
    # the web app's "Asking NotebookLM (n asked, m reused)"
    run.emit("ask_plan", round=round_n, asked=len(to_ask), reused=len(facts) - len(to_ask))
    raw, errors = [], []

    def one_ask(batch, retry=False):
        n = len(info["asks"]) + 1
        reply, err = ask(run, batch_prompt([f["question"] for f in batch]), n)
        info["asks"][-1]["questions"] = [f["id"] for f in batch]
        if retry:
            info["asks"][-1]["retry"] = True
        if reply is None:
            for f in batch:
                if retry:  # the first reply stands
                    f["retry"] = {"batch": n, "error": err}
                else:
                    f.update(origin="failed", error=err, batch=n)
            if not retry:  # a failed retry leaves the first reply in place
                errors.append(err)
            return
        sections, cites = fact_citations(reply, len(batch))
        got = cited_raw(run, reply, titles, n)
        for k, f in enumerate(batch):
            count = sum(1 for qs in cites.values() if k in qs)
            if retry:
                f["retry"] = {"batch": n, "citations": count}
                if not count:
                    continue  # nothing better than the first reply
            f.update(batch=n, reply=sections[k], citations=count)
        for r in got:
            r["batch"] = n
            number = r["citation"]
            number = int(number) if str(number).strip().isdigit() else number
            r["facts"] = [batch[k]["id"] for k in cites.get(number, [])]
            if r["facts"]:
                r["query"] = next(f["question"] for f in batch if f["id"] == r["facts"][0])
        raw.extend(got)

    for s in range(0, len(to_ask), ASK_BATCH):
        one_ask(to_ask[s:s + ASK_BATCH])
    for f in to_ask:  # Answered without a citation -> asked again alone, once
        if f["origin"] == "asked" and not f.get("citations"):
            one_ask([f], retry=True)
    new = ask_candidates(run, raw, known=known, round_n=round_n)
    merged = list(known) + new
    merge_ledger(run, merged, reused, titles)
    new = merged[len(known):]
    for f in facts:
        f["passages"] = sum(1 for c in list(known) + new if f["id"] in (c.get("facts") or []))
    return raw, new, errors


def fact_groups(facts, selected):
    """The evidence groups (pure): per fact question that was answered or reused, its heading
    and the selected passages cited for it, in question order."""
    return [(f"FACT QUESTION {f['id']}: {f['question']}",
             [h["hit_id"] for h in selected if f["id"] in (h.get("facts") or [])])
            for f in facts if f["origin"] != "failed"]


def fact_findings(facts, raw, candidates):
    """The NotebookLM findings for the answer pass (pure): per fact question, its short reply
    with citation marks replaced by the evidence ids of the passages they cite (per batch); a
    reused question shows its stored reply. A reply repeated for several questions (an
    unnumbered batch reply) is shown once."""
    have = {c["hit_id"] for c in candidates}

    def number(r):  # the citation number as the reply's marks count it
        n = r.get("citation")
        return int(n) if str(n).strip().isdigit() else n
    cite_of = {r["raw_id"]: (r.get("batch"), number(r)) for r in raw}
    by_batch = {}
    for r in raw:
        if r.get("citation") is not None and r.get("candidate") in have:
            by_batch.setdefault(r.get("batch"), {})[number(r)] = r["candidate"]
    for c in candidates:  # a collapsed duplicate's citation points to the passage kept for it
        for rid in c.get("raw_ids") or []:
            if rid in cite_of and cite_of[rid][1] is not None:
                by_batch.setdefault(cite_of[rid][0], {})[cite_of[rid][1]] = c["hit_id"]
    out, shown = [], set()
    for f in facts:
        if f["origin"] == "failed":
            continue
        text = (marks_to_ids(f.get("reply") or "", by_batch.get(f["batch"], {}), have)
                if f["origin"] == "asked" else strip_marks(f.get("reply") or ""))
        if text and text in shown:
            text = "(answered in the reply above)"
        shown.add(text)
        out.append(f"{f['id']}. {f['question']}\n{text or '(no reply)'}")
    return "\n\n".join(out)


def ledger_store(run, facts, candidates):
    """Record every freshly asked fact question in the ask ledger with the primary passages cited
    for it and its short reply (citation marks removed). A question with no stored passage is not
    recorded, so a later run asks it again."""
    units = {}
    for c in candidates:
        for q in c.get("facts") or []:
            units.setdefault(q, []).extend(c.get("memory_units") or [])
    info = run.trace["ask"]["ledger"]
    try:
        store = open_memory(create=True)
        if store is None:
            return
        import research_memory as rm
        with store:
            for f in facts:
                if f["origin"] != "asked" or not f.get("key"):
                    continue
                kept = [u for u in units.get(f["id"], []) if store.layer(u) == rm.PRIMARY]
                if kept:
                    f["ledger_id"] = store.add_ask_fact(f["key"], f["question"], kept,
                                                        strip_marks(f.get("reply")), run.dir.name,
                                                        PIPELINE_POLICY_VERSION)
                    info["written"] += 1
    except Exception as e:  # noqa: BLE001 - memory is optional
        memory_failed(run, "ledger-store", e)


def planning(run, pending):
    """The planner stage on the main path: plan() timed as Planning while the preflight
    (`pending`) runs; a planner failure while the preflight failed reports the preflight's
    message. Returns (depth, requirements, searches), which the fallback reuses."""
    model, effort = PLANNER
    t = run.begin("plan", "Planning", cli="planning")
    try:
        depth, requirements, search_plan = plan(run, run.question, run.community)
    except ResearchError:
        checked = pending.result()
        if not checked["ok"]:
            raise ResearchError(checked["message"], provider=checked["provider"],
                                kind=checked["kind"])
        raise
    secs = run.timed("Planner", t)
    n = len(run.asks)
    run.done("plan", secs, detail=(
                 "Answering from earlier research" + (" + 1 premise question" if n else "")
                 if run.reuse == ANSWER_FROM_TURN
                 else f"{n} fact " + ("question" if n == 1 else "questions")),
             summary=f"Planner: {model} / {effort}, {secs}, {len(requirements)} requirements, "
                     f"{n} fact questions, {len(search_plan)} fallback searches")
    run.emit("plan", depth=depth, searches=[s["query"] for s in search_plan],
             requirements=requirements, asks=run.asks,
             standalone=run.standalone if run.standalone != run.question else None)
    run.log("planner", model=model, effort=effort, seconds=round(run.times[-1][1], 1), depth=depth,
            requirements=len(requirements), searches=len(search_plan), asks=run.asks,
            verifications=run.verifications)
    return depth, requirements, search_plan


def ask_research(run):
    """Primary research path: the planner (see planning) writes precise fact questions;
    each is matched against the ask ledger first and the rest go to NotebookLM in one numbered
    ask (see ask_facts). Every citation becomes an exact evidence passage under the fact
    question it answers; the memory lookup (community records, remembered passages) runs beside
    the asks; the answer pass reads NotebookLM's short replies as a lead. An answer pass that asks
    for more gets one more round of fact questions (ledger first, then NotebookLM), then the final
    answer pass.

    Returns the STATE_KEYS state, or None when the fallback must run: every ask failed (error,
    auth, empty reply, stuck call) or no passage was recovered from the asks or the ledger; the
    reason is in the trace."""
    info = run.trace["ask"] = {"seconds": 0.0, "asks": [], "citations": 0,
                               "passages_recovered": 0, "recovery": {},
                               "passages_from_memory": 0, "passages_from_ledger": 0,
                               "follow_up": None, "cache_hit": False, "fallback": None,
                               "facts": [], "reuse": None,
                               "ledger": {"status": "not_used", "offered": 0, "matched": 0,
                                          "written": 0}}
    side = ThreadPoolExecutor(max_workers=2)
    pending = side.submit(preflight)
    # The community lookup (local, fast) before the planner, keyed on the question
    # (spelling-normalized, alias-expanded), so the planner sees the records and writes the
    # verification question for those that attribute a statement to the corpus author
    run.community = community_lookup(run, community_keys([("question", run.question),
                                                          ("community_search", run.question)]),
                                     run.question, PLANNER_COMMUNITY_POOL) or []
    # The planner runs first again (beside the preflight): the standalone rewrite, the
    # related turn, the fact questions and, for the fallback, the searches.
    run.planned = planning(run, pending)
    question = run.standalone
    side.shutdown(wait=False)
    # A follow-up the planner answers from the related turn's evidence skips the memory
    # lookup and asks NotebookLM at most one missing premise (or nothing)
    from_turn = run.reuse == ANSWER_FROM_TURN
    remembered = [] if from_turn else memory_lookup(
        run, question, [("question", question), ("community_search", question)],
        with_secondary=False)[0]
    secondary = run.community
    facts = info["facts"] = new_facts(run.asks + [v["question"] for v in run.verifications], 1)
    add_verification_facts(facts, run.verifications, secondary)
    titles = load_titles()
    raw, candidates, errors = [], [], []
    if from_turn:
        info["reuse"] = {"mode": ANSWER_FROM_TURN,
                         "related_turn": run.related.get("turn_id"),
                         "passages": len(previous_candidates(run.previous, run.related, True)),
                         "premise_asks": list(run.asks), "follow_up_asks": []}
        run.emit("reuse", mode=ANSWER_FROM_TURN, passages=info["reuse"]["passages"],
                 premise_asks=run.asks)
    if facts:
        t = run.begin("ask", "Asking NotebookLM" if not from_turn
                      else "Asking NotebookLM (one missing premise)", cli="asking NotebookLM")
        raw, candidates, errors = ask_facts(run, facts, titles, [], 1)
        secs = run.timed("NotebookLM asks", t, sum(len(c["text"]) for c in candidates))
        info["seconds"] = round(run.times[-1][1], 1)
    reused = sum(f["origin"] == "reused" for f in facts)
    asked = len(facts) - reused
    fallback = None
    if from_turn:
        if facts:
            run.done("ask", secs, detail=f"{len(candidates)} new "
                     + ("passage" if len(candidates) == 1 else "passages")
                     + (f"; failed: {errors[0]}" if errors else ""),
                     summary=f"NotebookLM premise ask: {secs}; {len(candidates)} new passages"
                             + (f"; failed: {errors[0]}" if errors else ""))
    elif not candidates:
        fallback = (f"every ask failed: {errors[0]}"
                    if errors and not any(f["origin"] == "asked" for f in facts)
                    else "no cited passage could be recovered as exact text")
    if fallback:
        info["fallback"] = fallback
        run.done("ask", secs, detail=f"Failed: {fallback}",
                 summary=f"NotebookLM asks: {secs}; falling back to the search pipeline ({fallback})")
        run.log("ask_fallback", reason=fallback)
        run.emit("fallback", reason=fallback)
        return None
    if not from_turn:
        run.done("ask", secs, detail=f"{asked} asked, {reused} reused"
                 + (f", {len(errors)} of {len(info['asks'])} asks failed" if errors else ""),
                 summary=f"NotebookLM asks: {secs}; {len(facts)} fact questions ({asked} asked "
                         f"in {len(info['asks'])} asks, {reused} reused from fact memory); "
                         f"{info['citations']} citations, {info['passages_recovered']} "
                         f"recovered as exact text, {len(candidates)} unique passages")
    # A verification whose ask brought no passage is searched in the sources now
    passages = {f["question"]: f.get("passages") for f in facts}
    if any(not v.get("searched") and not passages.get(v["question"]) for v in run.verifications):
        t = run.begin("search", "Searching verification passages")
        vraw, vnew = verification_searches(run, facts, candidates, titles, 1, True)
        raw, candidates = raw + vraw, candidates + vnew
        secs = run.timed("Verification searches", t, sum(len(c["text"]) for c in vnew))
        run.done("search", secs, detail=f"{len(vnew)} new "
                 + ("passage" if len(vnew) == 1 else "passages"),
                 summary=f"Verification searches: {secs}; {len(vnew)} new candidates")

    settle_checks(secondary, facts)
    # When every fact question brought passages, remembered passages found only by word
    # overlap (never cited by an earlier answer) add breadth, not answers: leave them out.
    if all(passages.get(f["question"]) or f.get("passages") for f in facts):
        loose = [m for m in remembered if not m.get("cited_before")]
        if loose:
            remembered = [m for m in remembered if m.get("cited_before")]
            run.trace["memory"]["loose_dropped"] = len(loose)
    record_memory_lookup(run, question, remembered, secondary)
    if run.related or run.prior:  # the related turn's (or earlier answer's) cited passages
        # Answered from the related turn, every passage it retrieved
        prior = previous_candidates(run.previous, run.related or run.prior, from_turn)
        have = {p["unit_id"] for p in prior}
        remembered = prior + [m for m in remembered if m["unit_id"] not in have]
        run.trace["memory"]["previous_passages"] = len(prior)
    if remembered:
        merge_memory_primary(run, candidates, remembered, titles)
    collapse_duplicates(run, candidates, titles)

    run.reading(True)  # Reading sources: from here to the answer's first text
    clipped = []
    # The related turn's passages already carry their recovered continuation
    fresh = [c for c in candidates
             if not (from_turn and any(u.startswith("prev:") for u in c.get("memory_units") or []))]
    if any(c["needs_continuation"] or fragment_start(c["text"]) for c in fresh):
        clipped = hydrate(run, fresh, titles, budget=EVIDENCE_BUDGET[ASK_DEPTH])
    reuse = run.trace["memory"]["reuse"]
    if not from_turn:  # No sub-recipe searches when answering from the related turn
        raw = raw + referenced_recipes(run, candidates, titles, ASK_DEPTH, [])
    capture_primary(run, raw, candidates, titles, 1, ASK_DEPTH, run.planned[1],
                    [f["question"] for f in facts])
    record_ask_citations(run, candidates, {f["id"]: f["question"] for f in facts})
    ledger_store(run, facts, candidates)
    selected, context_ids, coverage = select(run, question, ASK_DEPTH, candidates, titles, [])
    evidence, ev, sources = build_evidence(run, selected, context_ids, ASK_DEPTH, titles,
                                           groups=fact_groups(facts, selected))
    secondary_text = secondary_evidence(run, secondary)
    findings = fact_findings(facts, raw, candidates)
    checked = pending.result()
    if not checked["ok"] and checked["provider"] == "claude":  # NotebookLM already answered
        run.reading(False)
        raise ResearchError(checked["message"], run.dir, checked["provider"], checked["kind"])

    t = time.monotonic()
    decision = reason(run, "reasoner-1", question, ASK_DEPTH, evidence, [], coverage,
                      secondary=secondary_text, stop_when=lambda p: p["decision"] == "search",
                      requested_parts=run.requested_parts,
                      told=already_told(run.related, candidates, evidence),
                      referenced=referenced_text(run, evidence), findings=findings)
    run.timed("Reasoner", t)
    final_selected = selected
    if decision["decision"] == "search" or decision["stopped"]:
        # Answered from the related turn, one ask in all for one missing premise
        most = (ASK_FOLLOW_UP_MAX if not from_turn
                else max(0, ANSWER_FROM_TURN_ASKS - len(run.asks)))
        more = normalize_asks(decision["queries"][:most], "", most, True)
        if from_turn:
            info["reuse"]["follow_up_asks"] = more
        if more:
            # The community lookup again, keyed on the follow-up fact questions too
            # (a newly found record gets no verification, since only the planner writes
            # verification questions). The planner's pick stays; only records the
            # planner was not shown are added, up to MEMORY_SECONDARY_MAX in all.
            again = community_lookup(run, lookup_keys_for_community(
                run, [f["question"] for f in facts] + more, run.planned[2]), question)
            if again is not None:
                seen = set(run.community_pool) | {x["unit_id"] for x in secondary}
                new = [x for x in again if x["unit_id"] not in seen]
                secondary = secondary + new[:max(0, MEMORY_SECONDARY_MAX - len(secondary))]
        facts2 = new_facts(more, 2, len(facts))
        info["follow_up"] = {"questions": more, "citations": 0, "new_passages": 0,
                             "reused": 0, "error": None}
        run.writing(False)  # a first answer that streamed before this round is interrupted
        if facts2:
            t = run.begin("ask", "Asking again", cli="asking NotebookLM again")
            before = info["citations"]
            raw2, new, errors2 = ask_facts(run, facts2, titles, candidates, 2)
            collapse_duplicates(run, new, titles, 2, known=candidates)
            # Every verification not searched yet runs as a source search too
            vraw, vnew = verification_searches(run, facts, candidates + new, titles, 2, False)
            raw2, new = raw2 + vraw, new + vnew
            facts += facts2
            reused2 = sum(f["origin"] == "reused" for f in facts2)
            err2 = errors2[0] if errors2 and len(errors2) == len(
                {f["batch"] for f in facts2 if f["origin"] != "reused"}) else None
            secs = run.timed("NotebookLM asks (follow-up)", t, sum(len(c["text"]) for c in new))
            info["seconds"] = round(info["seconds"] + run.times[-1][1], 1)
            info["follow_up"].update(citations=info["citations"] - before,
                                     new_passages=len(new), reused=reused2, error=err2)
            run.done("ask", secs,
                     detail=(f"Failed: {err2}" if err2 else
                             f"{len(facts2) - reused2} asked, {reused2} reused, {len(new)} new "
                             + ("passage" if len(new) == 1 else "passages")),
                     summary=f"NotebookLM follow-up asks: {secs}; {len(new)} new passages"
                             + (f"; failed: {err2}" if err2 else ""))
            if new:
                if any(c["needs_continuation"] or fragment_start(c["text"]) for c in new):
                    clipped += hydrate(run, new, titles, 2, EVIDENCE_BUDGET[ASK_DEPTH], ev["chars"])
                capture_primary(run, raw2, new, titles, 2)
                record_ask_citations(run, new, {f["id"]: f["question"] for f in facts2})
                ledger_store(run, facts2, candidates + new)
                picked, context2, _ = select(run, question, ASK_DEPTH, new, titles, [], 2,
                                             prior_chars=ev["chars"])
                candidates = candidates + new
                final_selected = selected + picked
                evidence, ev, sources = build_evidence(run, final_selected, context_ids + context2,
                                                       ASK_DEPTH, titles, round_n=2,
                                                       groups=fact_groups(facts, final_selected))
            raw = raw + raw2
            findings = fact_findings(facts, raw, candidates)
            settle_checks(secondary, facts)
            secondary_text = secondary_evidence(run, secondary)
        repaired = {"ask": True, "questions": more,
                    "selected": len(final_selected) - len(selected),
                    "error": (info["follow_up"]["error"] if facts2
                              else "the answer pass asked for more without a fact question")}
        t = time.monotonic()
        decision = reason(run, "reasoner-2", question, ASK_DEPTH, evidence, [], coverage,
                          repaired, secondary=secondary_text, requested_parts=run.requested_parts,
                          told=already_told(run.related, candidates, evidence),
                          referenced=referenced_text(run, evidence), findings=findings)
        run.timed("Reasoner (final)", t)
    info["cache_hit"] = any(a["cache"] for a in info["asks"])
    info["passages_from_memory"] = sum(c.get("origin") == "memory" for c in candidates)
    info["passages_from_ledger"] = sum(c.get("origin") == "ask_memory" for c in candidates)
    info["facts"] = [{k: f.get(k) for k in ("id", "question", "round", "origin", "batch",
                                            "citations", "passages", "ledger_id", "reused_from",
                                            "error", "verifies", "retry")} for f in facts]
    run.log("ask_summary", **{k: v for k, v in info.items() if k != "asks"})
    return {"question": question, "depth": ASK_DEPTH, "requirements": [], "search_plan": [],
            "reuse": reuse, "raw": raw, "candidates": candidates,
            "candidate_chars": sum(len(c["text"]) for c in candidates), "clipped": clipped,
            "titles": titles, "selected": selected, "context_ids": context_ids,
            "coverage": coverage, "final": [dict(c) for c in coverage], "downgrades": [],
            "map_entries": [], "decision": decision, "evidence": evidence, "ev": ev,
            "sources": sources, "secondary": secondary, "secondary_text": secondary_text,
            "final_selected": final_selected, "repaired": None}


# The research state a path hands _research to finish the answer from.
STATE_KEYS = ("question", "depth", "requirements", "search_plan", "reuse", "raw", "candidates",
              "candidate_chars", "clipped", "titles", "selected", "context_ids", "coverage",
              "final", "downgrades", "map_entries", "decision", "evidence", "ev", "sources",
              "secondary", "secondary_text", "final_selected", "repaired")


def search_research(run, planned=None):
    """The fallback research path (the pipeline before it): planner, source searches,
    continuation, trim, coverage check, answer pass and one repair round. Returns the state
    _research finishes the answer from (see STATE_KEYS). `planned` is the main path's
    plan (see planning); the planner does not run again."""
    question = run.question
    # Preflight: NotebookLM token fetch and a callable claude CLI; a success is cached
    # for PREFLIGHT_CACHE_SECONDS. It runs while the planner (which needs no NotebookLM)
    # works, and is joined before any NotebookLM call; a planner failure while the preflight
    # failed reports the preflight's message.
    t_auth = run.begin("auth", "Checking logins")
    checks = ThreadPoolExecutor(max_workers=1)
    pending = checks.submit(preflight)
    checks.shutdown(wait=False)

    def auth_finished(future):
        # Connecting ends when the preflight itself does, not when the planner does. A
        # failed preflight leaves the stage open; the run then fails after the planner.
        if not future.cancelled() and future.exception() is None and future.result()["ok"]:
            secs = time.monotonic() - t_auth
            run.emit("stage_end", stage="auth", seconds=round(secs, 1), timed=f"{secs:.1f}s")
    pending.add_done_callback(auth_finished)

    def preflight_failed():
        result = pending.result()
        if not result["ok"]:
            raise ResearchError(result["message"], provider=result["provider"],
                                kind=result["kind"])

    if planned is None:
        model, effort = PLANNER
        t = run.begin("plan", "Planning", cli="planning searches")
        try:
            depth, requirements, search_plan = plan(run, question)
        except ResearchError:
            preflight_failed()
            raise
        searches = [s["query"] for s in search_plan]
        secs = run.timed("Planner", t)
        # Before the Auth row below: done() reports the last timed row, and Planning must not
        # show the Auth wait.
        run.done("plan", secs, detail=f"{depth} depth, {len(searches)} "
                 + ("search" if len(searches) == 1 else "searches"),
                 summary=f"Planner: {model} / {effort}, {secs}, depth {depth}, "
                         f"{len(requirements)} requirements, {len(searches)} searches")
    else:  # The main path's plan (its searches were written for this fallback)
        depth, requirements, search_plan = planned
        searches = [s["query"] for s in search_plan]
    # Every verification question's search string runs with the planned searches, so a
    # failed ask does not hide the passage where the corpus author said it
    have = {q.lower() for q in searches}
    search_plan = search_plan + [{"query": v["search"], "covers": [], "type": "verification"}
                                 for v in run.verifications if v["search"].lower() not in have]
    searches = [s["query"] for s in search_plan]
    for v in run.verifications:
        v["searched"] = True
    question = run.standalone  # a follow-up is researched as its standalone rewrite
    t_wait = time.monotonic()
    preflight_failed()
    run.times.append(("Auth", time.monotonic() - t_wait, None))  # the wait beyond the planner
    if run.cancel.is_set():
        run.cancelled()
    if planned is None:
        run.emit("plan", depth=depth, searches=searches, requirements=requirements,
                 standalone=run.standalone if run.standalone != run.question else None)
        run.log("planner", model=model, effort=effort, seconds=round(run.times[-1][1], 1),
                depth=depth, requirements=len(requirements), searches=len(searches))

    community = [s["query"] for s in search_plan if s.get("type") == "community"]
    # After the ask path, its community records (with their verifications) are kept
    remembered, secondary = memory_lookup(run, question,
                                          memory_keys(question, searches, run.case_frame_raw,
                                                      community),
                                          lookup_keys_for_community(run, run.asks, search_plan),
                                          subject=question,
                                          with_secondary=run.community is None)
    if run.community is not None:
        secondary = run.community
    record_memory_lookup(run, question, remembered, secondary)
    if run.related or run.prior:  # The related turn's cited passages first, as free
        # recall (or those of the earlier answer to this same question)
        prior = previous_candidates(run.previous, run.related or run.prior)
        have = {p["unit_id"] for p in prior}
        remembered = prior + [m for m in remembered if m["unit_id"] not in have]
        run.trace["memory"]["previous_passages"] = len(prior)
    # No subject-word filter. The top MEMORY_SECONDARY_MAX lookup records plus every
    # community-facet hit reach the answer pass, each labeled SECONDARY; the answer model
    # ignores the irrelevant ones.
    # Related-question reuse (off): a planned search was skipped when every requirement it covers was
    # "established" by an earlier run, whose selector judgments were then reused. With it off,
    # nothing is established: every planned search runs and the selector judges every candidate.
    established = (established_requirements(run, requirements)
                   if LEGACY_RELATED_REUSE_ENABLED else {})
    reuse = run.trace["memory"]["reuse"]
    to_run = [s for s in search_plan if not (s["covers"] and all(c in established for c in s["covers"]))]
    reuse["searches_fresh"] = [s["query"] for s in to_run]
    reuse["searches_skipped"] = [s["query"] for s in search_plan if s not in to_run]
    unresolved = [r["id"] for r in requirements if r["id"] not in established]

    if to_run:
        t = run.begin("search", "Searching")
        raw, candidates = search(run, reuse["searches_fresh"])
        candidate_chars = sum(len(c["text"]) for c in candidates)
        secs = run.timed("Retrieval", t, candidate_chars)
        cached = run.trace["retrieval"]["from_cache"]
        run.done("search", secs, detail=f"{len(raw)} passages, {len(candidates)} unique"
                 + (f", {cached} of {len(to_run)} searches from cache" if cached else "")
                 + (f", {len(reuse['searches_skipped'])} searches covered by memory"
                    if reuse["searches_skipped"] else ""),
                 summary=f"Retrieval: {secs}; {len(raw)} raw hits, "
                         f"{len(candidates)} deduplicated candidates"
                         + (f"; {cached}/{len(to_run)} searches from the retrieval cache"
                            if cached else "")
                         + (f"; {len(reuse['searches_skipped'])} searches skipped (established)"
                            if reuse["searches_skipped"] else ""))
    else:
        raw, candidates, candidate_chars = [], [], 0
        run.emit("stage_skip", stage="search", detail="Covered by established research")
    run.log("retrieval", seconds=round(run.times[-1][1], 1) if to_run else 0, raw_hits=len(raw),
            candidates=len(candidates), candidate_chars=candidate_chars,
            skipped_searches=reuse["searches_skipped"])

    titles = load_titles()
    reused = add_established(run, candidates, established, titles) if established else {}
    if remembered and (to_run or unresolved):
        taken = {p["unit_id"] for p in reuse["primary"]}
        remembered = [m for m in remembered if m["unit_id"] not in taken]
        if remembered:
            merge_memory_primary(run, candidates, remembered, titles)
    if not candidates:
        run.fail("source search returned no passages")
    collapse_duplicates(run, candidates, titles)  # One passage reprinted in two sources
    clipped = []
    if any(c["needs_continuation"] or fragment_start(c["text"]) for c in candidates):
        t = run.begin("continuation", "Completing source text")
        clipped = hydrate(run, candidates, titles, budget=EVIDENCE_BUDGET[depth])
        completed = [c["hit_id"] for c in clipped if c["continuation_status"] in CONTINUATION_DONE]
        headless = [c for c in candidates if "backward_status" in c]
        headed = [c["hit_id"] for c in headless if c["backward_status"] in BACKWARD_DONE]
        secs = run.timed("Continuation", t,
                         sum(len(c.get("continuation_text") or "")
                             + len(c.get("backward_text") or "") for c in candidates))
        run.done("continuation", secs,
                 detail=f"{len(completed)} of {len(clipped)} cut-off passages completed"
                        + (f", {len(headed)} of {len(headless)} list starts recovered"
                           if headless else ""),
                 summary=f"Continuation: {secs}; {len(completed)}/{len(clipped)} clipped hits "
                         "completed"
                         + (f"; {len(headed)}/{len(headless)} mid-list starts recovered"
                            if headless else ""))
        run.log("continuation", seconds=round(run.times[-1][1], 1),
                clipped=[c["hit_id"] for c in clipped], completed=completed,
                starts_mid_list=[c["hit_id"] for c in headless], start_recovered=headed)
    else:
        run.emit("stage_skip", stage="continuation", detail="No cut-off passages")
    # Sub-recipes an ingredient line names in capitals, searched before selection
    raw = raw + referenced_recipes(run, candidates, titles, depth, reuse["searches_fresh"])
    capture_primary(run, raw, candidates, titles, 1, depth, requirements, reuse["searches_fresh"])

    t = run.begin("select", "Selecting evidence", cli="selecting hits")
    selected, context_ids, coverage = select_with_reuse(run, question, depth, candidates, titles,
                                                        requirements, established, reused)
    secs = run.timed("Selector", t)
    need_shadow(run, requirements, candidates, titles, selected, context_ids, coverage,
                selector_primary=run.selector_fallback is None)
    # Unassessed (selector bypassed) is not an open need: without a selector nothing was judged
    # missing, and only reasoner-1's missing premises trigger repair then.
    open_needs = [c["requirement_id"] for c in coverage if c["status"] not in ("covered", "unassessed")]
    mode = run.trace["selector_mode"][-1] if run.trace["selector_mode"] else {}
    if trimmed(run, 1):
        run.done("select", secs, detail=f"Over the evidence budget: {len(selected)} passages "
                                         f"kept, {len(mode['dropped'])} lowest-ranked dropped",
                 summary=f"Selector: trimmed ({mode['candidate_chars']:,} chars over the "
                         f"{mode['budget']:,} budget); {len(selected)} unjudged hits kept, "
                         f"{len(mode['dropped'])} dropped")
    elif bypassed(run, 1):
        run.done("select", secs, detail=f"Selector bypassed: all {len(selected)} passages fit "
                                         "the evidence budget",
                 summary=f"Selector: bypassed ({mode['candidate_chars']:,} of "
                         f"{mode['budget']:,} budget chars); {len(selected)} unjudged hits passed")
    else:
        run.done("select", secs, detail=f"{len(selected)} " + ("passage" if len(selected) == 1 else "passages")
                 + f" kept, {len(context_ids)} need context",
                 summary=f"Selector: {secs}, {len(selected)} selected hits, "
                         f"{len(context_ids)} need context"
                         + (f"; not fully covered: {', '.join(open_needs)}" if open_needs else ""))
    run.log("selector", seconds=round(run.times[-1][1], 1), selected=len(selected),
            context_hits=len(context_ids), not_fully_covered=open_needs,
            mode=mode.get("mode"))

    t = run.begin("context", "Loading context")
    evidence, ev, sources = build_evidence(run, selected, context_ids, depth, titles)
    secs = run.timed("Context", t, ev["chars"])
    run.done("context", secs,
             detail=f"{ev['chars']:,} chars of evidence from {len(sources)} "
                    + ("source" if len(sources) == 1 else "sources"),
             summary=f"Context: {secs}; {len(ev['fulltext_fetched'])} fulltexts fetched, "
                     f"{len(ev['fulltext_from_cache'])} from cache; {ev['chars']:,} evidence chars "
                     f"(budget {ev['budget_chars']:,})")

    map_entries, map_text = evidence_map(requirements, coverage, selected, run.claims, titles)
    run.save("evidence-map-1.json", json.dumps(map_entries, indent=1, ensure_ascii=False))
    if bypassed(run, 1):
        map_text = None  # the map is built from selector labels; unjudged hits have none
    t = run.begin("reason", "Reasoning", cli="reasoning")
    secondary_text = secondary_evidence(run, secondary)
    parts = run.requested_parts

    # Coverage pre-check: with requested
    # parts, outside quick depth, COVERAGE_MODEL checks them against the evidence first. On any
    # "no" the follow-up round runs before the one answer pass, which must answer; a failed or
    # unparsable check goes straight to the answer pass.
    cov_check = None
    if parts and depth != "direct":
        t_cov = time.monotonic()
        run.checking(True)
        cov_check = coverage_check(run, question, evidence, parts, secondary_text)
        run.timed("Coverage check", t_cov)
        t = time.monotonic()  # the Reasoner row below times the answer pass alone
    fire, cov_queries, why = coverage_followup(cov_check or {}, parts, depth, 1, False,
                                               reuse["searches_fresh"])
    if parts and depth != "direct" and cov_check is None:
        why = "coverage check failed or unparsable"
    run.trace["coverage_followup"] = {
        "requested_parts": parts, "model": COVERAGE_MODEL if cov_check else None,
        "coverage_line": (cov_check or {}).get("coverage_line"),
        "decision_line": (cov_check or {}).get("decision_line"),
        "fired": fire, "trigger": why, "queries": cov_queries}
    run.log("coverage_followup", **run.trace["coverage_followup"])
    if not fire:
        run.checking(False)
    decision, forced = None, False
    if fire:
        missing = [part for part, mark in cov_check["coverage"] if mark == "no"]
        request = [{"requirement_id": "", "search": q,
                    "premise": f"not stated in the evidence: {', '.join(missing)}"}
                   for q in cov_queries]
    else:
        decision = reason(run, "reasoner-1", question, depth, evidence, requirements, coverage,
                          evidence_map=map_text, secondary=secondary_text,
                          stop_when=lambda p: p["decision"] == "search", requested_parts=parts,
                          told=already_told(run.related, candidates, evidence),
                          referenced=referenced_text(run, evidence))
        request = repair_request(run, decision, reuse["searches_fresh"], requirements)
        if not request and not decision["stopped"] and not bypassed(run, 1):
            # The reasoner answered although an exact detail it needs is missing but
            # retrievable: search for that detail instead of accepting an answer that may
            # supply it.
            request = forced_repair(requirements, coverage, decision.get("answer") or "",
                                    evidence + "\n\n" + user_text(run.question, run.standalone,
                                                                  run.previous, run.related),
                                    reuse["searches_fresh"])
            forced = bool(request)
            if forced:
                run.log("repair_forced", request=request)
    secs = run.timed("Reasoner", t)
    run.done("reason", secs, summary=f"Reasoner: {secs}"
             + (f"; coverage check: {len(cov_queries)} parts not found, follow-up first"
                if fire else "")
             + (f", requested {len(request)} follow-up searches"
                if request and not forced and not fire else "")
             + (f"; exact detail missing, {len(request)} targeted searches" if forced else ""))
    run.log("reasoner", seconds=round(run.times[-1][1], 1), research_request=request)

    repaired, final_selected = None, selected
    final, downgrades = [dict(c) for c in coverage], []
    if second_call_needed(decision, request):
        # One repair round, then a final reasoner call that cannot request another. A first
        # call stopped before its answer always gets the second call, even when every proposed
        # query was rejected as a repeat.
        t = run.begin("repair", "Repairing evidence", cli="follow-up search")
        run.writing(False)  # a first answer that streamed before this round is interrupted
        run.checking(True)
        if request:
            new_evidence, new_ev, new_sources, info, picked = repair(
                run, question, depth, request, candidates, selected, context_ids, titles)
        else:
            new_evidence, new_ev, new_sources, picked = None, None, None, []
            info = {"premises": [], "searches": [], "raw_hits": 0, "candidates": 0,
                    "selected": 0, "context_hits": 0, "coverage": [],
                    "error": "every proposed follow-up query repeated an earlier search"}
        if new_evidence is not None:
            evidence, ev, sources = new_evidence, new_ev, new_sources
        final_selected = selected + picked
        repaired = {"request": request, "forced": forced, **info}
        if fire:
            # Diagnostic, no model call: "no" entries that no follow-up passage even names.
            found = {stem(w) for h in picked for w in re.findall(
                r"[\w'’-]+", f"{h['text']} {h.get('continuation_text') or ''}".lower())}
            run.trace["coverage_followup"]["still_no"] = [
                part for part, mark in cov_check["coverage"]
                if mark == "no" and not subject_stems(part) <= found]
        final, downgrades = final_coverage(coverage, repaired)
        if downgrades:
            run.log("coverage_downgrade", downgrades=downgrades)
        map_entries, map_text = evidence_map(requirements, final + info["coverage"],
                                             final_selected, run.claims, titles)
        run.save("evidence-map-2.json", json.dumps(map_entries, indent=1, ensure_ascii=False))
        if bypassed(run, 1):
            map_text = None
        run.timed("Repair retrieval", t, ev["chars"] if new_evidence is not None else None)
        run.checking(False)
        t_final = time.monotonic()
        # The answer pass after a coverage follow-up is the run's only one (reasoner-1).
        decision = reason(run, "reasoner-2" if decision else "reasoner-1", question, depth,
                          evidence, requirements, final,
                          repaired, evidence_map=map_text, secondary=secondary_text,
                          requested_parts=parts, told=already_told(run.related, candidates, evidence),
                          referenced=referenced_text(run, evidence))
        run.timed("Reasoner (final)", t_final)
        repair_secs = time.monotonic() - t
        run.emit("stage_end", stage="repair", seconds=round(repair_secs, 1),
                 timed=f"{repair_secs:.1f}s",
                 detail=f"{info['selected']} new " + ("passage" if info["selected"] == 1 else "passages"),
                 summary=f"Repair: {repair_secs:.1f}s; {len(request)} follow-up searches, "
                         f"{info['candidates']} new candidates, {info['selected']} selected"
                         + (f"; search failed: {info['error']}" if info["error"] else ""))
        run.log("repair", seconds=round(repair_secs, 1), **info)
    else:
        run.emit("stage_skip", stage="repair", detail="Evidence sufficient")
    return {k: v for k, v in locals().items() if k in STATE_KEYS}


def _research(run):
    question = run.question
    if not question:
        raise ResearchError("empty question")
    run_start = run.started = time.monotonic()
    # The same identity as a completed run: return its result before auth or any provider or
    # model client is constructed. A follow-up is never reused or indexed: its words
    # mean something else in another conversation.
    # Serving is off (EXACT_REUSE_SERVE); the earlier answer is re-checked instead.
    lookup = (exact_lookup(question, run.fresh) if EXACT_REUSE_SERVE and not run.previous
              else {"hit": False, "key": result_identity(question)[0][:12],
                    "reason": "follow-up" if run.previous else "serving off (re-checked)"})
    if lookup["hit"]:
        return exact_reuse_result(run, lookup, run_start)
    start_log(run)
    run.log("exact_reuse", key=lookup["key"], outcome="miss", reason=lookup["reason"])
    if not run.previous:
        run.prior, why = prior_answer(question, run.fresh)
        run.trace["prior_answer"] = (
            {k: run.prior[k] for k in ("key", "source_run", "run_dir", "completed_at",
                                       "age_hours", "policy_version")}
            | {"found": True, "passages": len(run.prior.get("cited") or [])}
            if run.prior else {"found": False, "reason": why})
        run.log("prior_answer", **run.trace["prior_answer"])

    state = ask_research(run)
    if state is None:
        state = search_research(run, run.planned)
    (question, depth, requirements, search_plan, reuse, raw, candidates, candidate_chars, clipped,
     titles, selected, context_ids, coverage, final, downgrades, map_entries, decision,
     evidence, ev, sources, secondary, secondary_text, final_selected, repaired) = (
        state[k] for k in STATE_KEYS)

    answer = (decision.get("answer") or "").strip()
    if not answer:
        run.fail("reasoner returned an empty answer")
    run.save("answer.md", answer)
    run.writing(False)
    run.emit("answer", answer=answer)
    checked = map_entries
    if bypassed(run):
        # Unjudged hits carry no selector labels, so the map lists none of them; the reasoner's
        # synthesis may still cite any evidence hit (it decides what the answer used).
        checked = map_entries + [{"requirement_id": None, "relations": [], "changed": [],
                                  "statements": [{"hit_id": h["hit_id"], "scope": "unclear"}
                                                 for h in final_selected]}]
    synthesis, synthesis_issues = check_synthesis(decision, checked)
    # Grounding: quotes and numbers are checked against everything the answer pass read
    # (primary evidence and the community records); a quote found in neither is a failure.
    grounded_in = evidence + ("\n\n" + secondary_text if secondary_text else "")
    # Quotes and numbers the user wrote are theirs, not grounding failures
    grounded_in += "\n\n" + user_text(run.question, run.standalone, run.previous, run.related)
    checks = {"grounding_failures": ungrounded_quotes(answer, grounded_in),
              "unverified_numbers": ungrounded_quantities(answer, grounded_in),
              "ungrounded_percentages": ungrounded_percentages(answer, evidence),
              "threshold_phrases": threshold_phrases(answer, evidence),
              "unsourced_mechanism_verbs": unsourced_mechanism_verbs(answer, evidence),
              "synthesis_issues": synthesis_issues}
    # Each quotation must be in the passage it cites; unknown ids are flagged
    cite = citation_checks(answer, evidence, secondary_text)
    checks.update(citation_unknown_ids=cite["unknown_ids"],
                  citation_misattributed=cite["misattributed_quotes"],
                  citation_uncited_quotes=cite["uncited_quotes"],
                  **({"citation_in_short_answer": True} if cite["short_answer_cited"] else {}))
    citations = build_citations(answer, sources, secondary_text)
    for name, values in checks.items():
        if values:
            run.log(f"answer_{name}", values=values)
    total = time.monotonic() - run_start
    # The non-stage intervals, so the listed rows sum to Total.
    run.times.append(("Progress output", run.output_wait, None))
    run.times.append(("Other", total - sum(secs for _, secs, _ in run.times), None))
    stages = [{"stage": label, "seconds": round(secs, 1), "chars": chars}
              for label, secs, chars in run.times]
    run.log("timing", stages=stages, total_seconds=round(total, 1))
    costs = [u["cost_usd"] for u in run.usage if isinstance(u["cost_usd"], (int, float))]
    summary = dict(
        depth=depth, requirements=requirements, search_plan=search_plan, coverage=final,
        selector_coverage=coverage, coverage_downgrades=downgrades, evidence_map=map_entries,
        synthesis=synthesis, checks=checks,
        memory=memory_summary(run, final_selected, secondary, bool(secondary_text)), reuse=reuse,
        searches=len(reuse["searches_fresh"]), raw_hits=len(raw),
        candidates=len(candidates), candidate_chars=candidate_chars, selected=len(selected),
        context_hits=len(context_ids), repair=repaired, evidence_chars=ev["chars"],
        evidence_budget=ev["budget_chars"], context_reduced=len(ev["context_reduced"]),
        fulltexts_fetched=ev["fulltext_fetched"], fulltexts_from_cache=ev["fulltext_from_cache"],
        stage_seconds=stages, total_seconds=round(total, 1),
        first_answer_seconds=run.first_answer_seconds, claude_usage=run.usage,
        claude_cost_usd=round(sum(costs), 4) if costs else None,
        tokens_by_model=tokens_by_model(run.usage),
        exact_reuse={k: lookup[k] for k in ("hit", "key", "reason")},
        prior_answer=run.trace.get("prior_answer"),
        version={"app": APP_VERSION, "commit": CODE_COMMIT},
        follow_up=({"question": run.question, "standalone": run.standalone,
                    "previous_question": run.previous["question"],
                    "previous_run": run.previous["run_dir"],
                    "related_turn": (run.related or {}).get("turn_id"),
                    "related_question": (run.related or {}).get("question"),
                    "turns_offered": len(run.previous.get("turns") or []),
                    "previous_passages": len(previous_candidates(
                        run.previous, run.related, run.reuse == ANSWER_FROM_TURN)),
                    # "answer_from_turn" = answered from earlier research (no new search)
                    "reuse": run.reuse}
                   if run.previous else None),
        retrieval=run.trace["retrieval"],
        # The NotebookLM ask (wall time, citations, passages recovered and from memory,
        # follow-up ask, cache hit) and, when it could not be used, the fallback's reason
        ask=run.trace["ask"])
    run.log("summary", **summary)
    trace = evidence_trace(run, titles)
    trace["coverage_downgrades"] = downgrades
    trace["stage_usage"] = stage_usage(run.usage)
    result = {
        "question": question, "answer": answer, "depth": depth,
        "search_queries": reuse["searches_fresh"], "sources": sources, "citations": citations,
        "run_dir": str(run.dir),
        "details": {**summary, "clipped": len(clipped),
                    "continuation_incomplete": len(ev["continuation_incomplete"]),
                    "evidence_blocks": ev["blocks"], "sources": len(sources), "trace": trace},
    }
    # The compact turn record a later question in this thread is planned and answered with
    result["turn"] = turn_record(run.question, run.standalone, answer, citations, run.dir,
                                 run.previous["run_dir"] if run.previous else None, sources)
    run.save(TURN_FILE, json.dumps(result["turn"], indent=1, ensure_ascii=False))
    # Memory counters in the result and trace are the same objects, so they include this write.
    persist_research(run, depth, requirements, run.trace["candidates"], final, final_selected,
                     synthesis, answer, result, titles)
    write_need_ledger(run, final)
    run.save("evidence-trace.json", json.dumps(trace, indent=1, ensure_ascii=False))
    run.log("done")
    if not run.previous:
        index_result(run, lookup)
    return result
