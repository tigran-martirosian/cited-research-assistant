"""Memory lookups, reuse of earlier answers and the research-need ledger.

Part of the research pipeline; research.py re-exports everything. See docs/architecture.md."""

import json
import os
import re
import threading
import time
import unicodedata
from pathlib import Path
import settings
from research_base import (
    ANSWER_THINKING_BUDGET,
    CACHE_DIR,
    CORPUS_EPOCH,
    CORPUS_VERSION,
    COVERAGE,
    COVERAGE_SYSTEM,
    DEPTH_MAX_SEARCHES,
    EVIDENCE_BUDGET,
    LEDGER_SYSTEM,
    LEGACY_CORPUS,
    MEMORY_CITED_MAX,
    MEMORY_COMMUNITY_MAX,
    MEMORY_PRIMARY_MAX,
    MEMORY_SECONDARY_MAX,
    NOTEBOOK,
    PIPELINE_POLICY_VERSION,
    PLANNER,
    PLANNER_SCHEMA,
    PLANNER_TEXT_SYSTEM,
    REASONER,
    REASONER_SCHEMA,
    REASONER_SYSTEM,
    RELATION_TYPES,
    REPAIRABLE_SCHEMA,
    REPAIR_MAX_SEARCHES,
    RESULT_FILE,
    RETRIEVAL_PARSE_VERSION,
    REUSE_DIR,
    REUSE_MAX_AGE_HOURS_WEAK_CORPUS,
    ResearchError,
    SCOPES,
    SEARCH_LIMIT,
    SECONDARY_CLAIM_CHARS,
    SECONDARY_WORDING_CHARS,
    SELECTOR,
    SELECTOR_MAX_OUTPUT_TOKENS,
    SELECTOR_SCHEMA,
    SELECTOR_SYSTEM,
    USES,
    clean,
)
from research_checks import (
    QUERY_STOPWORDS,
    source_date,
)
from research_plan import (
    load_turn,
    preview,
    query_terms_set,
)
from research_search import (
    bypassed,
    collapse_duplicates,
    continuation_reason,
    corpus_identity,
    corpus_mismatch,
    duplicate_reason,
    memory_disabled,
    open_memory,
    read_entry,
    search,
    select,
    sha256,
    too_old,
    write_json_atomic,
)


def memory_failed(run, stage, error):
    run.log("memory_error", stage=stage, error=repr(error))
    run.trace["memory"]["errors"].append({"stage": stage, "error": repr(error)[:300]})


def memory_keys(question, searches=(), case_frame=None, community=()):
    """The memory lookup keys: the raw question, every planner search query (component and
    vocabulary searches included; community-facet ones keyed "community_search"), and the
    planner's case-frame subject with its qualifiers when present; [(source, text)] without
    repeats."""
    community = set(community or ())
    keys = [("question", question)] + [
        ("community_search" if q in community else "planner_search", q) for q in searches or ()]
    if isinstance(case_frame, dict):
        quals = [q for q in case_frame.get("qualifiers") or [] if isinstance(q, str)]
        frame = " ".join(x for x in [case_frame.get("subject")] + quals if isinstance(x, str) and x)
        if frame.strip():
            keys.append(("case_frame", frame))
    seen, out = set(), []
    for source, text in keys:
        norm = " ".join((text or "").lower().split())
        if norm and norm not in seen:
            seen.add(norm)
            out.append((source, text))
    return out


def best_across_keys(store, keys, layer, per_key, min_score=0.5):
    """store.relevant for every key; each unit ranked by its best score across the keys (ties:
    more matched terms, then unit id). Returns (hits, per-key hit counts)."""
    best, counts = {}, []
    for source, text in keys:
        hits = store.relevant(text, layer, per_key, min_score)
        counts.append(len(hits))
        for h in hits:
            if h["unit_id"] not in best or h["score"] > best[h["unit_id"]]["score"]:
                best[h["unit_id"]] = {**h, "key": text, "key_source": source}
    ranked = sorted(best.values(), key=lambda x: (-x["score"], -len(x["matched"]), x["unit_id"]))
    return ranked, counts


# Community-lookup aliases; a key naming one name of a group is also looked up under
# the others (the community records use them interchangeably). Corpus-specific: these groups
# suit the sample corpus (sample_corpus/); edit them, and the Aliases list in
# prompts/planner.txt, for your own library.
COMMUNITY_ALIASES = (("expense claim", "expense report", "reimbursement claim"),
                     ("remote work", "work from home"))


def community_keys(keys):
    """The secondary (community) lookup keys: every (source, text) key spelling-
    normalized (ledger_key; alias words are never respelled), then each key naming a
    COMMUNITY_ALIASES name repeated with every other name of its group; [(source, text)] without
    repeats. A key found under several sources keeps its first source, except that a
    "community_search" source wins (it marks a community-facet key)."""
    try:
        vocab, index = corpus_vocabulary()
    except Exception:  # noqa: BLE001 - normalization is best effort
        vocab, index = None, None
    if vocab:
        vocab = {**vocab, **{w: 1 for g in COMMUNITY_ALIASES for a in g for w in a.split()}}
    out = {}
    for source, text in keys:
        norm = ledger_key(text, vocab, index)
        variants = [norm]
        for group in COMMUNITY_ALIASES:
            for name in sorted(group, key=len, reverse=True):
                pattern = r"\b" + re.escape(name) + r"\b"
                if re.search(pattern, norm):
                    variants += [re.sub(pattern, other, norm) for other in group if other != name]
                    break
        for v in variants:
            if v and (v not in out or source == "community_search"):
                out[v] = source
    return [(source, text) for text, source in out.items()]


# Community records are ranked by their overlap with the question's subject before the
# top MEMORY_SECONDARY_MAX are taken (4 of 5 records of one run were about a neighboring topic).
COMMUNITY_POOL = 20  # community records considered per lookup key before the subject ranking
# A whole-question key carries words no record uses ("possible upgrades that can be
# done"), which held every on-subject record under the 0.5 floor. Community records get a lower floor
# (subject_overlap and the planner's pick filter them), and each name of an alias group the
# question names is a key of its own, so every record naming the subject is considered.
COMMUNITY_MIN_SCORE = 0.25


def alias_pattern(name):
    return r"\b" + re.escape(name) + r"\b"


def subject_profile(subject):
    """(alias groups the subject names, stems of its other content words) (pure); None when the
    subject has neither. An alias group counts as one subject term under any of its names."""
    text = " ".join(str(subject or "").lower().split())
    groups = [g for g in COMMUNITY_ALIASES if any(re.search(alias_pattern(n), text) for n in g)]
    for g in groups:
        for n in sorted(g, key=len, reverse=True):
            text = re.sub(alias_pattern(n), " ", text)
    stems = {stem(w) for w in query_terms_set(text) if w not in SUBJECT_GENERIC}
    return (groups, stems) if groups or stems else None


def subject_overlap(profile, text):
    """How much of the subject a record's text names (pure): 2 per alias group named (any of its
    names) plus 1 per other subject stem. 0 when the subject names an alias group and the text
    names none of them, since the record is then about something else. Without a profile, 1."""
    if profile is None:
        return 1
    groups, stems = profile
    text = str(text or "").lower()
    named = sum(1 for g in groups if any(re.search(alias_pattern(n), text) for n in g))
    if groups and not named:
        return 0
    return 2 * named + len(stems & {stem(w) for w in re.findall(r"[\w'’-]+", text)})


def secondary_lookup(store, keys, info, subject=None, keep=MEMORY_SECONDARY_MAX):
    """Community records for the keys: up to COMMUNITY_POOL per key (score floor
    COMMUNITY_MIN_SCORE; every name of an alias group the `subject` names is a key too), ranked
    by their overlap with the `subject` (the user's question; see subject_overlap), then by best
    score across all keys; records with no overlap are dropped; the top `keep` are kept, plus up
    to MEMORY_COMMUNITY_MAX per "community_search" key in their own slots. Dropped records are
    listed in info["secondary_dropped"]. Returns (records, per-key hit counts)."""
    import research_memory as rm
    profile = subject_profile(subject)
    anchors = [("subject", name) for g in (profile or ((), ()))[0] for name in g]
    keys = list(keys) + [k for k in anchors if k[1] not in {text for _, text in keys}]
    ranked, counts = best_across_keys(store, keys, rm.SECONDARY, COMMUNITY_POOL,
                                      COMMUNITY_MIN_SCORE)
    community = [k for k in keys if k[0] == "community_search"]
    facet = best_across_keys(store, community, rm.SECONDARY, MEMORY_COMMUNITY_MAX)[0] if community else []
    records, dropped = {}, []

    def load(hit):
        if hit["unit_id"] not in records:
            row = store.db.execute("SELECT * FROM units WHERE unit_id = ?", (hit["unit_id"],)).fetchone()
            claim = store.secondary_claim(hit["unit_id"]) or {
                "unit_id": row["unit_id"], "claim_text": row["text"], "platform": row["platform"],
                "author": row["author"], "url": row["url"], "source_date": row["source_date"],
                "community": row["source_title"], "record_id": row["source_id"],
                "claim_type": row["kind"] or "unclassified", "verification": "unverified",
                "links": [], "primary_refs": []}
            overlap = subject_overlap(profile, f"{row['text']} {claim.get('claim_text') or ''} "
                                               f"{claim.get('context') or ''}")
            records[hit["unit_id"]] = (row, claim, overlap)
            if not overlap:
                dropped.append({"unit_id": hit["unit_id"], "score": hit["score"],
                                "key": hit.get("key"),
                                "reason": "no overlap with the question's subject",
                                "preview": preview(row["text"] or "")})
        return records[hit["unit_id"]][2]

    ranked = [h for h in ranked if load(h)]
    ranked.sort(key=lambda h: -records[h["unit_id"]][2])  # stable: best score within a tie
    facet = [h for h in facet if load(h)]
    hits = ranked[:keep]
    # A community-facet search queries secondary memory on its own, with its own
    # slots, so the claims it finds do not compete with the other keys' matches.
    if community:
        have = {h["unit_id"] for h in hits}
        extra = [dict(h, community_facet=True) for h in facet if h["unit_id"] not in have]
        for h in hits:
            if any(f["unit_id"] == h["unit_id"] for f in facet):
                h["community_facet"] = True
        hits = hits + extra
        info["community_facet"] = {"keys": [t for _, t in community],
                                   "hits": [h["unit_id"] for h in facet]}
    kept = {h["unit_id"] for h in hits}
    info["secondary_dropped"] = dropped + [
        {"unit_id": h["unit_id"], "score": h["score"], "key": h.get("key"),
         "reason": f"ranked below the top {keep}",
         "preview": preview(records[h["unit_id"]][0]["text"] or "")}
        for h in ranked if h["unit_id"] not in kept]
    secondary = []
    for hit in hits:
        row, claim, overlap = records[hit["unit_id"]]
        secondary.append({**hit, "claim": claim, "subject_overlap": overlap,
                          "metadata": rm.loads(row["metadata"]) or {}})
    info["community_keys"] = [{"source": src, "key": text, "hits": n}
                              for (src, text), n in zip(keys, counts)]
    return secondary, counts


def lookup_keys_for_community(run, fact_questions, search_plan=()):
    """The community lookup keys for a run: the user's question, the standalone rewrite
    and the planner's community-facet searches as "community_search" keys, and every fact
    question (follow-up ones included), through community_keys."""
    keys = [("question", run.question), ("community_search", run.standalone)]
    keys += [("community_search", s["query"]) for s in search_plan or ()
             if s.get("type") == "community"]
    keys += [("fact_question", q) for q in fact_questions or () if q]
    return community_keys(keys)


def community_lookup(run, keys, subject=None, keep=MEMORY_SECONDARY_MAX):
    """The secondary lookup alone (again after follow-up fact questions, with the
    extended keys), ranked against `subject`, top `keep` (see secondary_lookup). Returns the
    records, or None when memory is unavailable or fails."""
    try:
        store = open_memory(create=False)
        if store is None:
            return None
        with store:
            return secondary_lookup(store, keys, run.trace["memory"], subject, keep)[0]
    except Exception as e:  # noqa: BLE001 - memory is optional
        memory_failed(run, "community_lookup", e)
        return None


def add_verification_facts(facts, verifications, secondary):
    """Link each verification to its fact question and community record (in place): the fact
    gains "verifies" [unit_id], the record a "check" {"question", "search", "fact"}."""
    by_q = {f["question"]: f for f in facts}
    for v in verifications or []:
        f = by_q.get(v["question"])
        if f:
            f["verifies"] = [v["unit_id"]]
        for s in secondary or []:
            if s["unit_id"] == v["unit_id"]:
                s["check"] = {"question": v["question"], "search": v["search"],
                              **({"fact": f["id"]} if f else {})}


def verification_searches(run, facts, candidates, titles, round_n, unanswered_only):
    """Run the verification questions' search strings as source searches, so a failed
    or uncited ask does not hide the passage where the corpus author said it: in round 1 only those whose
    fact question brought no passage, in the follow-up round every one not searched yet. A hit
    is tagged with the verification's fact id (a known passage it repeats gains the id too).
    Returns (raw hits, new candidates, collapsed against `candidates`); a failed search only
    logs."""
    todo = []
    for v in run.verifications:
        f = next((x for x in facts if x["question"] == v["question"]), None)
        if not v.get("searched") and not (unanswered_only and f and f.get("passages")):
            todo.append((v, f))
    if not todo:
        return [], []
    queries = list(dict.fromkeys(v["search"] for v, _ in todo))
    try:
        raw, new = search(run, queries, round_n, known=candidates, label=f"{round_n}v")
    except ResearchError as e:
        run.log("verification_search", round=round_n, queries=queries, error=str(e)[:300])
        return [], []
    collapse_duplicates(run, new, titles, round_n, known=candidates)
    for v, f in todo:
        v["searched"] = True
        if f is None:
            continue
        found = {r.get("candidate") for r in raw if r["query"] == v["search"]}
        for c in list(candidates) + new:
            if c["hit_id"] in found:
                c["facts"] = list(dict.fromkeys((c.get("facts") or []) + [f["id"]]))
        f["searched"] = v["search"]
        f["passages"] = sum(1 for c in list(candidates) + new if f["id"] in (c.get("facts") or []))
    run.log("verification_search", round=round_n, queries=queries, raw_hits=len(raw),
            new_candidates=len(new))
    return raw, new


def settle_checks(secondary, facts):
    """Record each check's outcome on its record (in place): the fact question's origin (asked,
    reused, failed) and how many passages it brought."""
    by_id = {f["id"]: f for f in facts}
    for s in secondary or []:
        f = by_id.get((s.get("check") or {}).get("fact"))
        if f:
            s["check"].update(origin=f["origin"], passages=f.get("passages", 0))


def memory_lookup(run, question, keys=None, secondary_keys=None, subject=None,
                  with_secondary=True):
    """Remembered primary passages and secondary claims relevant to the question (see
    MemoryStore.relevant: deterministic FTS + term-weight coverage, no model), looked up with
    every key of memory_keys (default: the question alone) and capped after ranking by best
    score; community records use `secondary_keys` when given (see community_keys). Returns
    (primary, secondary); both empty when memory is unavailable or fails."""
    info = run.trace["memory"]
    keys = keys or [("question", question)]
    try:
        store = open_memory(create=False)
        if store is None:
            info["status"] = "disabled" if memory_disabled() else "no_database"
            return [], []
        import research_memory as rm
        corpus = corpus_identity()
        with store:
            primary = []
            hits, p_counts = best_across_keys(store, keys, rm.PRIMARY, MEMORY_PRIMARY_MAX * 2)
            for hit in hits:
                if len(primary) >= MEMORY_PRIMARY_MAX:
                    break
                row = store.db.execute("SELECT * FROM units WHERE unit_id = ?", (hit["unit_id"],)).fetchone()
                if row["source_id"] is None:  # a passage needs its source to be located and cited
                    continue
                if not discovered_in_corpus(store, hit["unit_id"], corpus):
                    info["other_corpus"] = info.get("other_corpus", 0) + 1
                    continue
                primary.append({**hit, "text": row["text"], "source_id": row["source_id"],
                                "source_title": row["source_title"]})
            # Passages earlier answers cited for a matching question, rewrite or
            # requirement (keyed by the question and the planner's searches)
            cited_keys = [k for k in keys if k[0] in ("question", "planner_search")]
            best = {}
            for _, text in cited_keys:
                for h in store.cited_relevant(text, MEMORY_CITED_MAX * 2):
                    if h["unit_id"] not in best or h["score"] > best[h["unit_id"]]["score"]:
                        best[h["unit_id"]] = {**h, "key": text}
            have, cited = {p["unit_id"] for p in primary}, []
            for hit in sorted(best.values(), key=lambda x: (-x["score"], x["unit_id"])):
                if len(cited) >= MEMORY_CITED_MAX:
                    break
                row = store.db.execute("SELECT * FROM units WHERE unit_id = ?", (hit["unit_id"],)).fetchone()
                if (row is None or row["source_id"] is None or row["layer"] != rm.PRIMARY
                        or not discovered_in_corpus(store, hit["unit_id"], corpus)):
                    continue
                cited.append(hit["unit_id"])
                if hit["unit_id"] in have:
                    next(p for p in primary if p["unit_id"] == hit["unit_id"])["cited_before"] = True
                    continue
                primary.append({**hit, "text": row["text"], "source_id": row["source_id"],
                                "source_title": row["source_title"], "cited_before": True})
            info["cited_before"] = cited
            secondary, s_counts = ([], [None] * len(keys)) if not with_secondary else (
                secondary_lookup(store, secondary_keys or keys, info, subject))
            if secondary_keys or not with_secondary:
                s_counts = [None] * len(keys)
            info["lookup_keys"] = [
                {"source": src, "key": " ".join(rm.query_terms(text)), "primary_hits": pc,
                 "secondary_hits": sc} for (src, text), pc, sc in zip(keys, p_counts, s_counts)]
        info["status"] = "ok"
        return primary, secondary
    except Exception as e:  # noqa: BLE001 - memory is optional
        memory_failed(run, "lookup", e)
        info["status"] = "error"
        return [], []


def merge_memory_primary(run, candidates, remembered, titles):
    """Add remembered primary passages to the round-1 candidates. A remembered passage that a
    fresh hit already contains (same source; identical or contained text) is not added again: the
    fresh candidate records the memory unit instead. Others become candidates like search hits,
    with origin "memory", and go through continuation, selection and evidence unchanged: they are
    primary evidence."""
    info = run.trace["memory"]
    for m in remembered:
        probe = {"source_id": m["source_id"], "text": m["text"], "start": None, "end": None}
        same = next((c for c in candidates
                     if c["source_id"] == m["source_id"] and duplicate_reason(c, probe)), None)
        entry = {"unit_id": m["unit_id"], "score": m["score"], "matched": m["matched"],
                 "source": m["source_title"] or m["source_id"], "preview": preview(m["text"])}
        if same is not None:
            same.setdefault("memory_units", []).append(m["unit_id"])
            info["primary"].append({**entry, "hit_id": same["hit_id"], "merged_into_fresh": True})
            continue
        hit_id = f"h{len(candidates) + 1}"
        reason = continuation_reason(m["text"])
        c = {"hit_id": hit_id, "source_id": m["source_id"], "text": m["text"], "start": None,
             "end": None, "found_by": [{"query": "(research memory)", "rank": None, "start": None,
                                        "end": None}],
             "raw_ids": [], "rank": None, "needs_continuation": reason is not None,
             "continuation_reason": reason, "origin": "memory", "memory_units": [m["unit_id"]]}
        if m.get("cited_before"):
            c["cited_before"] = True
        candidates.append(c)
        run.trace["candidates"].append(c)
        if m["source_title"] and not titles.get(m["source_id"]):
            titles[m["source_id"]] = m["source_title"]
        info["primary"].append({**entry, "hit_id": hit_id, "merged_into_fresh": False})
    run.log("memory_primary", candidates=[(p["unit_id"], p["hit_id"], p["merged_into_fresh"])
                                          for p in info["primary"]])


def capture_primary(run, raw, candidates, titles, round_n, depth=None, requirements=(), searches=()):
    """Persist this round's exact NotebookLM passages into primary memory (research_memory's
    dedup: the same text from the same source stays one unit; each rediscovery is a discovery).
    Only raw search-hit text is stored; a recovered continuation goes into the discovery's
    metadata, never into the passage."""
    written = run.trace["memory"]["written"]
    try:
        store = open_memory(create=True)
        if store is None:
            return
        import research_memory as rm
        by_raw = {r: c for c in candidates for r in c.get("raw_ids", [])}
        seen = time.strftime("%Y-%m-%dT%H:%M:%S")
        corpus = {k: v for k, v in corpus_identity().items() if k != "strength"}
        with store:
            if round_n == 1:
                store.add_run(run.dir.name, run.question, depth, seen, str(run.dir), None,
                              requirements, [{"query": q} for q in searches])
            for r in raw:
                title = titles.get(r["source_id"])
                uid = rm.unit_id_for(rm.PRIMARY, rm.primary_key(r["source_id"], title),
                                     rm.fingerprint(r["text"]))
                existed = store.layer(uid) is not None and uid not in run.cache_units
                run.cache_units.discard(uid)
                c = by_raw.get(r["raw_id"]) or {}
                meta = {k: r[k] for k in ("start", "end") if r.get(k) is not None}
                meta.update({k: c[k] for k in ("hit_id", "continuation_status", "continuation_text")
                             if c.get(k)})
                meta["corpus"] = corpus
                if r.get("origin") == "cache":
                    meta.update(cached_from=r.get("cached_from"), retrieved_at=r.get("retrieved_at"))
                before = store.db.execute("SELECT count(*) FROM discoveries").fetchone()[0]
                uid = store.record_retrieval(r["text"], run.dir.name, r["query"], r.get("rank"), round_n,
                                             "notebooklm_cache" if r.get("origin") == "cache"
                                             else "notebooklm", r["raw_id"], r["source_id"], title,
                                             source_date(title), seen, meta)
                written["units_seen" if existed else "units_new"] += 1
                written["discoveries"] += store.db.execute(
                    "SELECT count(*) FROM discoveries").fetchone()[0] - before
                if c:
                    c.setdefault("memory_units", [])
                    if uid not in c["memory_units"]:
                        c["memory_units"].append(uid)
        run.log("memory_capture", round=round_n, **written)
    except Exception as e:  # noqa: BLE001 - memory is optional
        memory_failed(run, f"capture-{round_n}", e)


def secondary_evidence(run, secondary):
    """The secondary claims as reasoner text, each visibly SECONDARY with its claim type,
    verification, provenance and original ids (never as SOURCE/PASSAGE); None when there are none.
    without the member's name or handle (the answer and its citations stay anonymous;
    Research Details keeps the author)."""
    if not secondary:
        return None
    try:
        import research_memory as rm
        blocks = []
        for n, s in enumerate(secondary, 1):
            claim, md = dict(s["claim"], author=None), s["metadata"]
            # A record rewritten by tools/community_statements.py is shown as its
            # plain-English statement, without platform, record ids or the raw chat wording.
            statement = clean(md.get("statement"), SECONDARY_WORDING_CHARS)
            if statement:
                claim.update(claim_text=statement, platform="community member", community=None,
                             source_date=(claim.get("source_date") or "")[:10] or None)
            else:
                claim["claim_text"] = clean(claim["claim_text"], SECONDARY_CLAIM_CHARS)
            lines = [f"SECONDARY [s{n}]", rm.secondary_evidence_block(claim)]
            record = claim.get("record_id")
            ids = md.get("original_ids") if isinstance(md.get("original_ids"), dict) else {}
            other = "; ".join(f"{k}: {', '.join(map(str, v))}" for k, v in ids.items()
                              if isinstance(v, list) and v)
            if (record or other) and not statement:
                lines.append(f"RECORD: {record or '—'}" + (f" ({other})" if other else ""))
            if md.get("cross_platform_merged") and not statement:
                lines.append(f"PLATFORMS: {', '.join(md.get('platforms') or [])} (merged claim)")
            pv = md.get("primary_verification") if isinstance(md.get("primary_verification"), dict) else {}
            checks = [c.get("status") for c in pv.get("checks") or [] if isinstance(c, dict) and c.get("status")]
            if checks:
                lines.append("EARLIER VERIFICATION CHECKS (not a link to primary evidence): "
                             + ", ".join(checks))
            if claim.get("primary_refs"):
                lines.append(f"CITED PRIMARY REFERENCES (not in the evidence above): {len(claim['primary_refs'])}")
            check = s.get("check") or {}
            if check:  # A failed or missing check is inconclusive, never "not confirmed"
                how = []
                if check.get("fact") and check.get("origin") in ("asked", "reused"):
                    how.append(f"asked as FACT QUESTION {check['fact']} (see the passages under "
                               f"it and its NotebookLM finding)")
                elif check.get("fact"):
                    how.append("its NotebookLM ask " + ("failed" if check.get("origin") == "failed"
                                                        else "was not used"))
                if check.get("search"):
                    how.append(f"source search \"{check['search']}\"")
                lines.append(f"VERIFICATION: \"{check['question']}\" - " + "; ".join(how)
                             + ". Confirmed only when a PASSAGE in the evidence states it; "
                               "otherwise inconclusive: present it as reported in the community.")
            wording = None if statement else clean(claim.get("context"), SECONDARY_WORDING_CHARS)
            if wording:
                lines.append(f"SECONDARY WORDING (excerpt):\n{wording}")
            blocks.append("\n".join(lines))
        return "\n\n=====\n\n".join(blocks)
    except Exception as e:  # noqa: BLE001 - memory is optional
        memory_failed(run, "secondary", e)
        return None


# Community precision: words too generic to identify a case subject by themselves.
# Corpus-specific: these suit the sample corpus; list the words every record of your library uses.
SUBJECT_GENERIC = frozenset("employee employees company policy policies handbook author speaker".split())


def stem(word):
    """A crude English stem (pure): lowercase, common inflection suffixes removed."""
    w = word.lower().strip("'’-")
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 4 and w.endswith("es") and w[-3] in "sxzh":
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    elif len(w) > 5 and w.endswith(("ing", "ed")):
        w = w[:-3] if w.endswith("ing") else w[:-2]
    return w[:-1] if len(w) > 3 and w.endswith("e") else w


def subject_stems(subject):
    """The case subject's content-word stems (pure); generic words dropped unless nothing else
    is left."""
    words = [w for w in re.findall(r"[\w'’-]+", str(subject or "").lower())
             if w not in QUERY_STOPWORDS]
    specific = [w for w in words if w not in SUBJECT_GENERIC]
    return {stem(w) for w in (specific or words)}


def memory_summary(run, selected, secondary, used):
    """Memory activity for Research Details: remembered primary candidates, secondary candidates,
    what reached the reasoner, and passages written."""
    info = run.trace["memory"]
    kept = {h["hit_id"] for h in selected}
    info["secondary"] = [{"id": f"s{n}", "unit_id": s["unit_id"], "score": s["score"],
                          "matched": s["matched"], "key": s.get("key"),
                          "claim_type": s["claim"].get("claim_type"),
                          "platform": s["claim"].get("platform"), "author": s["claim"].get("author"),
                          "record_id": s["claim"].get("record_id"),
                          "verification": s["claim"].get("verification"),
                          "attribution_check": s.get("check"),
                          "preview": preview(s["claim"].get("claim_text") or "")}
                         for n, s in enumerate(secondary, 1)]
    info["retained"] = {
        "primary": [p["hit_id"] for p in info["primary"] if p["hit_id"] in kept],
        "fresh_with_memory": [h["hit_id"] for h in selected if h.get("memory_units") and h.get("origin") != "memory"],
        "secondary": [s["unit_id"] for s in secondary] if used else []}
    return info


def evidence_trace(run, titles):
    """Compact per-run trace answering: was a passage retrieved (raw), did it survive merge/dedupe
    (candidate), and did the selector keep it (decision). Previews only, never full passages."""
    raw = [{"round": r["round"], "id": r["raw_id"], "query": r["query"],
            "source": titles.get(r["source_id"]) or r["source_id"], "rank": r["rank"],
            "preview": preview(r["text"]), "candidate": r.get("candidate"), "merge": r.get("merge"),
            **{k: r[k] for k in ("origin", "cached_from", "retrieved_at", "citation", "recovery")
               if r.get(k)}}
           for r in run.trace["raw"]]
    decisions = {d["hit_id"]: d for d in run.trace["selector"]}
    candidates = []
    for c in run.trace["candidates"]:
        d = decisions.get(c["hit_id"], {})
        candidates.append({
            "id": c["hit_id"], "raw_ids": c.get("raw_ids", []),
            "source": titles.get(c["source_id"]) or c["source_id"], "preview": preview(c["text"]),
            "continuation": c.get("continuation_status") if c["needs_continuation"] else None,
            "role": d.get("role"), "covers": d.get("covers") or [], "reason": d.get("reason"),
            "kept": d.get("kept"), "context": d.get("context", False),
            **({"origin": c["origin"]} if c.get("origin") else {}),
            **({"memory_units": c["memory_units"]} if c.get("memory_units") else {}),
            **({"alternates": c["alternates"]} if c.get("alternates") else {}),
            **{k: d[k] for k in ("predicate", "scope", "applies_to", "use", "relations",
                          "reused_from") if k in d}})
    return {"raw": raw, "candidates": candidates, "memory": run.trace["memory"],
            "reuse_decision": run.trace["reuse_decision"],
            "selector_mode": run.trace["selector_mode"],
            "coverage_followup": run.trace.get("coverage_followup"),
            "cross_source": run.trace.get("cross_source", []),
            "referenced_recipes": run.trace.get("referenced_recipes"),
            "gemini_breaker": run.trace["gemini_breaker"], "ask": run.trace["ask"]}


# ---- research reuse ------------------------------------------------------------------------------
# Exact reuse: a completed result is served only for the same identity, the normalized
# question plus answer-affecting options, corpus identity and pipeline policy (see exact_lookup),
# before auth or any provider or model client. The retrieval cache serves a stored NotebookLM
# response only for the identical request on the same corpus identity (see retrieval_lookup).
# Identity is always decided deterministically, never by a model. Cache read and write errors
# are logged and count as misses; they never fail a request.
#
# Related-question reuse (established requirements, below) is kept but disabled by
# LEGACY_RELATED_REUSE_ENABLED.

def question_key(text):
    """Deterministic identity of a question: Unicode NFKC, case-folded, whitespace collapsed,
    trailing punctuation ignored."""
    text = " ".join(unicodedata.normalize("NFKC", text or "").casefold().split())
    return text.rstrip(" ?!.。？！…").strip()


def requirement_key(r):
    """Deterministic identity of an answer requirement: kind, exact-details flag and normalized
    text."""
    return f"{r.get('kind')}|{bool(r.get('exact'))}|{question_key(r.get('text'))}"


def fresh_requested(fresh=False):
    """A fresh run was asked for, by the request or by CRA_FRESH."""
    return fresh or os.environ.get("CRA_FRESH", "").strip().lower() in ("1", "on", "true", "yes")


def answer_options():
    """Request options and configuration that change the answer, as one JSON value."""
    return {"notebooks": sorted([NOTEBOOK]), "memory": not memory_disabled()}


def policy_fingerprint():
    """Hash of what decides the pipeline's behavior: the planner, selector and reasoner prompt
    templates and output schemas (the repair round uses the reasoner's), the configured model
    ids (never response model strings), retrieval and evidence limits, and
    PIPELINE_POLICY_VERSION for behavior these do not capture."""
    gemini = {"model": None, "enabled": None}
    try:
        from server import connections
        gemini = {"model": connections.worker.model(),
                  "enabled": not connections.CONNECTIONS["gemini"].disabled}
    except Exception:  # noqa: BLE001 - Gemini is optional; its absence is part of the policy
        pass
    return sha256({
        "version": PIPELINE_POLICY_VERSION,
        "prompts": [PLANNER_TEXT_SYSTEM, SELECTOR_SYSTEM, REASONER_SYSTEM, COVERAGE_SYSTEM,
                    LEDGER_SYSTEM],
        "schemas": [PLANNER_SCHEMA, SELECTOR_SCHEMA, REASONER_SCHEMA, REPAIRABLE_SCHEMA],
        "models": {"planner": PLANNER, "selector": gemini, "selector_fallback": SELECTOR,
                   "reasoner": REASONER, "coverage": COVERAGE,
                   "answer_thinking": ANSWER_THINKING_BUDGET},
        "limits": {"searches": DEPTH_MAX_SEARCHES, "search_limit": SEARCH_LIMIT,
                   "repair": REPAIR_MAX_SEARCHES, "evidence": EVIDENCE_BUDGET,
                   "memory": [MEMORY_PRIMARY_MAX, MEMORY_SECONDARY_MAX, MEMORY_CITED_MAX],
                   "selector_output": SELECTOR_MAX_OUTPUT_TOKENS,
                   "retrieval_parse": RETRIEVAL_PARSE_VERSION}})


def result_identity(question):
    """(index key, normalized question, answer-affecting options) of a question."""
    nq, options = question_key(question), answer_options()
    return sha256({"question": nq, "options": options}), nq, options


def exact_lookup(question, fresh=False):
    """Look the question up in the exact-result index, touching no provider or model client.
    Returns {"hit", "key" (prefix), "reason" (why it missed, None on a hit)} and, on a hit, the
    source run, its age, corpus identity and policy match, and the stored "result"."""
    key, nq, options = result_identity(question)
    out = {"hit": False, "key": key[:12], "reason": None}
    if fresh_requested(fresh):
        out["reason"] = "bypassed (fresh run)"
        return out
    try:
        entry, reason = read_entry(REUSE_DIR / "results" / f"{key}.json")
        corpus = corpus_identity()
        if entry is not None:
            if entry.get("question") != nq or entry.get("options") != options:
                reason = "no entry"
            else:
                reason = (corpus_mismatch(entry.get("corpus"), corpus)
                          or ("pipeline policy changed" if entry.get("policy")
                              != policy_fingerprint() else None)
                          or too_old(corpus, entry.get("completed_ts")))
        result = None
        if reason is None:
            try:
                result = json.loads(Path(entry["result_path"]).read_text(encoding="utf-8"))
            except (OSError, ValueError, KeyError, TypeError):
                pass
            if not (isinstance(result, dict) and (result.get("answer") or "").strip()
                    and isinstance(result.get("details"), dict)):
                reason = "source run missing or corrupt"
    except Exception as e:  # noqa: BLE001 - a failed lookup is a miss
        reason = f"lookup error ({e!r})"[:200]
    if reason is not None:
        out["reason"] = reason
        return out
    out.update(hit=True, source_run=entry.get("run_id"), source_run_dir=entry.get("run_dir"),
               completed_at=entry.get("completed_at"),
               age_hours=round((time.time() - entry["completed_ts"]) / 3600, 2),
               corpus=entry["corpus"], corpus_strength=corpus["strength"], policy_match=True,
               result=result)
    return out


def prior_answer(question, fresh=False):
    """The latest completed answer to the same question identity (the exact-result
    index entry), for this run to re-check instead of serving it: (record, None) or (None, why
    it missed). The record is the earlier run's turn record (question, short answer, headings,
    cited passages) plus its full answer, source run and age. Pipeline policy and age are not
    checked, since the answer is re-derived from evidence; the corpus notebooks and epoch must
    match, since its passages come from them."""
    if fresh_requested(fresh):
        return None, "bypassed (fresh run)"
    key, nq, options = result_identity(question)
    try:
        entry, reason = read_entry(REUSE_DIR / "results" / f"{key}.json")
        if entry is not None and (entry.get("question") != nq or entry.get("options") != options):
            reason = "no entry"
        if reason is None:
            reason = corpus_mismatch(entry.get("corpus"), corpus_identity())
        if reason is None:
            folder = Path(entry["run_dir"])
            turn = load_turn(folder)
            answer = (json.loads((folder / RESULT_FILE).read_text(encoding="utf-8"))
                      .get("answer") or "").strip()
            if not answer:
                reason = "source run missing or corrupt"
    except Exception as e:  # noqa: BLE001 - a failed lookup is a miss
        reason = f"lookup error ({e!r})"[:200]
    if reason is not None:
        return None, reason
    ts = entry.get("completed_ts")
    return {**turn, "answer": answer, "key": key[:12], "source_run": entry.get("run_id"),
            "run_dir": entry.get("run_dir"), "completed_at": entry.get("completed_at"),
            "age_hours": round((time.time() - ts) / 3600, 2) if isinstance(ts, (int, float))
            else None, "policy_version": entry.get("policy_version")}, None


def prior_block(prior):
    """The EARLIER ANSWER block for the answer pass (pure), or None: the earlier answer to this
    same question with its citation marks removed (they numbered another run's evidence; the
    passages it cited are in this run's evidence, marked as from the earlier turn)."""
    if not prior:
        return None
    text = re.sub(r"\s*\[(?:h|s)\d+(?:\s*[,;]\s*(?:h|s)?\d+)*\]", "", prior["answer"])
    when = f", {prior['age_hours']:.0f} h ago" if prior.get("age_hours") is not None else ""
    return f"(answered{when})\n\n{text.strip()}"


def start_log(run):
    """Create the run's log folder (its run-history record) and record the question."""
    slug = re.sub(r"[^a-z0-9]+", "-", run.question.lower()).strip("-")[:50]
    run.dir = settings.LOGS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{slug}"
    run.dir.mkdir(parents=True)
    run.save("question.txt", run.question)
    run.log("start", question=run.question)


def exact_reuse_result(run, lookup, run_start):
    """The stored result of an identical earlier question, unchanged, with details.exact_reuse
    naming its source. Records a lightweight run-history entry of type exact_reuse (zero usage,
    never indexed). No provider or model client is constructed."""
    info = {k: lookup[k] for k in ("hit", "key", "source_run", "source_run_dir", "completed_at",
                                   "age_hours", "corpus", "corpus_strength", "policy_match")}
    for stage in ("auth", "plan", "search", "continuation", "select", "context", "reason",
                  "repair", "check", "read", "write"):
        run.emit("stage_skip", stage=stage, detail="Reused an identical earlier result")
    try:
        start_log(run)
        info["record_dir"] = str(run.dir)
        run.log("exact_reuse", key=info["key"], outcome="hit", source_run=info["source_run"],
                age_hours=info["age_hours"], corpus_strength=info["corpus_strength"])
        run.save("exact-reuse.json", json.dumps(
            {"type": "exact_reuse", **info, "usage": [], "claude_cost_usd": 0,
             "seconds": round(time.monotonic() - run_start, 2)}, indent=1, ensure_ascii=False))
    except OSError as e:  # the record is optional; the reused result is still served
        info["record_error"] = repr(e)[:200]
    info["seconds"] = round(time.monotonic() - run_start, 2)
    result = lookup["result"]
    result = {**result, "details": {**result["details"], "exact_reuse": info}}
    run.emit("answer", answer=result["answer"])
    return result


def index_result(run, lookup):
    """Point the exact-result index at this completed run, after its result.json is durably
    written. A newer completed run of the same key supersedes the older entry."""
    try:
        path = run.dir / RESULT_FILE
        if not path.is_file():
            run.log("exact_index", key=lookup["key"], written=False, reason="result not saved")
            return
        key, nq, options = result_identity(run.question)
        now = time.time()
        write_json_atomic(REUSE_DIR / "results" / f"{key}.json", {
            "version": 1, "question": nq, "options": options, "policy": policy_fingerprint(),
            "policy_version": PIPELINE_POLICY_VERSION, "corpus": corpus_identity(),
            "run_id": run.dir.name, "run_dir": str(run.dir), "result_path": str(path),
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now)),
            "completed_ts": now})
        run.log("exact_index", key=key[:12], written=True)
    except Exception as e:  # noqa: BLE001 - a failed index write only costs a later miss
        run.log("exact_index", key=lookup["key"], written=False, reason=repr(e)[:200])


def discovered_in_corpus(store, unit_id, corpus):
    """Whether a primary unit was retrieved at least once under the current corpus identity.
    Discoveries recorded before they carried one count as LEGACY_CORPUS."""
    for row in store.db.execute("SELECT metadata FROM discoveries WHERE unit_id = ?", (unit_id,)):
        try:
            md = json.loads(row["metadata"]) if row["metadata"] else {}
        except ValueError:
            continue
        stored = md.get("corpus", LEGACY_CORPUS) if isinstance(md, dict) else LEGACY_CORPUS
        if corpus_mismatch(stored, corpus) is None:
            return True
    return False


def established_requirements(run, requirements):
    """The current requirements an earlier completed run already established: a requirement with
    the same key (see requirement_key) that its selector rated covered, where every passage
    behind that rating is a kept primary unit whose recorded judgment covers it. Returns
    {current requirement id: {"run_id", "requirement_id" (the earlier id), "rows" (the earlier
    selection records, with each unit's text and source)}}. Similar wording alone never counts."""
    found = {}
    try:
        store = open_memory(create=False)
        if store is None:
            return found
        import research_memory as rm
        wanted = {requirement_key(r): r["id"] for r in requirements}
        with store:
            for prior in store.completed_runs(CORPUS_VERSION):
                md = prior["metadata"]
                prior_reqs = {x.get("id"): x for x in md.get("requirements") or []
                              if isinstance(x, dict)}
                selections = None
                for cov in md.get("coverage") or []:
                    prior_req = prior_reqs.get(cov.get("requirement_id"))
                    if not prior_req or cov.get("status") != "covered":
                        continue
                    rid = wanted.get(requirement_key(prior_req))
                    if rid is None or rid in found:
                        continue
                    if selections is None:
                        selections = store.run_selections(prior["run_id"])
                    rows = [selections.get((1, h)) for h in cov.get("hit_ids") or []]
                    if not rows or any(s is None or s["layer"] != rm.PRIMARY or s["kept"] != 1
                                       or not s["source_id"] or prior_req["id"] not in s["covers"]
                                       or s["role"] not in ("CORE", "CONTRAST", "SUPPORT")
                                       for s in rows):
                        continue
                    found[rid] = {"run_id": prior["run_id"], "requirement_id": prior_req["id"],
                                  "rows": rows}
                if len(found) == len(wanted):
                    break
    except Exception as e:  # noqa: BLE001 - memory is optional; failure means fresh research
        memory_failed(run, "established", e)
        return {}
    run.log("established_requirements", requirements={
        rid: {"run_id": e["run_id"], "requirement_id": e["requirement_id"],
              "units": [s["unit_id"] for s in e["rows"]]} for rid, e in found.items()})
    return found


def add_established(run, candidates, established, titles):
    """Add the passages behind established requirements to the round-1 candidates, each with its
    earlier selector judgment (covers mapped to the current requirement ids, relations to the
    other reused hits of the same earlier run). A passage a fresh hit already contains is not
    added again: the fresh candidate takes the reused judgment. Returns {hit_id: {"decision",
    "context", "run_id"}}."""
    info = run.trace["memory"]["reuse"]
    current = {(e["run_id"], e["requirement_id"]): rid for rid, e in established.items()}
    units = {}
    for rid, e in established.items():
        info["requirements"].append({"id": rid, "from_run": e["run_id"],
                                     "from_requirement": e["requirement_id"]})
        for row in e["rows"]:
            units.setdefault(row["unit_id"], []).append((e["run_id"], row))
    reused, hit_of = {}, {}
    for uid, rows in units.items():
        run_id, row = rows[0]
        probe = {"source_id": row["source_id"], "text": row["text"], "start": None, "end": None}
        same = next((c for c in candidates if c["hit_id"] not in reused
                     and c["source_id"] == row["source_id"] and duplicate_reason(c, probe)), None)
        if same is None:
            reason = continuation_reason(row["text"])
            same = {"hit_id": f"h{len(candidates) + 1}", "source_id": row["source_id"],
                    "text": row["text"], "start": None, "end": None,
                    "found_by": [{"query": "(established research)", "rank": None, "start": None,
                                  "end": None}],
                    "raw_ids": [], "rank": None, "needs_continuation": reason is not None,
                    "continuation_reason": reason, "origin": "established",
                    "memory_units": [uid]}
            candidates.append(same)
            run.trace["candidates"].append(same)
            if row["source_title"] and not titles.get(row["source_id"]):
                titles[row["source_id"]] = row["source_title"]
        elif uid not in same.setdefault("memory_units", []):
            same["memory_units"].append(uid)
        md = row["metadata"] or {}
        covers = [current[(r, x)] for r, s in rows for x in s["covers"] if (r, x) in current]
        reused[same["hit_id"]] = {
            "run_id": run_id, "relations": md.get("relations") or [],
            "context": any(s["context_requested"] == 1 for _, s in rows),
            "decision": {"role": row["role"], "covers": list(dict.fromkeys(covers)),
                         "reason": row["reason"] or "", "predicate": md.get("predicate") or "",
                         "predicate_verbatim": bool(md.get("predicate_verbatim")),
                         "scope": md.get("scope") if md.get("scope") in SCOPES else "unclear",
                         "applies_to": md.get("applies_to") or "",
                         "use": md.get("use") if md.get("use") in USES else "answer",
                         "relations": [], "reused_from": run_id}}
        hit_of[uid] = same["hit_id"]
        info["primary"].append({"unit_id": uid, "hit_id": same["hit_id"], "from_run": run_id,
                                "merged_into_fresh": same.get("origin") != "established",
                                "source": row["source_title"] or row["source_id"],
                                "preview": preview(row["text"])})
    for hid, r in reused.items():
        rels = r["decision"]["relations"]
        for x in r.pop("relations"):
            target = hit_of.get(x.get("unit_id")) if isinstance(x, dict) else None
            if (target and target != hid and x.get("type") in RELATION_TYPES
                    and reused[target]["run_id"] == r["run_id"]
                    and {"type": x["type"], "hit_id": target} not in rels):
                rels.append({"type": x["type"], "hit_id": target})
    run.log("established_candidates", hits={h: r["run_id"] for h, r in reused.items()})
    return reused


def select_with_reuse(run, question, depth, candidates, titles, requirements, established, reused):
    """Selection when some candidates carry an established judgment: those keep it (no selector
    call for them) and the selector judges only the other candidates, against all requirements.
    An established requirement stays covered by its reused passages (plus any fresh ones the
    selector says cover it); the others take the selector's coverage. Returns (selected, context
    hit ids, coverage) like select()."""
    info = run.trace["memory"]["reuse"]
    pending = [c for c in candidates if c["hit_id"] not in reused]
    info["selector_fresh"] = [c["hit_id"] for c in pending]
    info["selector_reused"] = list(reused)
    if not reused:
        return select(run, question, depth, candidates, titles, requirements)
    fresh, fresh_context, fresh_coverage = [], [], []
    if pending:
        fresh, fresh_context, fresh_coverage = select(run, question, depth, pending, titles,
                                                      requirements)
    ids = list(reused)
    for i in ids:
        run.trace["selector"].append({"round": 1, "hit_id": i, "kept": True,
                                      "context": reused[i]["context"], **reused[i]["decision"]})
        run.claims[i] = reused[i]["decision"]
    by_fresh = {c["requirement_id"]: c for c in fresh_coverage}
    coverage = []
    for r in requirements:
        if r["id"] in established:
            hit_ids = [i for i in ids if r["id"] in reused[i]["decision"]["covers"]]
            more = (by_fresh.get(r["id"]) or {}).get("hit_ids") or []
            coverage.append({"requirement_id": r["id"], "status": "covered",
                             "hit_ids": hit_ids + [i for i in more if i not in hit_ids],
                             "missing": "", "reused_from": established[r["id"]]["run_id"]})
        elif r["id"] in by_fresh:
            coverage.append(by_fresh[r["id"]])
        else:
            coverage.append({"requirement_id": r["id"], "status": "missing", "hit_ids": [],
                             "missing": "no new passages were found for it"})
    run.log("selector_coverage", round=1, coverage=coverage, reused=ids)
    by_id = {c["hit_id"]: c for c in candidates}
    selected = [by_id[i] for i in ids] + fresh
    context_ids = [i for i in ids if reused[i]["context"]] + fresh_context
    return selected, context_ids, coverage


def persist_research(run, depth, requirements, candidates, coverage, final_selected, synthesis,
                     answer, result, titles):
    """After a successful run, record its established structure in memory: every selector
    judgment (role, covers, claim structure, relations by unit), the relations between kept
    primary units, the answer as a DERIVED unit linked to the primary passages it used, and the
    run's requirements, coverage (with unit ids) and reuse identity. Then save the result for
    exact reuse. PRIMARY units stay exact source text; nothing inferred is stored as primary."""
    written = run.trace["memory"]["written"]
    run_id = run.dir.name
    try:
        store = open_memory(create=True)
        if store is not None:
            import research_memory as rm
            with store:
                units = {}
                for c in candidates:
                    uid = rm.unit_id_for(rm.PRIMARY, rm.primary_key(c["source_id"],
                                                                     titles.get(c["source_id"])),
                                         rm.fingerprint(c["text"]))
                    if store.layer(uid) == rm.PRIMARY:
                        units[c["hit_id"]] = uid
                final_ids = {h["hit_id"] for h in final_selected}
                for d in run.trace["selector"]:
                    uid = units.get(d["hit_id"])
                    if uid is None:
                        continue
                    rels = [{"type": x["type"], "unit_id": units[x["hit_id"]]}
                            for x in d.get("relations") or [] if x.get("hit_id") in units
                            and units[x["hit_id"]] != uid]
                    meta = {k: d[k] for k in ("predicate", "predicate_verbatim", "scope",
                                              "applies_to", "use", "reused_from") if k in d}
                    if rels:
                        meta["relations"] = rels
                    store.add_selection(uid, run_id, d["round"], d["hit_id"], d.get("role"),
                                        d.get("covers"), d.get("reason"), d.get("kept"),
                                        d.get("context"), d["hit_id"] in final_ids, meta or None)
                    written["selections"] += 1
                    if d.get("kept"):
                        for x in rels:
                            store.add_relationship(uid, x["type"], x["unit_id"],
                                                   metadata={"run_id": run_id, "by": "selector"})
                            written["relationships"] += 1
                used = [i for it in synthesis if it["treatment"] != "not_used"
                        for i in it["hit_ids"]] or [h["hit_id"] for h in final_selected]
                supports = [units[i] for i in dict.fromkeys(used) if i in units]
                answer_unit = None
                if supports:  # a derived conclusion always links to its primary support
                    retained = run.trace["memory"].get("retained") or {}
                    inspired = [u for u in retained.get("secondary", [])
                                if store.layer(u) == rm.SECONDARY]
                    answer_unit = store.add_derived(
                        answer, "research_answer", supports, inspired,
                        producer=f"research:{run_id}",
                        metadata={"run_id": run_id, "question": run.question,
                                  "corpus_version": CORPUS_VERSION,
                                  "synthesis": [{**it, "unit_ids": [units.get(i) for i in it["hit_ids"]]}
                                                for it in synthesis]})
                    written["derived"] += 1
                # Each cited passage with the question and requirement it was cited for
                memory_units = {c["hit_id"]: [u for u in c.get("memory_units") or []
                                              if not u.startswith("prev:")] for c in candidates}
                for row in rm.citation_rows(result):
                    uid = units.get(row["hit_id"]) or rm.unit_id_for(
                        rm.PRIMARY, rm.primary_key(row["source_id"], row["title"]),
                        rm.fingerprint(row["text"]))
                    if store.layer(uid) != rm.PRIMARY:
                        uid = next((u for u in memory_units.get(row["hit_id"]) or []
                                    if store.layer(u) == rm.PRIMARY), None)
                    if uid:
                        written["citations"] = written.get("citations", 0) + store.add_citation(
                            uid, run_id, row["question"], row["standalone"], row["requirement"])
                reuse = run.trace["memory"]["reuse"]
                store.add_run(run_id, run.question, depth, None, str(run.dir), {
                    "completed_research": True, "corpus_version": CORPUS_VERSION,
                    "question_key": question_key(run.question), "result_file": RESULT_FILE,
                    "requirements": [{**r, "exact": bool(r.get("exact")), "key": requirement_key(r)}
                                     for r in requirements],
                    "coverage": [{**c, "unit_ids": [units.get(i) for i in c["hit_ids"]]}
                                 for c in coverage],
                    "searches": {"performed": reuse["searches_fresh"],
                                 "skipped": reuse["searches_skipped"]},
                    "answer_unit": answer_unit,
                    "reused_requirements": reuse["requirements"]})
            run.log("memory_persist", **written)
    except Exception as e:  # noqa: BLE001 - memory is optional
        memory_failed(run, "persist", e)
    try:  # the run-history record exact reuse serves: written whole or not at all
        write_json_atomic(run.dir / RESULT_FILE, result)
    except (OSError, TypeError, ValueError) as e:
        memory_failed(run, "result", e)


# ---- research-need ledger and shadow reuse gate -----------------------------------------
# The planner's case frame gives a deterministic need signature (research_need.py). Each run is
# classified against the ledger (research_memory table research_needs) and, for SAME_NEED, the
# selection-reuse gate is evaluated and recorded in the trace. Shadow mode: the selector always
# runs and nothing recorded reaches any stage. Errors are logged and never fail a request.

def selector_policy():
    """Hash of what decides a selection: the selector prompt and schema, the configured selector
    models, the limits that shape its input and output, and PIPELINE_POLICY_VERSION."""
    gemini = {"model": None, "enabled": None}
    try:
        from server import connections
        gemini = {"model": connections.worker.model(),
                  "enabled": not connections.CONNECTIONS["gemini"].disabled}
    except Exception:  # noqa: BLE001 - Gemini is optional; its absence is part of the policy
        pass
    return sha256({"version": PIPELINE_POLICY_VERSION, "prompt": SELECTOR_SYSTEM,
                   "schema": SELECTOR_SCHEMA,
                   "models": {"selector": gemini, "selector_fallback": SELECTOR},
                   "limits": {"selector_output": SELECTOR_MAX_OUTPUT_TOKENS,
                              "search_limit": SEARCH_LIMIT,
                              "memory": [MEMORY_PRIMARY_MAX, MEMORY_SECONDARY_MAX]}})


def record_memory_lookup(run, question, remembered, secondary):
    """The memory lookup keys (question + planner searches + case frame; FTS terms of each), the
    hit count per key before capping, and the capped hit counts."""
    try:
        import research_memory as rm
        key = " ".join(rm.query_terms(question))
    except Exception:  # noqa: BLE001 - trace only
        key = None
    run.trace["reuse_decision"]["memory_lookup"] = {
        "key_source": "question+planner", "key": key,
        "keys": run.trace["memory"].get("lookup_keys") or [],
        "primary_hits": len(remembered), "secondary_hits": len(secondary)}


def selection_units(units, selected, context_ids, coverage, decisions):
    """The round-1 selection as evidence structuring consumed it (kept hits in priority order,
    context hits, coverage, the selector's decisions) with every hit id rewritten as its primary
    unit id; None when any id has no unit."""
    ids = ([s["hit_id"] for s in selected] + list(context_ids) + [d["hit_id"] for d in decisions]
           + [i for c in coverage for i in c["hit_ids"] + c.get("leads", [])])
    if any(i not in units for i in ids):
        return None
    out = {}
    for d in decisions:
        item = {k: v for k, v in d.items() if k not in ("round", "hit_id")}
        if item.get("relations"):
            item["relations"] = [{**x, "hit_id": units.get(x.get("hit_id"))}
                                 for x in item["relations"]]
        out[units[d["hit_id"]]] = item
    return {"units": [units[s["hit_id"]] for s in selected],
            "context": [units[i] for i in context_ids],
            "coverage": [{**c, "hit_ids": [units[i] for i in c["hit_ids"]],
                          **({"leads": [units[i] for i in c["leads"]]} if "leads" in c else {})}
                         for c in coverage],
            "decisions": out}


def need_shadow(run, requirements, candidates, titles, selected, context_ids, coverage,
                selector_primary):
    """Classify this run's research need against the ledger and evaluate the reuse gate (shadow:
    recorded in the trace, never acted on); keep the need record for write_need_ledger. A
    bypassed round-1 selector made no selection to classify or reuse: recorded and skipped."""
    block = run.trace["reuse_decision"]
    if bypassed(run, 1):
        block["selector"] = "bypassed"
        block["stages"] = {"selector": "bypassed"}
        run.log("reuse_decision", **block)
        return
    try:
        import research_memory as rm
        import research_need as rn
        frame = rn.normalize_frame(run.case_frame_raw)
        signature = rn.need_signature(frame)
        policy, corpus = selector_policy(), corpus_identity()
        units, pool = {}, {}  # hit id -> unit id; selector-input unit id -> origin
        for c in candidates:
            uid = rm.unit_id_for(rm.PRIMARY, rm.primary_key(c["source_id"],
                                                             titles.get(c["source_id"])),
                                 rm.fingerprint(c["text"]))
            units[c["hit_id"]] = uid
            pool.setdefault(uid, "memory" if c.get("origin") == "memory" else "retrieval")
        decisions = [d for d in run.trace["selector"] if d["round"] == 1]
        facets = sorted({r["kind"] for r in requirements})
        run.need = {"frame": frame, "signature": signature, "policy": policy, "corpus": corpus,
                    "requirements": requirements, "facets": facets, "input_units": list(pool),
                    "selection": selection_units(units, selected, context_ids, coverage,
                                                 decisions),
                    "selection_args": (units, selected, context_ids, decisions),
                    "selector_primary": selector_primary}
        situation = match = diff = None
        resolvable, ledger = set(), "no_frame"
        if frame:
            store = open_memory(create=False)
            ledger = "ok" if store else ("disabled" if memory_disabled() else "no_database")
            if store is not None:
                with store:
                    situation, match, diff = rn.classify(frame,
                                                         store.needs_for_subject(frame["subject"]))
                    if situation == "SAME_NEED" and match.get("selection_units"):
                        resolvable = store.primary_units_present(match["selection_units"])
        current = {"signature": signature, "selector_policy": policy, "corpus": corpus,
                   "pool": pool, "facets": facets, "reuse_disabled": fresh_requested(run.fresh)}
        block["need"] = {"version": rn.NEED_SIGNATURE_VERSION, "signature": signature,
                         "frame": frame, "situation": situation, "ledger": ledger,
                         "matched_need_id": match["need_id"] if match else None,
                         "frame_diff": diff}
        block["gate"] = rn.gate(situation, current, match, resolvable, time.time(),
                                REUSE_MAX_AGE_HOURS_WEAK_CORPUS)
        retrieval = run.trace["retrieval"]
        block["stages"] = {"planner": "computed",
                           "retrieval": (f"cache_hit {retrieval['from_cache']}/"
                                         f"{retrieval['queries']}" if retrieval["from_cache"]
                                         else "computed"),
                           "selector": "computed", "reasoner": "computed"}
        block["versions"] = {"selector_policy": policy, "corpus": f"{NOTEBOOK}/{CORPUS_EPOCH}"}
    except Exception as e:  # noqa: BLE001 - shadow only; never fails a request
        block["error"] = repr(e)[:300]
    run.log("reuse_decision", **block)


def write_need_ledger(run, coverage=None):
    """After a completed run, upsert its research need's ledger entry, keyed on (signature,
    selector policy, corpus identity), when the round-1 selection came from the configured
    primary selector. `coverage` (the run's final coverage) replaces the selector's round-1
    coverage in the stored selection."""
    block, need = run.trace["reuse_decision"], run.need
    if bypassed(run, 1):
        block["ledger_write"] = "skipped: selector bypassed"
        return
    if need is not None and coverage is not None and need.get("selection_args"):
        units, selected, context_ids, decisions = need["selection_args"]
        need["selection"] = selection_units(units, selected, context_ids, coverage, decisions)
    if need is None or not need["frame"]:
        block["ledger_write"] = "skipped: no case frame"
        return
    if not need["selector_primary"]:
        block["ledger_write"] = "skipped: fallback selector"
        return
    try:
        store = open_memory(create=True)
        if store is None:
            block["ledger_write"] = "skipped: memory disabled"
            return
        import research_need as rn
        corpus = {k: need["corpus"].get(k) for k in ("notebooks", "epoch", "manifest", "strength")}
        need_id = "N-" + sha256({"signature": need["signature"], "policy": need["policy"],
                                 "corpus": [corpus["notebooks"], corpus["epoch"],
                                            corpus["manifest"]]})[:16]
        with store:
            store.upsert_need(need_id, need["signature"], rn.NEED_SIGNATURE_VERSION, need["frame"],
                              need["policy"], corpus, need["requirements"], need["facets"],
                              need["input_units"], need["selection"], True, run.dir.name,
                              time.time())
        block["ledger_write"] = f"upserted {need_id}"
    except Exception as e:  # noqa: BLE001 - memory is optional
        memory_failed(run, "need_ledger", e)
        block["ledger_write"] = "error"
VOCAB_FILE = settings.CACHE_DIR / "corpus-vocabulary.json"
VOCAB_MIN_COUNT = 3  # a corpus word seen fewer times is not a spelling target (OCR noise)
_VOCAB = [None, None, None]  # signature, {word: count}, {first letter: [words]}
_VOCAB_LOCK = threading.Lock()


def corpus_vocabulary():
    """({word: count}, {first letter: [words]}) over the cached source fulltexts: lowercase words
    of 4+ letters seen at least VOCAB_MIN_COUNT times. Cached in VOCAB_FILE and in the process,
    both keyed by the fulltext cache's signature (file count and modification times)."""
    try:
        files = sorted(CACHE_DIR.glob("*.txt"))
        sig = f"{len(files)}:{sum(int(f.stat().st_mtime) for f in files)}"
    except OSError:
        files, sig = [], "0:0"
    with _VOCAB_LOCK:
        if _VOCAB[0] == sig:
            return _VOCAB[1], _VOCAB[2]
        words = None
        try:
            stored = json.loads(VOCAB_FILE.read_text(encoding="utf-8"))
            if stored.get("signature") == sig and isinstance(stored.get("words"), dict):
                words = stored["words"]
        except (OSError, ValueError, AttributeError):
            pass
        if words is None:
            counts = {}
            for f in files:
                try:
                    text = f.read_text(encoding="utf-8", errors="ignore").casefold()
                except OSError:
                    continue
                for w in re.findall(r"[a-z]{4,}", text):
                    counts[w] = counts.get(w, 0) + 1
            words = {w: c for w, c in counts.items() if c >= VOCAB_MIN_COUNT}
            try:
                write_json_atomic(VOCAB_FILE, {"signature": sig, "words": words})
            except OSError:
                pass
        index = {}
        for w in words:
            index.setdefault(w[0], []).append(w)
        _VOCAB[:] = [sig, words, index]
        return words, index


def edit_distance(a, b, limit):
    """Levenshtein distance of a and b, or limit + 1 once it exceeds `limit` (pure)."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > limit:
            return limit + 1
        prev = cur
    return prev[-1]


def ledger_key(question, vocab=None, index=None):
    """A fact question's ask-ledger key (pure given the vocabulary): NFKC, case-folded words,
    each word of 4+ letters that the corpus vocabulary lacks replaced by its nearest corpus word
    within edit distance 2 (1 for words of up to 5 letters; ties go to the more frequent word)
    when there is one. Only the key is normalized; the question sent to NotebookLM is not."""
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", question or "").casefold())
    out = []
    for w in words:
        if vocab and len(w) >= 4 and w.isalpha() and w not in vocab:
            limit = 1 if len(w) <= 5 else 2
            best = None
            for cand in (index or {}).get(w[0], ()):
                if abs(len(cand) - len(w)) > limit:
                    continue
                d = edit_distance(w, cand, limit)
                if d <= limit and (best is None or (d, -vocab[cand]) < (best[0], -vocab[best[1]])):
                    best = (d, cand)
            w = best[1] if best else w
        out.append(w)
    return " ".join(out)
