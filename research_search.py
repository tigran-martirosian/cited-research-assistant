"""Retrieval, selection and assembling the evidence passages.

Part of the research pipeline; research.py re-exports everything. See docs/architecture.md."""

import hashlib
import json
import os
import re
import threading
import time
import unicodedata
from pathlib import Path
import settings
from research_base import (
    ALIGN_SLACK,
    BACKWARD_MAX,
    BYPASS_HIT_OVERHEAD,
    CACHE_DIR,
    CANCELLED,
    CONTEXT_WINDOW,
    CONTINUATION_MAX,
    CONTINUATION_MAX_FETCHES,
    CONTINUATION_SOFT,
    CORPUS_EPOCH,
    COVERAGE_STATUSES,
    EVIDENCE_BUDGET,
    FAR_OVER_BUDGET,
    GAP_KINDS,
    GEMINI_COOLDOWN_SECONDS,
    GEMINI_SELECTOR_TIMEOUT_SECONDS,
    MEMORY_DB,
    MERGE_GAP,
    NOTEBOOK,
    PER_QUERY_KEEP,
    QA_SLACK,
    REDUCED_WINDOW,
    RELATION_TYPES,
    RETRIEVAL_PARSE_VERSION,
    REUSE_DIR,
    REUSE_MAX_AGE_HOURS_WEAK_CORPUS,
    RUNTIME_SELECTOR_ENABLED,
    SCOPES,
    SEARCH_LIMIT,
    SELECTOR,
    SELECTOR_ROLES,
    SELECTOR_SCHEMA,
    SELECTOR_SYSTEM,
    TITLES_FILE,
    USES,
    classify_failure,
    claude,
    clean,
    notebooklm,
    parallel,
)
from research_checks import (
    COMPILATIONS,
    evidence_blocks,
    grounding_norm,
    readable_source,
    requirement_line,
    source_date,
    squash,
)
from research_plan import (
    parse_json_object,
    repeats_query,
)


def search(run, searches, round_n=1, known=(), label=None):
    """Run `notebooklm source search` for every query concurrently; return (raw hits, candidates).

    Raw hits and candidates are ordered by planner query order, then result rank, whatever order
    the searches finish in. Each candidate keeps its source_id, exact text, rank, start/end and
    every query that found it. Exact repeats, and hits of one source covering substantially the
    same span, become one hit. For a repair round, `known` holds the earlier candidates: hits
    repeating one of them are dropped, and new hit ids continue after theirs.

    A query whose identical request has a stored response on the same corpus identity is served
    from the retrieval cache (see retrieval_lookup); only the others call NotebookLM, and their
    successful responses are cached. Provenance goes to the trace, never to a model prompt.
    label names an extra search step within a round (raw ids and the log file), e.g. "1b".
    """
    tag = label or round_n
    # New ids continue after the highest known one (ids are not contiguous after a collapse).
    base = max((int(c["hit_id"][1:]) for c in known if re.fullmatch(r"h\d+", c["hit_id"])),
               default=0)

    def one(item):
        qi, query = item
        start = time.monotonic()
        out = notebooklm(run, f"search {qi}/{len(searches)}", search_args(query))
        return out, time.monotonic() - start

    results, origin = [None] * len(searches), [None] * len(searches)
    for i, query in enumerate(searches):
        start = time.monotonic()
        hit, reason, key = retrieval_lookup(run, query)
        origin[i] = {"origin": "fresh" if hit is None else "cache", "key": key,
                     "seconds": time.monotonic() - start}
        if hit is None:
            origin[i]["reason"] = reason
        else:
            results[i] = (hit["result"], None)
            origin[i].update(run_id=hit["run_id"], retrieved_at=hit["retrieved_at"])
    pending = [(i + 1, q) for i, q in enumerate(searches) if results[i] is None]
    for (qi, _), (out, secs) in zip(pending, parallel(
            run, one, pending, f"Waiting for NotebookLM ({len(pending)} searches)...")):
        results[qi - 1], origin[qi - 1]["seconds"] = out, secs
    if any(err == CANCELLED for _, err in results):
        run.cancelled()
    for qi, (result, err) in enumerate(results, 1):
        if err:
            run.fail(err, provider="notebooklm", kind=classify_failure(err))
        if not isinstance(result, list):
            run.fail(f"NotebookLM search {qi} returned unexpected JSON", provider="notebooklm",
                     kind="provider")
    for qi, query in pending:
        retrieval_store(run, query, origin[qi - 1]["key"], results[qi - 1][0], round_n)

    raw, tally = [], run.trace["retrieval"]
    for qi, (query, (result, _)) in enumerate(zip(searches, results), 1):
        hits = [r for r in result if is_passage(r)]
        hits.sort(key=lambda r: r["rank"] if isinstance(r.get("rank"), int) else 10**9)  # stable
        prov = origin[qi - 1]
        cached = ({"cached_from": prov["run_id"], "retrieved_at": prov["retrieved_at"]}
                  if prov["origin"] == "cache" else {})
        raw += [{"raw_id": f"r{tag}.{len(raw) + i + 1}", "query": query,
                 "source_id": r["source_id"], "text": r["text"], "rank": r.get("rank"),
                 "start": r.get("start"), "end": r.get("end"), "origin": prov["origin"], **cached}
                for i, r in enumerate(hits)]
        run.log("search", round=round_n, n=qi, query=query, hits=len(result),
                origin=prov["origin"], key=prov["key"][:12], seconds=round(prov["seconds"], 2),
                **({"miss": prov["reason"]} if prov.get("reason") else cached))
        tally["queries"] += 1
        tally["from_cache" if cached else "fresh"] += 1
        tally["passages_from_cache" if cached else "passages_fresh"] += len(hits)
        tally["detail"].append({"round": round_n, "query": query, "origin": prov["origin"],
                                "passages": len(hits), "seconds": round(prov["seconds"], 2),
                                **({"miss": prov["reason"]} if prov.get("reason") else cached)})

    def repeats(c, r):
        """Why hit r adds nothing to candidate c (same source), else None. Only repeats that lose
        no text are merged; partially overlapping hits stay separate candidates."""
        return c["source_id"] == r["source_id"] and duplicate_reason(c, r)

    # Each raw hit records its fate: the candidate it became or merged into, and why it merged.
    fresh = []
    for r in raw:
        prior = next(((c, why) for c in known if (why := repeats(c, r))), None)
        if prior:
            r.update(candidate=prior[0]["hit_id"], merge=f"already found ({prior[1]})")
        else:
            fresh.append(r)
    if known:
        run.log("repair_hits", raw_hits=len(raw), already_known=len(raw) - len(fresh))
    candidates = []
    for r in fresh:
        found = {"query": r["query"], "rank": r["rank"], "start": r["start"], "end": r["end"]}
        for c in candidates:
            why = repeats(c, r)
            if why:
                if len(r["text"]) > len(c["text"]):  # keep the fuller text of a contained pair
                    c.update(text=r["text"], start=r["start"], end=r["end"])
                c["found_by"].append(found)
                c["raw_ids"].append(r["raw_id"])
                r.update(candidate=c["hit_id"], merge=why)
                break
        else:
            hit_id = f"h{base + len(candidates) + 1}"
            candidates.append({"hit_id": hit_id, "source_id": r["source_id"],
                               "text": r["text"], "start": r["start"], "end": r["end"],
                               "found_by": [found], "raw_ids": [r["raw_id"]]})
            r.update(candidate=hit_id, merge=None)
    for c in candidates:
        ranks = [f["rank"] for f in c["found_by"] if isinstance(f["rank"], int) and f["rank"] > 0]
        c["rank"] = min(ranks) if ranks else None
    candidates = keep_per_query(run, raw, candidates, base, round_n)
    for c in candidates:
        reason = continuation_reason(c["text"])
        c["needs_continuation"] = reason is not None
        c["continuation_reason"] = reason
    run.log("continuation_candidates",
            hit_ids=[c["hit_id"] for c in candidates if c["needs_continuation"]],
            reasons={c["hit_id"]: c["continuation_reason"]
                     for c in candidates if c["needs_continuation"]},
            starts_mid_list=[c["hit_id"] for c in candidates if fragment_start(c["text"])])
    run.trace["raw"] += [dict(r, round=round_n) for r in raw]
    run.trace["candidates"] += candidates
    run.save(f"search-results-{tag}.json", json.dumps({"queries": searches, "raw_hits": raw,
                                                           "candidates": candidates},
                                                          indent=1, ensure_ascii=False))
    return raw, candidates


def keep_per_query(run, raw, candidates, first, round_n):
    """The candidates some search ranked within PER_QUERY_KEEP (a hit without a rank is kept),
    renumbered h{first+1}... in order; raw hits of a dropped candidate get candidate None and
    merge "beyond PER_QUERY_KEEP"."""
    kept = [c for c in candidates if c["rank"] is None or c["rank"] <= PER_QUERY_KEEP]
    if len(kept) == len(candidates):
        return candidates
    ids = {c["hit_id"]: f"h{first + n}" for n, c in enumerate(kept, 1)}
    dropped = {c["hit_id"] for c in candidates} - set(ids)
    for r in raw:  # this round's raw hits only (earlier rounds' candidates are in `known`)
        if r.get("candidate") in ids:
            r["candidate"] = ids[r["candidate"]]
        elif r.get("candidate") in dropped:
            r.update(candidate=None, merge="beyond PER_QUERY_KEEP")
    for c in kept:
        c["hit_id"] = ids[c["hit_id"]]
    run.log("per_query_keep", round=round_n, keep=PER_QUERY_KEEP, dropped=len(dropped))
    return kept


QUESTION_LINE = re.compile(r"(?:Q|Question)\s*:", re.I)  # a questioner's line in a transcript
# Another labeled speaker's question line (not the answerer: A: or the corpus author's name).
SPEAKER_QUESTION = re.compile(rf"(?!A\s*:|(?:{settings.AUTHOR_NAMES})\b)"
                              r"[A-Z][\w .'()\[\]-]{0,30}:\s.*\?[\"')\]]*$", re.I)
ANSWER_ON_LINE = re.compile(r"\sA\s*:")
ENDS_WITH_QUESTION = re.compile(r"\?[\"')\]]*$")
SECTION_LINE = re.compile(r"#{1,6}\s|[=*_-]{3,}$")
# A final line ending like this was cut mid-sentence (no terminal punctuation).
DANGLING = re.compile(r"(?:[,:;(]|\b(?:and|or|but|because|that|which|the|a|an|of|to|with|for|if|"
                      r"when|than))$", re.I)


def continuation_reason(text):
    """Why a search hit's text appears to stop before its answer or explanation, else None.

    Only the final non-empty line is judged, so a complete passage with a question somewhere
    earlier is not marked: it ends on a Q:/Question: line (with no A: on it), on an empty A:, on
    another question (not an A: line), or mid-sentence after a comma/colon or a function word.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    last = lines[-1]
    if QUESTION_LINE.match(last) and not ANSWER_ON_LINE.search(last):
        return "ends_on_question_line"
    if re.fullmatch(r"A\s*:", last):
        return "ends_on_empty_answer"
    if ENDS_WITH_QUESTION.search(last) and not re.match(r"A\s*:", last):
        return "ends_on_question"
    if DANGLING.search(last):
        return "truncated_sentence"
    return list_fragment_end(lines)


# List fragments. Search chunks split recipes and lists mid-way: an ingredient, bulleted
# or numbered line has no dangling word, so the checks above never saw them.
QUANTITY_UNIT = (r"(?:cups?|tablespoons?|teaspoons?|tbsps?|tsps?|ounces?|oz|pounds?|lbs?|"
                 r"pinch(?:es)?|slices?|whole|cloves?|stalks?|inch(?:es)?|dash(?:es)?|drops?|"
                 r"grams?|ml|quarts?|pints?)")
LIST_LINE = re.compile(
    r"(?:[-*•·]\s+\S"  # bullet
    r"|\d{1,3}[.)]\s+\S"  # numbered item
    # a whole-bold line that starts with an amount (the recipe books' ingredient lines)
    r"|\*\*\s*(?:[\d½¼¾⅓⅔⅛�]|(?:one|two|three|half|a few|a pinch|a dash)\b)[^*]*\*\*$"
    r"|(?:\d+(?:[/.]\d+)?|[½¼¾⅓⅔])(?:\s*(?:-|to)\s*\d+(?:/\d+)?)?\s*" + QUANTITY_UNIT + r"\b)",
    re.I)
LIST_HEADING = re.compile(r"#{1,6}\s|\*\*[^*]+\*\*$|\d+\s+servings?\b|serves\s+\d|[=*_-]{3,}$", re.I)
# A method that ends like this is finished (storage or serving note).
METHOD_END = re.compile(r"\b(?:will keep|keeps? (?:in|for|up)|store[sd]? (?:in|for)|serve[sd]?\b|"
                        r"refrigerat)", re.I)
LIST_RUN = 3  # consecutive list lines that make a recipe's ingredient list


def is_list_line(line):
    return bool(LIST_LINE.match(line))


def list_fragment_end(lines):
    """Why a chunk (its non-empty, stripped lines) stops inside a list or recipe, else None:
    "ends_in_list" when its last two lines are list items; "recipe_method_open" when it ends in
    the method text after an ingredient list (LIST_RUN+ items) with no heading after it and no
    closing storage/serving note, so the rest of the method may follow in the source."""
    if len(lines) >= 2 and is_list_line(lines[-1]) and is_list_line(lines[-2]):
        return "ends_in_list"
    run_end, run = None, 0
    for n, line in enumerate(lines):
        run = run + 1 if is_list_line(line) else 0
        if run >= LIST_RUN:
            run_end = n
    if run_end is None or run_end == len(lines) - 1:
        return None
    method = lines[run_end + 1:]
    if any(is_list_line(x) or LIST_HEADING.match(x) or SECTION_LINE.match(x) for x in method):
        return None
    return None if METHOD_END.search(method[-1]) else "recipe_method_open"


def fragment_start(text):
    """"starts_mid_list" when a chunk begins inside a list: its first two non-empty lines are
    list items and no heading precedes them, else None. Only forward continuation exists, so the
    text before such a chunk (a recipe's title, its first items) is not recovered; the evidence
    says so instead."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 2 and is_list_line(lines[0]) and is_list_line(lines[1]):
        return "starts_mid_list"
    return None


CONTAIN_SLACK = 20  # offset tolerance when one hit's span lies inside another's


def duplicate_reason(a, b):
    """Why two hits of the same source are one passage, else None: identical text, one text
    inside the other, or one span inside the other. Hits that only partly overlap are not
    duplicates: merging them would drop the part of the shorter hit outside the longer one."""
    ta, tb = a["text"].strip(), b["text"].strip()
    if ta == tb:
        return "identical text"
    if (ta in tb) or (tb in ta):
        return "contained text"
    if None in (a["start"], a["end"], b["start"], b["end"]):
        return None
    inner, outer = (a, b) if a["end"] - a["start"] <= b["end"] - b["start"] else (b, a)
    if (inner["start"] >= outer["start"] - CONTAIN_SLACK
            and inner["end"] <= outer["end"] + CONTAIN_SLACK):
        return "contained span"
    return None


# Cross-source duplicates: normalized passages shorter than this are too generic to call
# the same passage when they appear in two source files.
CROSS_SOURCE_MIN_CHARS = 120


def source_specificity(title):
    """How specific a source is (pure): 2 for a dated one (a Q&A or workshop), 1 for a book or
    topical compilation, 0 for a general compilation (Misc, Questions And Answers, ...)."""
    if source_date(title):
        return 2
    base = re.sub(r"\.(md|txt)$", "", (title or "").strip(), flags=re.I)
    return 0 if base in COMPILATIONS else 1


def cross_source_relation(a, b, norm):
    """"identical" or "contained" when two candidates from different source files carry the
    same passage (normalized text equal, or one inside the other), else None (pure)."""
    if a["source_id"] == b["source_id"]:
        return None
    na, nb = norm[a["hit_id"]], norm[b["hit_id"]]
    if min(len(na), len(nb)) < CROSS_SOURCE_MIN_CHARS:
        return None
    if na == nb:
        return "identical"
    return "contained" if na in nb or nb in na else None


def collapse_cross_source(candidates, titles, known=()):
    """(kept candidates, collapsed records) (pure): the same passage found in different source
    files (a dated Q&A and a compilation that reprints it) becomes one candidate. The more
    specific source is kept (see source_specificity; on a tie the fuller text, then the earlier
    candidate); it takes over the other's search provenance and lists it under "alternates".
    Candidates that duplicate one in `known` (an earlier round's) are dropped in its favor."""
    norm = {c["hit_id"]: grounding_norm(c["text"]) for c in [*known, *candidates]}
    kept, collapsed = [], []

    def absorb(winner, loser, relation):
        winner.setdefault("alternates", []).append(
            {"hit_id": loser["hit_id"], "source_id": loser["source_id"],
             "title": titles.get(loser["source_id"])})
        winner["alternates"] += loser.get("alternates") or []
        winner["found_by"] = winner.get("found_by", []) + (loser.get("found_by") or [])
        winner["raw_ids"] = winner.get("raw_ids", []) + (loser.get("raw_ids") or [])
        for key in ("facts", "memory_units"):  # The fact questions it answers
            if loser.get(key):
                winner[key] = list(dict.fromkeys((winner.get(key) or []) + loser[key]))
        ranks =[r for r in (winner.get("rank"), loser.get("rank")) if isinstance(r, int)]
        winner["rank"] = min(ranks) if ranks else None
        collapsed.append({"kept": winner["hit_id"], "kept_source": titles.get(winner["source_id"]),
                          "dropped": loser["hit_id"],
                          "dropped_source": titles.get(loser["source_id"]), "relation": relation})

    for c in candidates:
        prior = next(((k, rel) for k in known if (rel := cross_source_relation(k, c, norm))), None)
        if prior:
            absorb(prior[0], c, prior[1])
            continue
        match = next(((n, k, rel) for n, k in enumerate(kept)
                      if (rel := cross_source_relation(k, c, norm))), None)
        if not match:
            kept.append(c)
            continue
        n, k, rel = match
        rank = lambda h: (source_specificity(titles.get(h["source_id"])), len(norm[h["hit_id"]]))
        if rank(c) > rank(k):
            absorb(c, k, rel)
            kept[n] = c
        else:
            absorb(k, c, rel)
    return kept, collapsed


def collapse_duplicates(run, candidates, titles, round_n=1, known=()):
    """collapse_cross_source on this round's candidates, in place, with the collapsed pairs and
    the candidate size before and after in the trace (evidence-trace.json "cross_source")."""
    before = sum(len(c["text"]) for c in candidates)
    kept, collapsed = collapse_cross_source(candidates, titles, known)
    if collapsed:
        dropped = {x["dropped"]: x["kept"] for x in collapsed}
        for r in run.trace["raw"]:
            if r.get("round") == round_n and r.get("candidate") in dropped:
                r.update(candidate=dropped[r["candidate"]], merge="cross-source duplicate")
        candidates[:] = kept
    info = {"round": round_n, "candidates_before": len(kept) + len(collapsed),
            "candidates_after": len(kept), "chars_before": before,
            "chars_after": sum(len(c["text"]) for c in kept), "collapsed": collapsed}
    run.trace.setdefault("cross_source", []).append(info)
    run.log("cross_source_duplicates", **info)
    return collapsed


# Referenced recipes: an ingredient line naming a sub-recipe in capitals ("1 tablespoon
# TRAVEL REQUEST", "2 ounces SPICE MIX"). The name is 1-4 capitalized words after an amount and at
# most three unit words.
# Ingredient lists are often flattened onto one line or wrapped in bold, so an amount is matched
# anywhere after a line start, whitespace or markup; "TRAVEL REQUEST, or SPICE MIX" names both.
CAPS_NAME = r"[A-Z][A-Z'&-]{2,}(?:[ \t]+[A-Z][A-Z'&-]+){0,3}"
SUBRECIPE_LINE = re.compile(
    r"(?:^|(?<=[\s*_(]))(?:\d+(?:[.,/]\d+)?|[½¼¾⅓⅔]|(?i:one|two|three|four|half|a|an))"
    r"(?:[ \t]*[-–][ \t]*\d+(?:[./]\d+)?)?[ \t]*[½¼¾⅓⅔]?[ \t]+(?:[A-Za-z.]{1,12}[ \t]+){0,3}?"
    rf"(?P<name>{CAPS_NAME})\b(?:,?[ \t]+or[ \t]+(?P<alt>{CAPS_NAME})\b)?", re.M)
UNIT_WORDS = {"TBSP", "TBS", "TSP", "OZ", "OZS", "LB", "LBS", "CUP", "CUPS", "QT", "PT", "ML",
              "TABLESPOON", "TABLESPOONS", "TEASPOON", "TEASPOONS", "OUNCE", "OUNCES", "POUND",
              "POUNDS", "GRAMS", "PINCH", "DASH", "DRIED", "FRESH", "THE", "AND", "OF", "OR"}
REFERENCED_RECIPES_MAX = 3


def referenced_subrecipes(texts):
    """Sub-recipe names written in capitals in ingredient lines of `texts` that no text has a
    heading for (pure), in order of first appearance. A heading is a short line that starts with
    the name (optionally markdown or bold, "recipe", or a date after it)."""
    names = []
    for text in texts:
        for m in SUBRECIPE_LINE.finditer(text or ""):
            for found in (m.group("name"), m.group("alt")):
                words = (found or "").split()
                while words and words[0] in UNIT_WORDS:
                    words = words[1:]
                name = " ".join(words)
                # a single word of 3 letters or fewer, or one without vowels, is an abbreviation
                # (ACV, TRFLWD), not a recipe
                abbreviation = len(words) == 1 and not re.search(r"[AEIOUY]", name)
                if (len(name) >= 4 and not abbreviation and name not in UNIT_WORDS
                        and name not in names):
                    names.append(name)

    def headed(name):
        heading = re.compile(rf"^[\s#*_>]*{re.escape(name)}\b[^\n]{{0,40}}$", re.I | re.M)
        return any(not SUBRECIPE_LINE.search(line.group(0))
                   for text in texts for line in heading.finditer(text or ""))
    return [n for n in names if not headed(n)]


def referenced_recipes(run, candidates, titles, depth, done_queries):
    """Search once for each sub-recipe an ingredient line names in capitals when the evidence
    has no recipe of that name (see referenced_subrecipes): "<NAME> recipe", at most
    REFERENCED_RECIPES_MAX in parallel, at any depth. New hits get their continuation and join
    `candidates` before selection. Returns the new raw hits (for memory capture)."""
    texts = [t for c in candidates for t in (c.get("backward_text"), c["text"],
                                             c.get("continuation_text"))]
    names = referenced_subrecipes(texts)
    queries = []
    for n in names:
        q = f"{n} recipe"
        if not repeats_query(q, done_queries + queries):
            queries.append(q)
    queries = queries[:REFERENCED_RECIPES_MAX]
    run.trace["referenced_recipes"] = {"names": names, "queries": queries, "new_candidates": []}
    if not queries:
        return []
    t = run.begin("search", "Searching referenced recipes")
    raw, fresh = search(run, queries, known=candidates, label="1b")
    collapse_duplicates(run, fresh, titles, known=candidates)
    if any(c["needs_continuation"] or fragment_start(c["text"]) for c in fresh):
        hydrate(run, fresh, titles, round_n="1b", budget=EVIDENCE_BUDGET[depth],
                prior_chars=sum(hit_chars(c) for c in candidates))
    candidates.extend(fresh)
    run.trace["referenced_recipes"]["new_candidates"] = [c["hit_id"] for c in fresh]
    run.trace["referenced_recipes"]["hits"] = {
        n: [c["hit_id"] for c in fresh if any(f["query"] == f"{n} recipe" for f in c["found_by"])]
        for n in names}
    secs = run.timed("Referenced recipes", t, sum(len(c["text"]) for c in fresh))
    run.done("search", secs, detail=f"{len(queries)} referenced "
             + ("recipe" if len(queries) == 1 else "recipes") + f", {len(fresh)} new passages",
             summary=f"Referenced recipes: {secs}; {', '.join(queries)}; {len(fresh)} new candidates")
    run.log("referenced_recipes", **run.trace["referenced_recipes"])
    return raw


def referenced_text(run, evidence):
    """The REFERENCED RECIPES lines for the answer pass (each sub-recipe searched for and the
    ids its search contributed to the evidence), or None."""
    hits = (run.trace.get("referenced_recipes") or {}).get("hits") or {}
    labeled = evidence_blocks(evidence)
    lines = [f"- {name}: " + ", ".join(f"[{i}]" for i in ids if i in labeled)
             for name, ids in hits.items() if any(i in labeled for i in ids)]
    return "\n".join(lines) or None


def claim_structure(d, hit, kept_ids):
    """The claim structure of one kept hit's selector decision (pure): the source's predicate and
    whether it occurs verbatim in the passage or its continuation, scope, applies_to, use, and
    relations to other kept hits (unknown types, self-links, links to hits that were not kept, and
    repeated links are dropped and listed in `rejected`)."""
    predicate = clean(d.get("predicate"), 120)
    text = squash(hit["text"] + " " + (hit.get("continuation_text") or ""))
    scope = d.get("scope") if d.get("scope") in SCOPES else "unclear"
    relations, rejected, seen = [], [], set()
    for rel in d.get("relations") or []:
        if isinstance(rel, str):  # the selector's "type:hit_id" form
            kind, _, target = rel.partition(":")
            rel = {"type": kind.strip().lower(), "hit_id": target.strip()}
        if not isinstance(rel, dict):
            continue
        key = (rel.get("type"), rel.get("hit_id"))
        if (key[0] not in RELATION_TYPES or key[1] not in kept_ids or key[1] == hit["hit_id"]
                or key in seen):
            rejected.append({"type": key[0], "hit_id": key[1]})
            continue
        seen.add(key)
        relations.append({"type": key[0], "hit_id": key[1]})
    return {"predicate": predicate,
            "predicate_verbatim": bool(predicate) and squash(predicate) in text,
            "scope": scope, "applies_to": "" if scope == "general" else clean(d.get("applies_to"), 120),
            "use": d.get("use") if d.get("use") in USES else "answer",
            "relations": relations, "rejected": rejected}


def normalize_selection(out, candidates, requirements, follow_up=False):
    """Clean the selector's output (pure: select() and the tests use it). Returns (kept hit ids in
    priority order, context hit ids, decisions by hit id, coverage per requirement, notes as
    (event, data) pairs for the run log).

    A hit the selector itself classed DROP is never kept, and only a kept hit can cover a
    requirement: coverage lists kept hits only (falling back to the kept hits whose decisions
    name the requirement), and "covered" or "partial" with no kept hit behind it becomes
    "missing". A requirement the selector did not rate is "unassessed".

    Every kept hit's decision also carries its claim structure (see claim_structure). A partial or
    missing requirement keeps the kind of gap and any lead hits that point at the missing detail
    ("gap" and "leads", present only when the selector named a gap).
    """
    notes = []
    by_id = {c["hit_id"]: c for c in candidates}
    valid = [r["id"] for r in requirements]
    decisions = {}
    for d in out.get("decisions") or []:
        if not isinstance(d, dict) or d.get("hit_id") not in by_id or d["hit_id"] in decisions:
            continue
        role = d.get("role") if d.get("role") in SELECTOR_ROLES else None
        covers = [] if role == "DROP" else [c for c in dict.fromkeys(d.get("covers") or [])
                                            if c in valid]
        decisions[d["hit_id"]] = {"role": role, "covers": covers, "reason": clean(d.get("reason"), 200)}
    claims = {}
    for c in (out.get("claims") or []) + (out.get("decisions") or []):
        # Claim fields come from "claims"; a decision carrying them is accepted as well.
        if isinstance(c, dict) and c.get("hit_id") in by_id and "predicate" in c:
            claims.setdefault(c["hit_id"], c)
    ids = [i for i in dict.fromkeys(out.get("selected_hit_ids") or []) if i in by_id]
    dropped = [i for i in ids if (decisions.get(i) or {}).get("role") == "DROP"]
    if dropped:  # a hit the selector itself classed DROP does not reach the reasoner
        notes.append(("selector_drop_conflict", {"hit_ids": dropped}))
        ids = [i for i in ids if i not in dropped]
    if not ids and not follow_up:
        notes.append(("selector_fallback", {"reason": "no valid hit ids selected"}))
        ids = list(by_id)
    for i in ids:  # claim structure, now that the kept set is known
        structure = claim_structure(claims.get(i) or {}, by_id[i], set(ids))
        rejected = structure.pop("rejected")
        if rejected:
            notes.append(("selector_relations_rejected", {"hit_id": i, "relations": rejected}))
        decisions.setdefault(i, {"role": None, "covers": [], "reason": ""}).update(structure)
    wanted = set(out.get("context_hit_ids") or [])
    context_ids = [i for i in ids if i in wanted]
    ignored = sorted(wanted - set(context_ids))
    if ignored:
        notes.append(("selector_context_ignored",
                      {"reason": "not in selected_hit_ids", "hit_ids": ignored}))

    given = {}
    for c in out.get("coverage") or []:
        if isinstance(c, dict) and c.get("requirement_id") in valid:
            given.setdefault(c["requirement_id"], c)
    coverage = []
    for r in requirements:
        serving = [i for i in ids if r["id"] in (decisions.get(i) or {}).get("covers", [])]
        c = given.get(r["id"])
        if c is None:
            status, hit_ids, missing = "unassessed", serving, ""
        else:
            status = c.get("status") if c.get("status") in COVERAGE_STATUSES else "unassessed"
            hit_ids = [i for i in dict.fromkeys(c.get("hit_ids") or []) if i in ids] or serving
            missing = clean(c.get("missing"), 200)
            if status in ("covered", "partial") and not hit_ids:
                notes.append(("selector_coverage_unsupported",
                              {"requirement_id": r["id"], "status": status}))
                status, missing = "missing", missing or "no kept passage supports it"
        entry = {"requirement_id": r["id"], **({"for": r["for"]} if r.get("for") else {}),
                 "status": status, "hit_ids": hit_ids,
                 "missing": "" if status == "covered" else missing}
        gap = c.get("gap") if c is not None and c.get("gap") in GAP_KINDS else "none"
        if status in ("partial", "missing") and gap != "none":
            entry["gap"] = gap
            entry["leads"] = [i for i in dict.fromkeys(c.get("lead_hit_ids") or []) if i in by_id]
        coverage.append(entry)
    return ids, context_ids, decisions, coverage, notes


def gemini_usage(worker, stage, task, since):
    """The Antigravity worker's own record of one runtime call (it logs every call it makes,
    matched here by stage, request size and start time), or None. Its worker_tokens are the raw
    Antigravity fields (input_tokens, output_tokens, thinking_tokens, cache_read_tokens,
    total_tokens); the worker code does not define how they overlap, so they are passed on as
    reported."""
    try:
        size = len(task.encode("utf-8"))
        for e in reversed(worker.read_usage()[-50:]):
            if (e.get("stage") == stage
                    and e.get("input_bytes") == size and isinstance(e.get("ts"), (int, float))
                    and e["ts"] >= since - 1):
                return e
    except Exception:  # noqa: BLE001 - usage is best effort
        pass
    return None


# Process-wide circuit breaker for the runtime Gemini selector. The ~2.5-minute waits
# came from Antigravity itself retrying a 429 quota error for about two minutes before exiting
# with code 3 (classified "network"), once per selector round. After such a failure, or a timeout
# (also "network"), Gemini is skipped for the rest of the run and for GEMINI_COOLDOWN_SECONDS.
GEMINI_BREAKER_FAILURES = ("network", "timeout")
GEMINI_BREAKER = {"open_until": 0.0, "failure": None}
GEMINI_BREAKER_LOCK = threading.Lock()


def gemini_breaker_trip(failure, now=None):
    with GEMINI_BREAKER_LOCK:
        GEMINI_BREAKER["open_until"] = (time.time() if now is None else now) + GEMINI_COOLDOWN_SECONDS
        GEMINI_BREAKER["failure"] = failure


def gemini_breaker_state(run=None, now=None):
    """{"state": "closed" | "open" (cooldown) | "open_run" (tripped earlier in this run), ...}."""
    now = time.time() if now is None else now
    with GEMINI_BREAKER_LOCK:
        until, failure = GEMINI_BREAKER["open_until"], GEMINI_BREAKER["failure"]
    if run is not None and getattr(run, "gemini_tripped", False):
        return {"state": "open_run", "failure": failure}
    if now < until:
        return {"state": "open", "failure": failure, "seconds_left": round(until - now)}
    return {"state": "closed"}


def gemini_selector(run, stage, prompt):
    """One Gemini Flash attempt at a selector stage (see gemini_task). Returns the selector
    output, or None, after which the caller runs the Haiku selector."""
    def parse(text):
        out = parse_json_object(text)
        if out is None:
            return None, "invalid_json"
        if not (isinstance(out.get("decisions"), list) and isinstance(out.get("coverage"), list)):
            return None, "unusable_output"
        return out, None
    task = (f"{SELECTOR_SYSTEM}\n\nReturn only one JSON object (no prose, no code fence) "
            f"matching this JSON schema:\n{json.dumps(SELECTOR_SCHEMA)}\n\n{prompt}")
    out = gemini_task(run, stage, "selector", task, parse)
    run.selector_fallback = run.gemini_fallback
    return out


def gemini_task(run, stage, mode, task, parse):
    """One Gemini Flash attempt at a mechanical stage (selector, fact-memory match, coverage
    check) through the product's Gemini runtime (server/connections.run_gemini). `parse(text)`
    returns (output, None) or (None, failure). Returns the output, or None when Gemini is
    unavailable or fails, after which the caller runs its Haiku fallback; run.gemini_fallback
    then says why. Never raises: Gemini is optional. Its usage row carries the worker's raw token
    fields (see gemini_usage) and no cost; a failed attempt that reached Antigravity keeps its
    row, marked failed."""
    run.gemini_fallback = None
    breaker = gemini_breaker_state(run)
    run.trace["gemini_breaker"].append({"stage": stage, **breaker})
    if breaker["state"] != "closed":
        run.gemini_fallback = f"Gemini skipped (breaker {breaker['state']}); Haiku handled"
        run.log("gemini_skipped", stage=stage, **breaker)
        return None
    start, since = time.monotonic(), time.time()
    model = worker = None
    try:
        from server import connections
        worker = connections.worker
        model = worker.model()
        run.log("gemini_start", stage=stage, model=model,
                timeout_seconds=GEMINI_SELECTOR_TIMEOUT_SECONDS)
        # The shared Antigravity worker reads its per-call timeout from the environment; this
        # call site caps the runtime attempt without changing the worker's default.
        previous = os.environ.get("GEMINI_WORKER_TIMEOUT_SECONDS")
        os.environ["GEMINI_WORKER_TIMEOUT_SECONDS"] = str(GEMINI_SELECTOR_TIMEOUT_SECONDS)
        try:
            text = connections.run_gemini(mode, task, {"stage": stage})
        finally:
            if previous is None:
                os.environ.pop("GEMINI_WORKER_TIMEOUT_SECONDS", None)
            else:
                os.environ["GEMINI_WORKER_TIMEOUT_SECONDS"] = previous
        run.save(f"{stage}.gemini.txt", text)
        out, failure = parse(text)
    except Exception as e:  # noqa: BLE001 - any Gemini failure falls back to Haiku
        out = None
        failure = getattr(e, "kind", None) or ("unavailable" if model is None else "error")
        run.log("gemini_error", stage=stage, error=repr(e)[:300])
    seconds = round(time.monotonic() - start, 1)
    record = gemini_usage(worker, stage, task, since) if worker is not None else None
    usage = {"stage": stage, "models": (record or {}).get("worker_models") or [model],
             "usage": (record or {}).get("worker_tokens"), "cost_usd": None,
             "seconds": seconds, "provider": "gemini", "wall_seconds": seconds}
    if out is None:
        run.gemini_fallback = f"Gemini attempted ({failure}); Haiku handled"
        run.log("gemini_fallback", stage=stage, model=model, failure=failure, seconds=seconds)
        if failure in GEMINI_BREAKER_FAILURES:
            run.gemini_tripped = True
            gemini_breaker_trip(failure)
            run.trace["gemini_breaker"][-1].update(tripped=failure,
                                                   open_until=GEMINI_BREAKER["open_until"])
            run.log("gemini_breaker_open", stage=stage, failure=failure,
                    cooldown_seconds=GEMINI_COOLDOWN_SECONDS)
        if record is not None:  # the call reached Antigravity: its time and tokens still count
            run.usage.append({**usage, "failed": failure})
        return None
    run.usage.append(usage)
    run.log("gemini_done", **usage)
    return out


def bypass_decision(candidates, depth, prior_chars=0):
    """("bypassed" | "run", candidate chars, budget) for one selector round (pure): bypassed when
    everything that would reach the reasoner (these candidates with their continuation text and
    headers, plus `prior_chars` already in the evidence) fits the depth's evidence budget."""
    chars = prior_chars + sum(hit_chars(c) for c in candidates)
    budget = EVIDENCE_BUDGET[depth]
    return ("bypassed" if candidates and chars <= budget else "run"), chars, budget


def bypass_order(candidates):
    """Candidates in retrieval order, grouped by source (sources in order of their first hit)."""
    ranked = sorted(candidates, key=lambda c: (c["rank"] is None, c["rank"] or 0))
    first = {}
    for n, c in enumerate(ranked):
        first.setdefault(c["source_id"], n)
    return sorted(ranked, key=lambda c: first[c["source_id"]])


def pass_through(candidates, requirements, follow_up=False):
    """The selector's result shape without a selector (pure): every candidate kept in bypass
    order, role "unjudged", no context requests, and every requirement "unassessed"."""
    ordered = bypass_order(candidates)
    ids, context_ids, decisions, coverage, _ = normalize_selection(
        {"selected_hit_ids": [c["hit_id"] for c in ordered]}, candidates, requirements, follow_up)
    for d in decisions.values():
        d["role"] = "unjudged"
    return ids, context_ids, decisions, coverage


def trim_order(candidates):
    """Candidates in trim priority (pure): round-robin by per-query rank (every query's rank 1,
    then rank 2, ...; a hit found by several queries counts at its best rank), fresh hits before
    memory-only ones at equal rank, then retrieval order. Memory-only hits (remembered or
    established passages, which have no search rank) are ranked by their own order."""
    memory_rank = {}
    for c in candidates:
        if c.get("origin") in ("memory", "established") or c["rank"] is None:
            memory_rank[c["hit_id"]] = len(memory_rank) + 1
    position = {c["hit_id"]: n for n, c in enumerate(candidates)}

    def key(c):  # A passage an earlier answer cited ranks like a fresh hit
        i = c["hit_id"]
        return (memory_rank.get(i, c["rank"]), i in memory_rank and not c.get("cited_before"),
                position[i])
    return sorted(candidates, key=key)


def trim_candidates(candidates, budget):
    """(kept, dropped hit ids) (pure): candidates in trim_order, dropped from the tail until what
    remains fits `budget`. A hit is measured with its continuation text (hit_chars), so the two
    are kept or dropped together."""
    ordered = trim_order(candidates)
    total = sum(hit_chars(c) for c in ordered)
    dropped = []
    while ordered and total > budget:
        c = ordered.pop()
        total -= hit_chars(c)
        dropped.append(c["hit_id"])
    return ordered, dropped


def bypassed(run, round_n=None):
    """Whether the selector was bypassed (in round `round_n`, or in any round): no selector ran,
    and the candidates passed through unjudged, all of them or trimmed to the budget."""
    return any(m["mode"] in ("bypassed", "trimmed") and round_n in (None, m["round"])
               for m in run.trace["selector_mode"])


def trimmed(run, round_n=None):
    """Whether candidates were dropped to fit the budget (in round `round_n`, or in any round)."""
    return any(m["mode"] == "trimmed" and round_n in (None, m["round"])
               for m in run.trace["selector_mode"])


def select(run, question, depth, candidates, titles, requirements, round_n=1, follow_up=False,
           prior_chars=0):
    """Judge the candidates against the answer requirements; return (selected hits, context hit ids, coverage).

    With RUNTIME_SELECTOR_ENABLED off, candidates over the budget are trimmed and the rest pass
    through unjudged."""
    mode, chars, budget = bypass_decision(candidates, depth, prior_chars)
    dropped = []
    if mode == "run" and not RUNTIME_SELECTOR_ENABLED:
        _, dropped = trim_candidates(candidates, budget - prior_chars)
        mode = "trimmed" if dropped else "bypassed"
        candidates = [c for c in candidates if c["hit_id"] not in dropped]
    run.trace["selector_mode"].append({"round": round_n, "mode": mode, "candidate_chars": chars,
                                       "budget": budget, "candidates": len(candidates) + len(dropped),
                                       "dropped": dropped})
    run.log("selector_mode", round=round_n, mode=mode, candidate_chars=chars, budget=budget,
            dropped=dropped)
    if mode in ("bypassed", "trimmed"):
        ids, context_ids, decisions, coverage = pass_through(candidates, requirements, follow_up)
        by_id = {c["hit_id"]: c for c in candidates}
        for i in ids:
            by_id[i]["unjudged"] = True
        run.claims.update({i: decisions[i] for i in ids})
        run.log("selector_coverage", round=round_n, coverage=coverage, bypassed=True)
        return [by_id[i] for i in ids], context_ids, coverage
    def entry(c):
        head = f"[{c['hit_id']}] source: {titles.get(c['source_id']) or c['source_id']}"
        text = c["text"].strip()
        if c.get("backward_text"):
            text = ("[preceding: exact source text immediately before this hit]\n"
                    + c["backward_text"] + "\n[hit]\n" + text)
        if c.get("continuation_text"):
            text += ("\n[continuation: exact source text immediately following this hit]\n"
                     + c["continuation_text"])
        elif c.get("continuation_status") == "source_ends":
            text += "\n[continuation: the source ends here]"
        elif c["needs_continuation"]:
            text += ("\n[continuation: this hit stops before its answer; the following source text "
                     "could not be retrieved]")
        return f"{head}\n{text}"

    listing = "\n\n".join(entry(c) for c in candidates)
    header = ("MISSING PREMISES (this is a follow-up search for them; covers and coverage use "
              "these ids)" if follow_up else
              "ANSWER REQUIREMENTS (covers and coverage use these ids)")
    needs = "\n".join(requirement_line(r) for r in requirements)
    prompt = (f"USER QUESTION:\n{question}\n\nRESEARCH DEPTH: {depth}\n\n{header}:\n{needs}\n\n"
              f"CANDIDATE SEARCH HITS:\n{listing}")
    stage = f"selector-{round_n}"
    run.save(f"{stage}.input.txt", prompt)
    out = gemini_selector(run, stage, prompt)
    if out is None:
        out = claude(run, stage, SELECTOR, SELECTOR_SYSTEM, prompt, SELECTOR_SCHEMA)
        if run.selector_fallback:
            run.usage[-1]["fallback"] = run.selector_fallback
    run.save(f"{stage}.json", json.dumps(out, indent=2, ensure_ascii=False))
    ids, context_ids, decisions, coverage, notes = normalize_selection(out, candidates,
                                                                     requirements, follow_up)
    for event, data in notes:
        run.log(event, **data)
    flagged = [c["hit_id"] for c in candidates if c["needs_continuation"]]
    run.log("selector_continuation", flagged=flagged, selected=[i for i in ids if i in flagged],
            context=[i for i in context_ids if i in flagged],
            rejected=[i for i in flagged if i not in ids])
    run.log("selector_coverage", round=round_n, coverage=coverage)
    run.trace["selector"] += [
        {"round": round_n, "hit_id": c["hit_id"], "kept": c["hit_id"] in ids,
         "context": c["hit_id"] in context_ids, **(decisions.get(c["hit_id"]) or {})}
        for c in candidates]
    run.claims.update({i: decisions.get(i) or {} for i in ids})
    by_id = {c["hit_id"]: c for c in candidates}
    return [by_id[i] for i in ids], context_ids, coverage


def cache_path(source_id):
    return CACHE_DIR / (re.sub(r"[^A-Za-z0-9_-]", "_", source_id) + ".txt")


def cached_fulltext(source_id):
    """The cached fulltext of a source, or None when there is no valid (non-empty) entry."""
    try:
        content = cache_path(source_id).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return content if content.strip() else None


def fetch_fulltext(run, source_id):
    """Download one source's fulltext into the cache (worker thread); return (content, title, error).

    The file is written under a temporary name and moved into place only when non-empty, so a
    failed or empty fetch never becomes a cache entry.
    """
    final = cache_path(source_id)
    part = final.with_name(f"{final.stem}.{os.getpid()}.{threading.get_ident()}.part.txt")
    meta, err = notebooklm(run, f"fulltext {source_id[:8]}",
                           ["source", "fulltext", source_id, "-n", NOTEBOOK, "-o", str(part),
                            "--force", "--json"])
    try:
        content = None if err else part.read_text(encoding="utf-8")
        if not err and not content.strip():
            err = f"NotebookLM fulltext {source_id[:8]} returned empty text"
        if err:
            return None, None, err
        os.replace(part, final)
    except (OSError, UnicodeDecodeError) as e:
        return None, None, f"NotebookLM fulltext {source_id[:8]}: {e}"
    finally:
        part.unlink(missing_ok=True)
    title = meta.get("title") if isinstance(meta, dict) else None
    return content, title if isinstance(title, str) and title.strip() else None, None


def list_titles(run):
    """Every source's title from `notebooklm source list` (worker thread); return (titles, error)."""
    out, err = notebooklm(run, "source list", ["source", "list", "-n", NOTEBOOK, "--json"])
    if err:
        return None, err
    rows = out.get("sources") if isinstance(out, dict) else out
    if not isinstance(rows, list):
        return None, "NotebookLM source list returned unexpected JSON"
    return {r["id"]: r["title"] for r in rows if isinstance(r, dict) and isinstance(r.get("id"), str)
            and isinstance(r.get("title"), str) and r["title"].strip()}, None


def load_titles():
    try:
        titles = json.loads(TITLES_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return titles if isinstance(titles, dict) else {}


def store_titles(titles):
    TITLES_FILE.parent.mkdir(parents=True, exist_ok=True)
    part = TITLES_FILE.with_name(f"{TITLES_FILE.name}.{os.getpid()}.{threading.get_ident()}.part")
    part.write_text(json.dumps(titles, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    os.replace(part, TITLES_FILE)


def load_sources(run, sids, titles, title_sids=()):
    """Fulltext for every source in `sids` not yet loaded or failed in this run (cache first, then
    concurrent fetches) into run.sources, and a title for every source in `title_sids`. Updates
    `titles` in place; returns (source ids loaded from cache, source ids fetched) by this call."""
    sources = run.sources
    texts, from_cache, to_fetch = sources["texts"], [], []
    needed = [sid for sid in dict.fromkeys(sids) if sid not in texts and sid not in sources["failed"]]
    for sid in needed:
        content = cached_fulltext(sid)
        if content is None:
            to_fetch.append(sid)
        else:
            texts[sid] = content
            from_cache.append(sid)
    untitled = [sid for sid in dict.fromkeys(title_sids)
                if not titles.get(sid) and sid not in to_fetch]
    jobs = [("fulltext", sid) for sid in to_fetch] + ([("titles", None)] if untitled else [])
    if to_fetch:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
    results = parallel(run, lambda job: (fetch_fulltext(run, job[1]) if job[0] == "fulltext"
                                         else list_titles(run)),
                       jobs, f"Waiting for NotebookLM ({len(to_fetch)} fulltexts"
                       + (", source titles" if untitled else "") + ")...")
    if any(r[-1] == CANCELLED for r in results):
        run.cancelled()

    fetched, changed = [], False
    for (kind, sid), result in zip(jobs, results):
        if kind == "titles":
            listed, err = result
            if err:
                run.log("titles_failed", error=err, untitled=untitled)
                continue
            changed = changed or any(titles.get(k) != v for k, v in listed.items())
            titles.update(listed)
            continue
        content, title, err = result
        if err:  # the hit keeps its exact search passage; only its continuation/context is lost
            run.log("fulltext_failed", source_id=sid, title=titles.get(sid), error=err)
            sources["failed"].add(sid)
            continue
        texts[sid] = content
        fetched.append(sid)
        if title and titles.get(sid) != title:
            titles[sid] = title
            changed = True
    if changed:
        store_titles(titles)
    for sid in needed:
        if sid in texts:
            run.log("fulltext", source_id=sid, title=titles.get(sid), chars=len(texts[sid]),
                    origin="cache" if sid in from_cache else "fetched")
    return from_cache, fetched


MARKUP = frozenset("*#_�")  # markdown the search chunks carry and the fulltext may not
MARKUP_ANCHOR = 120  # compact chars of a hit's end (or start) matched when the whole hit is not


def compact_markup(content, src):
    """(the fulltext without whitespace and markup, index map into the fulltext), built once."""
    if "compact_markup" not in src:
        idx = [j for j, ch in enumerate(content) if not ch.isspace() and ch not in MARKUP]
        src["compact_markup"] = ("".join(content[j] for j in idx), idx)
    return src["compact_markup"]


def strip_markup(text):
    return "".join(ch for ch in text if not ch.isspace() and ch not in MARKUP)


def locate_ignoring_markup(content, text, src):
    """Spans of the hit in the fulltext ignoring whitespace and markdown markup (search chunks of
    formatted books carry **bold** and ##### headings their fulltext lacks). When the whole hit
    does not match (a garbled character, for example), its last MARKUP_ANCHOR chars are matched,
    else its first ones, and the span is estimated from the hit's length."""
    compact, idx = compact_markup(content, src)
    needle = strip_markup(text)
    if not needle:
        return []

    def find(part):
        found, i = [], compact.find(part)
        while i != -1:
            found.append((i, i + len(part)))
            i = compact.find(part, i + 1)
        return found

    spans = [(idx[a], idx[b - 1] + 1) for a, b in find(needle)]
    if spans or len(needle) <= MARKUP_ANCHOR:
        return spans
    tail = [(idx[max(b - len(needle), 0)], idx[b - 1] + 1) for a, b in find(needle[-MARKUP_ANCHOR:])]
    if tail:
        return tail
    return [(idx[a], idx[min(a + len(needle), len(idx)) - 1] + 1)
            for a, b in find(needle[:MARKUP_ANCHOR])]


def locate(content, hit, src):
    """Find the hit's exact text in the fulltext; return (start, end, method) or None.

    Search offsets index NotebookLM's document tree, while the fulltext file joins text runs with
    "\\n", so the raw offsets drift. The hit text is matched exactly, then ignoring whitespace;
    the search offset only picks the nearest of several matches, or is used as a last resort.
    """
    text, hint = hit["text"].strip(), hit["start"] or 0
    spans = []
    i = content.find(text)
    while i != -1:
        spans.append((i, i + len(text)))
        i = content.find(text, i + 1)
    method = "exact"
    if not spans:
        if "compact" not in src:  # whitespace-free copy of the source + index map, built once
            idx = [j for j, ch in enumerate(content) if not ch.isspace()]
            src["compact"] = ("".join(content[j] for j in idx), idx)
        compact, idx = src["compact"]
        needle = "".join(text.split())
        i = compact.find(needle) if needle else -1
        while i != -1:
            spans.append((idx[i], idx[i + len(needle) - 1] + 1))
            i = compact.find(needle, i + 1)
        method = "ignoring_whitespace"
    if not spans:
        spans, method = locate_ignoring_markup(content, text, src), "ignoring_markup"
    if spans:
        return (*min(spans, key=lambda sp: abs(sp[0] - hint)), method)
    if hit["start"] is not None and hit["start"] < len(content):
        return hit["start"], min(hit["end"], len(content)), "search_offsets"
    return None


SENTENCE_ENDS = (". ", "? ", "! ", ".\"", "?\"", "!\"")


def edge_back(content, pos):
    """Move a window start outward to a line start, else a sentence start, within ALIGN_SLACK."""
    if pos <= 0 or content[pos - 1] == "\n":
        return max(pos, 0)
    lo = max(0, pos - ALIGN_SLACK)
    nl = content.rfind("\n", lo, pos)
    if nl != -1:
        return nl + 1
    ends = [content.rfind(s, lo, pos) for s in SENTENCE_ENDS]
    best = max(ends)
    return best + 2 if best != -1 else pos


def edge_forward(content, pos):
    """Move a window end outward to a line end, else a sentence end, within ALIGN_SLACK."""
    if pos >= len(content) or content[pos] == "\n":
        return min(pos, len(content))
    hi = min(len(content), pos + ALIGN_SLACK)
    nl = content.find("\n", pos, hi)
    if nl != -1:
        return nl
    ends = [i for i in (content.find(s, pos, hi) for s in SENTENCE_ENDS) if i != -1]
    return min(ends) + 1 if ends else pos


def is_question_line(line):
    return bool(QUESTION_LINE.match(line) or SPEAKER_QUESTION.match(line))


def continuation(content, end):
    """End of the immediate answer after a hit (located to end at `end`) whose search chunk stops
    before it; return (end position, status).

    The hit's own line is finished first. If that line is a question, following question lines
    are kept too until the answer starts. The answer then runs until the next speaker question or
    section boundary, or, once it exceeds CONTINUATION_SOFT chars, the next line end. status:
    "recovered"; "source_ends" (the source ends with no answer); "incomplete" (cut at
    CONTINUATION_MAX, at a sentence end where possible).
    """
    line_start = content.rfind("\n", 0, end) + 1
    pos = content.find("\n", end)
    pos = len(content) if pos == -1 else pos
    own = content[line_start:pos].strip()
    asked = ((QUESTION_LINE.match(own) and not ANSWER_ON_LINE.search(own))
             or ENDS_WITH_QUESTION.search(own))
    answer = None if asked else line_start  # a clipped answer/statement continues on its own line

    def capped():
        base = answer if answer is not None else end
        cap = min(len(content), base + CONTINUATION_MAX)
        best = max(content.rfind(s, base, cap) for s in SENTENCE_ENDS)
        return (best + 1 if best != -1 else cap), "incomplete"

    before = None  # where the previous non-empty line starts (a recipe title before its yield)
    while pos < len(content):
        nxt = content.find("\n", pos + 1)
        line_end = len(content) if nxt == -1 else nxt
        line = content[pos + 1:line_end].strip()
        if line:
            if answer is None:
                if not is_question_line(line):
                    answer = pos + 1
            elif is_question_line(line) or SECTION_LINE.match(line) or PAGE_LINE.match(line):
                return pos, "recovered"
            elif RECIPE_YIELD.match(line) and before is not None and before > answer:
                return before, "recovered"  # the next recipe starts at its title
            before = pos
        if line_end - (answer if answer is not None else end) > CONTINUATION_MAX:
            return capped()
        if answer is not None and line_end - answer >= CONTINUATION_SOFT:
            return line_end, "recovered"
        pos = line_end
    return len(content), "recovered" if answer is not None else "source_ends"


CONTINUATION_DONE = ("recovered", "source_ends")
# Recipe-book boundaries in plain fulltext (its search chunks have ##### headings, it has none):
# a page marker, or a "4 Servings" yield line under the next recipe's title.
PAGE_LINE = re.compile(r"(?:\*\*)?PAGE \d+(?:\*\*)?$")
RECIPE_YIELD = re.compile(r"\d+(?:\s*(?:-|to)\s*\d+)?\s+servings?$", re.I)
BACKWARD_DONE = ("recovered", "source_start")


def locate_start(content, text, src):
    """Where a hit's text starts in the fulltext, only when that is certain: the whole text,
    ignoring whitespace and markup, occurs exactly once. Else None: search offsets drift, and an
    estimated or ambiguous span must not decide which text precedes the hit."""
    compact, idx = compact_markup(content, src)
    needle = strip_markup(text)
    first = compact.find(needle) if needle else -1
    if first == -1 or compact.find(needle, first + 1) != -1:
        return None
    return idx[first]


def backward(content, start):
    """Start of the text before a hit that begins mid-list (the hit starts at `start`), back to
    its heading; return (position, status).

    The walk goes back line by line from the hit's line. It stops at the nearest heading: a
    "4 Servings" yield line (the recipe's title, the line before it, is included), a markdown
    heading or a speaker question (included), or a page marker or rule (excluded). status:
    "recovered"; "source_start" (no heading before the source's start); "capped" (no heading
    within BACKWARD_MAX chars: the text back to that cap, from a line start, and the start is
    still missing)."""
    lo = max(0, start - BACKWARD_MAX)
    end = content.rfind("\n", 0, start)  # the newline that ends the line before the hit's line
    yield_at = None
    while end > 0:
        ls = content.rfind("\n", 0, end) + 1
        if ls < lo:
            break
        line = content[ls:end].strip()
        if line:
            if yield_at is not None:
                return ls, "recovered"  # the recipe title above its yield line
            if RECIPE_YIELD.match(line):
                yield_at = ls
            elif SECTION_LINE.match(line) and line.startswith("#") or is_question_line(line):
                return ls, "recovered"
            elif PAGE_LINE.match(line) or SECTION_LINE.match(line):
                return end + 1, "recovered"
        end = ls - 1
    if yield_at is not None:
        return yield_at, "recovered"  # a yield line with no title within reach
    if end <= 0 and lo == 0:
        return 0, "source_start"
    nl = content.find("\n", lo, start)
    return (nl + 1 if nl != -1 and lo > 0 else lo), "capped"


def hit_chars(c):
    """Chars a candidate would put into the evidence: its passage, its continuation (forward and
    backward) and a header."""
    return (len(c["text"].strip()) + len(c.get("continuation_text") or "")
            + len(c.get("backward_text") or "") + BYPASS_HIT_OVERHEAD)


def hydrate(run, candidates, titles, round_n=1, budget=None, prior_chars=0):
    """Add the text that continues each cut-off hit (forward) or leads into it (backward).

    Only flagged hits are fetched, within the fetch cap and the evidence budget. Each hit gets a
    status and the exact source text, or None.
    """
    clipped = [c for c in candidates if c["needs_continuation"]]
    headless = [c for c in candidates if fragment_start(c["text"])]
    backward_ids = {c["hit_id"] for c in headless}
    if not clipped and not headless:
        return clipped
    clipped.sort(key=lambda c: (c["rank"] is None, c["rank"] or 0))
    work = sorted({c["hit_id"]: c for c in clipped + headless}.values(),
                  key=lambda c: (c["rank"] is None, c["rank"] or 0))
    sids = list(dict.fromkeys(c["source_id"] for c in work))
    uncached = [s for s in sids if s not in run.sources["texts"] and s not in run.sources["failed"]
                and cached_fulltext(s) is None]
    capped = set(uncached[CONTINUATION_MAX_FETCHES:])
    if capped:
        run.log("continuation_fetch_cap", round=round_n, limit=CONTINUATION_MAX_FETCHES,
                skipped_sources=sorted(capped))
    load_sources(run, [s for s in sids if s not in capped], titles)
    base = prior_chars + sum(hit_chars({**c, "continuation_text": None, "backward_text": None})
                             for c in candidates)
    room = None if budget is None or base > budget else budget - base
    for c in work:
        sid = c["source_id"]
        content = run.sources["texts"].get(sid)
        aux = run.sources["aux"].setdefault(sid, {})
        if c["needs_continuation"]:
            span = locate(content, c, aux) if content else None
            c["continuation_end"] = c["continuation_text"] = None
            if sid in capped:
                c["continuation_status"] = "skipped_fetch_cap"
            elif content is None:
                c["continuation_status"] = "no_fulltext"
            elif not span or span[2] == "search_offsets":
                # Raw search offsets drift from the fulltext: text read from there is not this
                # hit's continuation.
                c["continuation_status"] = "unlocated"
            else:
                end, status = continuation(content, span[1])
                text = content[span[1]:end].strip() or None
                if room is not None and text and len(text) > room:
                    c["continuation_status"] = "skipped_budget"
                    run.log("continuation_skipped", hit_id=c["hit_id"], reason="evidence budget",
                            chars=len(text), room=room)
                else:
                    c["continuation_status"], c["continuation_end"] = status, end
                    c["continuation_text"] = text
                    if room is not None:
                        room -= len(text or "")
            run.log("continuation_hit", hit_id=c["hit_id"], source_id=sid,
                    reason=c["continuation_reason"], status=c["continuation_status"],
                    alignment=span[2] if span else None,
                    chars=len(c["continuation_text"] or ""))
        if c["hit_id"] in backward_ids:
            start = locate_start(content, c["text"].strip(), aux) if content else None
            c["backward_start"] = c["backward_text"] = None
            if sid in capped:
                c["backward_status"] = "skipped_fetch_cap"
            elif content is None:
                c["backward_status"] = "no_fulltext"
            elif start is None:
                c["backward_status"] = "unlocated"  # no certain match: the start stays missing
            else:
                pos, status = backward(content, start)
                text = content[pos:start].strip() or None
                if room is not None and text and len(text) > room:
                    c["backward_status"] = "skipped_budget"
                    run.log("continuation_skipped", hit_id=c["hit_id"], reason="evidence budget",
                            chars=len(text), room=room, direction="backward")
                else:
                    c["backward_status"], c["backward_start"], c["backward_text"] = status, pos, text
                    if room is not None:
                        room -= len(text or "")
            run.log("backward_hit", hit_id=c["hit_id"], source_id=sid,
                    status=c["backward_status"], chars=len(c["backward_text"] or ""))
    run.save(f"continuations-{round_n}.json", json.dumps(
        [{k: c[k] for k in ("hit_id", "source_id", "continuation_reason", "continuation_status",
                            "continuation_end", "continuation_text")} for c in clipped],
        indent=1, ensure_ascii=False))
    if headless:
        run.save(f"backward-{round_n}.json", json.dumps(
            [{k: c[k] for k in ("hit_id", "source_id", "backward_status", "backward_start",
                                "backward_text")} for c in headless],
            indent=1, ensure_ascii=False))
    return clipped


def expand(content, start, end, window, forward_end=None):
    """Context window around a located hit: the whole hit, about `window` chars before/after,
    moved outward to natural line/sentence boundaries. It reaches further (up to QA_SLACK) only
    to complete the immediate question/answer: back to the question of an answer it starts in,
    forward through the answer of a question it ends on. A hit with a recovered continuation
    instead runs forward at least to `forward_end`, the end of its immediate answer."""
    before, after = window
    ws = edge_back(content, max(0, start - before))
    we = edge_forward(content, min(len(content), end + after))
    if forward_end is not None:
        we = max(we, forward_end)
    if content.startswith("A:", ws):
        q = content.rfind("\nQ:", max(0, ws - QA_SLACK), ws)
        if q != -1:
            ws = q + 1
        elif ws - QA_SLACK <= 0 and content.startswith("Q:"):
            ws = 0
    last_line = max(content.rfind("\n", ws, we) + 1, ws)
    if forward_end is None and content.startswith("Q:", last_line):
        a = content.find("\nA:", we, we + QA_SLACK)
        if a != -1:
            nl = content.find("\n", a + 1, a + 1 + QA_SLACK)
            we = nl if nl != -1 else edge_forward(content, min(len(content), a + 1 + QA_SLACK))
    return ws, we


CONTINUATION_NOTE = ("[Note: this passage ends at a question or cut-off point; the source text "
                     "that follows it was not retrieved in full.]")
FRAGMENT_START_NOTE = ("[Note: this passage starts partway through a list; the text before it "
                       "(such as a recipe's title or first items) was not retrieved.]")


def provenance(hit):
    """A hit's provenance for unjudged (selector-bypassed) evidence: raw search ids and origin."""
    raw = ", ".join(str(r) for r in hit.get("raw_ids") or []) or "none"
    return f"raw: {raw}; origin: {hit.get('origin') or 'fresh'}"


def assemble(selected, context_ids, texts, spans, titles, reduced, with_provenance=False,
             groups=None):
    """Build the evidence blocks in priority order and return (evidence text, diagnostics, excerpts).

    Passages are grouped under the fact question they answer; overlapping windows of one source
    merge into one block, so no source text is repeated.
    """
    order = {h["hit_id"]: i for i, h in enumerate(selected)}
    by_id = {h["hit_id"]: h for h in selected}

    def cont_end(i):
        return by_id[i].get("continuation_end") if spans.get(i) else None

    def incomplete(i):
        return (by_id[i]["needs_continuation"]
                and by_id[i].get("continuation_status") not in CONTINUATION_DONE)

    blocks, placed = [], set()
    for sid, content in texts.items():
        located = [h["hit_id"] for h in selected if h["source_id"] == sid and spans.get(h["hit_id"])]
        windows = []
        for i in located:
            if i in context_ids:
                windows.append((*expand(content, *spans[i][:2],
                                        REDUCED_WINDOW if i in reduced else CONTEXT_WINDOW,
                                        cont_end(i)), i))
            elif cont_end(i) is not None:
                windows.append((spans[i][0], max(spans[i][1], cont_end(i)), i))
        merged = []  # [start, end, hit ids, has context]
        for ws, we, i in sorted(windows):
            is_context = i in context_ids
            if merged and ws <= merged[-1][1] + (MERGE_GAP if is_context or merged[-1][3] else 0):
                m = merged[-1]
                m[1], m[3] = max(m[1], we), m[3] or is_context
                m[2].append(i)
            else:
                merged.append([ws, we, [i], is_context])
        for i in located:
            if any(i in m[2] for m in merged):
                continue
            for m in merged:
                if m[0] <= spans[i][0] and spans[i][1] <= m[1]:
                    m[2].append(i)
                    break
        for ws, we, ids, is_context in merged:
            ids.sort(key=lambda i: spans[i][0])  # passages in document order within the block
            block = {"source_id": sid, "hit_ids": ids, "context": None, "continuation": None,
                     "text_start": ws, "text_end": we}
            if is_context:
                block["context"] = content[ws:we]
            else:  # the earliest passage plus the source text after it contains every hit here
                block["continuation"] = content[spans[ids[0]][1]:we]
            blocks.append(block)
            placed.update(ids)
    blocks += [{"source_id": h["source_id"], "hit_ids": [h["hit_id"]], "context": None,
                "continuation": None} for h in selected if h["hit_id"] not in placed]
    blocks.sort(key=lambda b: min(order[i] for i in b["hit_ids"]))
    heads, tail = group_headings(blocks, order, groups) if groups else ({}, [])

    def queries(i):
        return list(dict.fromkeys(f["query"] for f in by_id[i]["found_by"]))

    def passage(i):
        head = f"PASSAGE [{i}]" + (f" ({provenance(by_id[i])})" if with_provenance else "")
        text = by_id[i]["text"].strip()
        headless = (fragment_start(text)
                    and by_id[i].get("backward_status") not in BACKWARD_DONE)
        note = f"\n{FRAGMENT_START_NOTE}" if headless else ""
        before = by_id[i].get("backward_text")
        if before:  # the recovered text before a passage that starts mid-list
            return (f"PRECEDING (exact source text immediately before [{i}]):\n{before}\n"
                    f"{head}:{note}\n{text}")
        return f"{head}:{note}\n{text}"

    rendered, diagnostics, excerpts = [], [], []
    for n, b in enumerate(blocks):
        title = titles.get(b["source_id"])
        date = source_date(title) if with_provenance and title else None
        # The readable name (a compilation's heading or date comes from the block's text)
        label = readable_source(title, "\n".join(
            [by_id[i].get("backward_text") or "" for i in b["hit_ids"]]
            + [by_id[i]["text"] for i in b["hit_ids"]]
            + [b["continuation"] or "", b["context"] or ""]))
        parts = heads.get(n, []) + [f"SOURCE: {label}" + (f" (date: {date})" if date else "")]
        if b["continuation"] is not None:
            shown = b["hit_ids"][:1]
            parts.append(passage(b["hit_ids"][0]))
            if b["continuation"].strip():
                parts.append(f"CONTINUATION:\n{b['continuation'].strip()}")
            if any(incomplete(i) for i in b["hit_ids"]):
                parts.append(CONTINUATION_NOTE)
        else:
            shown = b["hit_ids"]
            for i in b["hit_ids"]:
                parts.append(passage(i))
                if incomplete(i):
                    parts.append(CONTINUATION_NOTE)
            if b["context"] is not None:
                parts.append(f"CONTEXT:\n{b['context'].strip()}")
        rendered.append("\n".join(parts))
        kind = ("context" if b["context"] is not None else
                "continuation" if b["continuation"] is not None else "passage")
        diagnostics.append({
            "source_id": b["source_id"], "source_title": titles.get(b["source_id"]),
            "kind": kind, "text_start": b.get("text_start"), "text_end": b.get("text_end"),
            "hits": [{"hit_id": i, "priority": order[i] + 1, "rank": by_id[i]["rank"],
                      "context_requested": i in context_ids, "context_reduced": i in reduced,
                      "needs_continuation": by_id[i]["needs_continuation"],
                      "continuation": by_id[i].get("continuation_status"),
                      "queries": queries(i),
                      "search_start": by_id[i]["start"], "search_end": by_id[i]["end"],
                      "text_start": spans[i][0] if spans.get(i) else None,
                      "text_end": spans[i][1] if spans.get(i) else None,
                      "alignment": spans[i][2] if spans.get(i) else
                      ("unlocated" if b["source_id"] in texts else "no_fulltext")}
                     for i in b["hit_ids"]]})
        excerpts.append({
            "source_id": b["source_id"], "kind": kind, "label": label,
            "priority": min(order[i] for i in b["hit_ids"]) + 1,
            "passages": [{"hit_id": i, "text": by_id[i]["text"].strip(), "queries": queries(i),
                          **({"preceding": by_id[i]["backward_text"]}
                             if by_id[i].get("backward_text") else {})}
                         for i in shown],
            "continuation": (b["continuation"] or "").strip() or None,
            "context": (b["context"] or "").strip() or None,
            "incomplete": any(incomplete(i) for i in b["hit_ids"])})
    if tail and rendered:
        rendered[-1] += "\n\n" + "\n".join(tail)
    elif tail:
        rendered.append("\n".join(tail))
    return "\n\n=====\n\n".join(rendered), diagnostics, excerpts


OTHER_PASSAGES_HEADING = ("OTHER PASSAGES (research memory and the earlier turn; not cited for a "
                          "fact question above)")


def group_headings(blocks, order, groups):
    """Sort `blocks` (in place) by fact group, then priority; return ({block index: heading
    lines placed before it}, heading lines left after the last block) (see assemble). A question
    whose passages all sit under an earlier question gets its heading before the next group's,
    naming them; one with no passage says so."""
    first_group = {}
    for k, (_, ids) in enumerate(groups):
        for i in ids:
            first_group.setdefault(i, k)
    other = len(groups)

    def group(b):
        return min(first_group.get(i, other) for i in b["hit_ids"])
    blocks.sort(key=lambda b: (group(b), min(order[i] for i in b["hit_ids"])))
    starts = {}
    for n, b in enumerate(blocks):
        starts.setdefault(group(b), n)
    heads, waiting = {}, []
    for k, (heading, ids) in enumerate(list(groups) + [(OTHER_PASSAGES_HEADING, [])]):
        elsewhere = [i for i in ids if first_group.get(i, k) != k]
        line = heading + (f"\n(also answered by {''.join(f'[{i}]' for i in elsewhere)}, under an "
                          "earlier question)" if elsewhere else "")
        if k not in starts:
            if k < other:
                waiting.append(line if ids else heading + "\n(no passage cited for it)")
            continue
        heads[starts[k]] = waiting + [line]
        waiting = []
    return heads, waiting


def build_evidence(run, selected, context_ids, depth, titles, round_n=1, groups=None):
    """Evidence for the reasoner: exact passages (with any recovered continuation) for all
    selected hits, exact surrounding text for context hits only, kept near or under the depth's
    soft size budget.

    Returns (evidence text, stats, sources). Retrieval metadata goes to diagnostic files only;
    sources is the evidence grouped by document (priority order) for display.
    """
    by_id = {h["hit_id"]: h for h in selected}
    from_cache, fetched = load_sources(run, [by_id[i]["source_id"] for i in context_ids], titles,
                                       [h["source_id"] for h in selected])
    texts = run.sources["texts"]
    spans = {h["hit_id"]: locate(texts[h["source_id"]], h,
                                 run.sources["aux"].setdefault(h["source_id"], {}))
             for h in selected if h["source_id"] in texts}

    budget = EVIDENCE_BUDGET[depth]
    reduced = []
    # Unjudged (selector-bypassed) hits carry their provenance: raw ids, origin, source date.
    marked = any(h.get("unjudged") for h in selected)
    evidence, diagnostics, excerpts = assemble(selected, context_ids, texts, spans, titles, set(),
                                               marked, groups)
    if len(evidence) > budget * FAR_OVER_BUDGET:
        # Shrink the context of the lowest-priority context hits first; passages are never dropped,
        # and a recovered continuation is never cut (the window still reaches its end).
        for i in reversed([i for i in context_ids if spans.get(i)]):
            if len(evidence) <= budget:
                break
            reduced.append(i)
            evidence, diagnostics, excerpts = assemble(selected, context_ids, texts, spans, titles,
                                                       set(reduced), marked, groups)

    clipped = [h for h in selected if h["needs_continuation"]]
    stats = {
        "depth": depth, "budget_chars": budget, "chars": len(evidence),
        "over_budget": len(evidence) > budget, "blocks": len(diagnostics),
        "selected": len(selected), "context_hits": len(context_ids),
        "context_reduced": reduced,
        "context_unlocated": [i for i in context_ids
                              if by_id[i]["source_id"] in texts and not spans.get(i)],
        "context_without_fulltext": [i for i in context_ids if by_id[i]["source_id"] not in texts],
        "continuation_selected": [h["hit_id"] for h in clipped],
        "continuation_status": {h["hit_id"]: h.get("continuation_status") for h in clipped},
        "continuation_incomplete": [h["hit_id"] for h in clipped
                                    if h.get("continuation_status") not in CONTINUATION_DONE],
        "fulltext_from_cache": [{"source_id": s, "title": titles.get(s)} for s in from_cache],
        "fulltext_fetched": [{"source_id": s, "title": titles.get(s)} for s in fetched],
    }
    run.log("evidence", **stats)
    run.save(f"evidence-{round_n}.txt", evidence)
    run.save(f"evidence-{round_n}.diagnostics.json", json.dumps({"stats": stats, "blocks": diagnostics},
                                                       indent=1, ensure_ascii=False))
    sources = {}
    for e in excerpts:
        title = titles.get(e["source_id"])
        sources.setdefault(e["source_id"], {"source_id": e["source_id"], "title": title,
                                            "name": readable_source(title),
                                            "date": source_date(title),
                                            "excerpts": []})["excerpts"].append(e)
    return evidence, stats, list(sources.values())


# ---- research memory --------------------------------------------------------------------------
# Every memory step is optional: a missing or empty database, or any memory failure, leaves the
# NotebookLM-only pipeline exactly as it was (failures are logged and shown in the trace).

def memory_disabled():
    return os.environ.get("CRA_MEMORY", "").strip().lower() in ("0", "off", "false", "no")


def open_memory(create):
    """The research memory store, or None when memory is disabled or (create=False) its database
    does not exist yet."""
    if memory_disabled():
        return None
    import research_memory
    path = Path(MEMORY_DB or os.environ.get("CRA_MEMORY_DB") or research_memory.DEFAULT_DB)
    if not create and not path.exists():
        return None
    return research_memory.MemoryStore(path)


def sha256(value):
    """Hex digest of a string, or of a JSON value serialized with sorted keys."""
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True,
                                                           ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def corpus_identity():
    """The corpus the answer is researched against: the notebook id(s) and CORPUS_EPOCH. There is
    no local source manifest (the titles cache grows during runs, so it is not one): the identity
    is "weak", and entries older than REUSE_MAX_AGE_HOURS_WEAK_CORPUS miss. NotebookLM is never
    called to establish it."""
    manifest = None
    return {"notebooks": sorted([NOTEBOOK]), "epoch": CORPUS_EPOCH, "manifest": manifest,
            "strength": "strong" if manifest else "weak"}


def corpus_mismatch(stored, current):
    """Why a stored corpus identity differs from the current one, else None."""
    if not isinstance(stored, dict):
        return "corpus identity missing"
    if stored.get("notebooks") != current["notebooks"]:
        return "corpus notebooks changed"
    if stored.get("epoch") != current["epoch"]:
        return f"corpus epoch changed ({stored.get('epoch')} -> {current['epoch']})"
    if stored.get("manifest") != current["manifest"]:
        return "corpus manifest changed"
    return None


def too_old(corpus, ts):
    """Why an entry recorded at `ts` is too old under a weak corpus identity, else None."""
    if corpus["strength"] != "weak":
        return None
    if not isinstance(ts, (int, float)):
        return "entry age unknown under weak corpus identity"
    hours = (time.time() - ts) / 3600
    if hours > REUSE_MAX_AGE_HOURS_WEAK_CORPUS:
        return (f"too old under weak corpus identity ({hours:.0f} h > "
                f"{REUSE_MAX_AGE_HOURS_WEAK_CORPUS:.0f} h)")
    return None


def write_json_atomic(path, data):
    """Write JSON under a temporary name, flush it to disk and move it into place, so a reader
    never sees a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.part")
    try:
        with open(part, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def read_entry(path):
    """(index entry, None), or (None, miss reason)."""
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "no entry"
    except (OSError, ValueError) as e:
        return None, f"entry unreadable ({type(e).__name__})"
    return (entry, None) if isinstance(entry, dict) else (None, "entry unreadable")


def search_args(query):
    """The NotebookLM source-search request for one query ("--" so a query starting with "-" is
    not parsed as an option)."""
    return ["source", "search", "-n", NOTEBOOK, "--limit", str(SEARCH_LIMIT), "--json", "--",
            query]


def retrieval_key(query):
    """Identity of a NotebookLM search request: the full request with the query as sent (NFKC,
    whitespace collapsed), and the parse version of its response."""
    query = " ".join(unicodedata.normalize("NFKC", query).split())
    return sha256({"request": search_args(query), "parse": RETRIEVAL_PARSE_VERSION})


def is_passage(r):
    """A search response item search() uses: a source id and non-empty text."""
    return isinstance(r, dict) and bool(r.get("source_id")) and bool((r.get("text") or "").strip())


def retrieval_lookup(run, query):
    """A stored response to the identical search request on the same corpus identity:
    ({"result" (the parsed response, identical to the original), "run_id", "retrieved_at"}, None,
    key), or (None, miss reason, key). Every passage must still load from primary memory with
    its exact text."""
    key = retrieval_key(query)
    if run.fresh:
        return None, "bypassed (fresh run)", key
    try:
        entry, reason = read_entry(REUSE_DIR / "retrieval" / f"{key}.json")
        if entry is None:
            return None, reason, key
        corpus = corpus_identity()
        reason = (("parse version changed" if entry.get("parse") != RETRIEVAL_PARSE_VERSION
                   else None)
                  or corpus_mismatch(entry.get("corpus"), corpus)
                  or too_old(corpus, entry.get("retrieved_ts")))
        if reason:
            return None, reason, key
        store = open_memory(create=False)
        if store is None:
            return None, "research memory unavailable", key
        import research_memory as rm
        result = []
        with store:
            for item in entry["items"]:
                if "inline" in item:
                    result.append(item["inline"])
                    continue
                row = store.db.execute("SELECT layer, text FROM units WHERE unit_id = ?",
                                       (item["unit_id"],)).fetchone()
                if row is None or row["layer"] != rm.PRIMARY or sha256(row["text"]) != item["sha256"]:
                    return None, "passage missing from research memory", key
                result.append({k: row["text"] if k == "text" else v
                               for k, v in item["fields"].items()})
        return {"result": result, "run_id": entry.get("run_id"),
                "retrieved_at": entry.get("retrieved_at")}, None, key
    except Exception as e:  # noqa: BLE001 - a failed lookup is a miss
        return None, f"lookup error ({e!r})"[:200], key


def retrieval_store(run, query, key, result, round_n):
    """Cache one successful search response: its passages go to primary memory (the same units
    the run's capture records) and the entry stores references to them. Nothing is written for
    a response without passages, or when memory is off."""
    reason = None
    try:
        if not any(is_passage(r) for r in result):
            reason = "no passages"
        else:
            store = open_memory(create=True)
            if store is None:
                reason = "research memory disabled"
            else:
                import research_memory as rm
                items = []
                with store:
                    for r in result:
                        if not is_passage(r):
                            items.append({"inline": r})
                            continue
                        uid = rm.unit_id_for(rm.PRIMARY, rm.primary_key(r["source_id"], None),
                                             rm.fingerprint(r["text"]))
                        if store.layer(uid) is None:
                            run.cache_units.add(uid)
                        uid = store.add_primary(r["text"], r["source_id"])
                        stored = store.db.execute("SELECT text FROM units WHERE unit_id = ?",
                                                  (uid,)).fetchone()["text"]
                        if stored != r["text"]:  # an earlier whitespace variant of the passage
                            reason = "passage differs from its stored unit"
                            break
                        items.append({"unit_id": uid, "sha256": sha256(r["text"]),
                                      "fields": {k: None if k == "text" else v
                                                 for k, v in r.items()}})
                if reason is None:
                    now = time.time()
                    write_json_atomic(REUSE_DIR / "retrieval" / f"{key}.json", {
                        "version": 1, "query": query, "notebook": NOTEBOOK,
                        "parse": RETRIEVAL_PARSE_VERSION, "corpus": corpus_identity(),
                        "run_id": run.dir.name if run.dir else None, "round": round_n,
                        "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now)),
                        "retrieved_ts": now, "items": items})
    except Exception as e:  # noqa: BLE001 - a failed cache write only costs a later miss
        reason = f"write error ({e!r})"[:200]
    run.log("retrieval_cache_write", key=key[:12], query=query, written=reason is None,
            **({"reason": reason} if reason else {}))
