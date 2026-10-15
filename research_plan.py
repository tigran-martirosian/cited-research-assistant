"""Planning: turning the question into requirements and fact questions.

Part of the research pipeline; research.py re-exports everything. See docs/architecture.md."""

import json
import re
from pathlib import Path
from research_base import (
    ANSWER_FROM_TURN,
    ANSWER_FROM_TURN_ASKS,
    ASKS_MAX,
    COMMUNITY_PICK_MAX,
    DEPTH_MAX_SEARCHES,
    MAX_REQUIREMENTS,
    MEMORY_SECONDARY_MAX,
    PLANNER,
    PLANNER_SCHEMA,
    PLANNER_SYSTEM,
    PLANNER_TEXT_SYSTEM,
    QUERY_OVERLAP_MAX,
    REPAIR_MAX_SEARCHES,
    REQUIREMENT_KINDS,
    RESULT_FILE,
    ResearchError,
    SEARCH_TYPES,
    TYPE_MAX_SEARCHES,
    VERIFY_MAX,
    claude,
    clean,
)
from research_checks import (
    HEADING,
    QUERY_STOPWORDS,
    REPAIR_QUERY_WORDS,
    evidence_blocks,
)


def normalize_plan(out, question):
    """Clean the planner's output (pure: plan() and the tests use it). Returns (depth,
    requirements, searches, notes for the run log).

    Requirements are renumbered r1.. with a valid kind; a plan without any falls back to the
    question itself as one claim requirement. Searches become {"query", "covers", "type"} with
    known requirement ids only (type defaults to "literal"; TYPE_MAX_SEARCHES caps component and
    vocabulary searches, later ones dropped first) (a lone requirement is implied when a search names none); a repeated
    query merges into the first. Over the depth's limit, searches that add coverage are kept
    first, in plan order, so capping drops coverage only when the limit leaves no choice.
    """
    notes = {}
    depth = out.get("depth")
    if depth not in DEPTH_MAX_SEARCHES:
        notes["depth_invalid"] = depth
        depth = "normal"
    requirements, rename = [], {}
    for r in out.get("requirements") or []:
        text = clean(r.get("text")) if isinstance(r, dict) else ""
        if not text or len(requirements) >= MAX_REQUIREMENTS:
            continue
        rid = f"r{len(requirements) + 1}"
        rename.setdefault(clean(r.get("id")) or rid, rid)
        kind = r.get("kind") if r.get("kind") in REQUIREMENT_KINDS else "claim"
        requirements.append({"id": rid, "kind": kind, "text": text,
                             **({"exact": True} if r.get("exact") is True else {})})
    if not requirements:
        notes["requirements_fallback"] = True
        requirements = [{"id": "r1", "kind": "claim", "text": clean(question)}]

    by_key = {}
    for s in out.get("searches") or []:
        query = clean(s.get("query") if isinstance(s, dict) else s)
        if not query:
            continue
        named = (s.get("covers") if isinstance(s, dict) else None) or []
        covers = [rename[k] for k in (clean(c) for c in named if isinstance(c, str)) if k in rename]
        if not covers and len(requirements) == 1:
            covers = ["r1"]
        kind = s.get("type") if isinstance(s, dict) else None
        prior = by_key.setdefault(query.lower(), {"query": query, "covers": [],
                                                  "type": kind if kind in SEARCH_TYPES
                                                  else "literal"})
        prior["covers"] = list(dict.fromkeys(prior["covers"] + covers))
    searches = list(by_key.values())
    unlabeled = [s["query"] for s in searches if not s["covers"]]
    if unlabeled:
        notes["searches_without_covers"] = unlabeled
    for kind, most in TYPE_MAX_SEARCHES.items():  # per-type caps first, in plan order
        of_kind = [s for s in searches if s["type"] == kind]
        if len(of_kind) > most:
            notes.setdefault("searches_type_capped", {})[kind] = [s["query"] for s in of_kind[most:]]
            searches = [s for s in searches if s not in of_kind[most:]]

    limit = DEPTH_MAX_SEARCHES[depth]
    if len(searches) > limit:
        kept, covered = [], set()
        for s in searches:  # first the searches that add coverage, in plan order
            if len(kept) < limit and set(s["covers"]) - covered:
                kept.append(s)
                covered.update(s["covers"])
        for s in searches:  # then any slots left, in plan order
            if len(kept) < limit and s not in kept:
                kept.append(s)
        notes["searches_capped"] = {"limit": limit,
                                    "dropped": [s["query"] for s in searches if s not in kept]}
        searches = [s for s in searches if s in kept]
    covered = {c for s in searches for c in s["covers"]}
    uncovered = [r["id"] for r in requirements if r["id"] not in covered]
    if uncovered:
        notes["requirements_uncovered"] = uncovered
    return depth, requirements, searches, notes


def normalize_requested_parts(parts):
    """The planner's requested_parts cleaned (pure): entries with an attribute and exactly one of
    part / per_component_of, as {"part", "attribute"} or {"per_component_of", "attribute"}."""
    out = []
    for x in parts or []:
        if not isinstance(x, dict):
            continue
        part, whole, attr = (clean(x.get(k)) for k in ("part", "per_component_of", "attribute"))
        if attr and bool(part) != bool(whole):
            out.append({"per_component_of": whole, "attribute": attr} if whole
                       else {"part": part, "attribute": attr})
    return out


def normalize_verifications(items, community, asks):
    """The planner's verification questions cleaned (pure): each names a known community
    record (s1..), has a question that repeats no ask, and a search string (the question's key
    terms when the planner gave none); at most VERIFY_MAX. Returns [{"record", "unit_id",
    "question", "search"}]."""
    ids = {f"s{n}": s["unit_id"] for n, s in enumerate(community or [], 1)}
    out, seen = [], {a.lower() for a in asks or []}
    for x in items or []:
        if not isinstance(x, dict) or len(out) >= VERIFY_MAX:
            continue
        record = clean(x.get("record")).strip("[]")
        question = clean(x.get("question")).replace("|", "/")
        if record not in ids or not question or question.lower() in seen:
            continue
        seen.add(question.lower())
        out.append({"record": record, "unit_id": ids[record], "question": question,
                    "search": cap_query(clean(x.get("search")).replace("|", "/"))
                              or search_terms(question)})
    return out


def pick_community(items, community, verifications):
    """The community records the answer uses (pure): those the planner listed in
    "community" (ids s1.. of COMMUNITY RECORDS, in its order, at most COMMUNITY_PICK_MAX), then any
    record with a verification not listed. Without a "community" list (an older or unreadable
    reply) the top MEMORY_SECONDARY_MAX records are kept. Returns (picked records, planner_picked)."""
    community = list(community or [])
    if not isinstance(items, list):
        return community[:MEMORY_SECONDARY_MAX], False
    by_id = {f"s{n}": s for n, s in enumerate(community, 1)}
    out = []
    for x in items:
        s = by_id.get(clean(x if isinstance(x, str) else "").strip("[]"))
        if s is not None and s not in out and len(out) < COMMUNITY_PICK_MAX:
            out.append(s)
    verified = {v["unit_id"] for v in verifications or []}
    out += [s for s in community if s["unit_id"] in verified and s not in out]
    return out, True


def normalize_asks(asks, question, most=ASKS_MAX, allow_empty=False):
    """The planner's fact questions cleaned (pure): non-empty strings, "|" removed, repeats
    (case-insensitive) dropped, at most `most`. Without any, the question itself is the ask,
    unless allow_empty (a follow-up answered from the related turn's evidence)."""
    out, seen = [], set()
    for a in asks or []:
        text = clean(a if isinstance(a, str) else "").replace("|", "/")
        if text and text.lower() not in seen and len(out) < most:
            seen.add(text.lower())
            out.append(text)
    return out or ([] if allow_empty else [clean(question)])


def normalize_reuse(value, related):
    """The planner's reuse decision (pure): ANSWER_FROM_TURN only for a follow-up whose
    related turn has passages to answer from; anything else is "research"."""
    if (value == ANSWER_FROM_TURN and related is not None
            and (related.get("retrieved") or related.get("cited"))):
        return ANSWER_FROM_TURN
    return "research"


def coverage_followup(parsed, requested_parts, depth, pass_n, followup_done, earlier):
    """Whether the reasoner's COVERAGE line triggers the one follow-up round (pure); returns
    (fire, queries, reason). It fires when an entry is "no", on the first pass, before any
    follow-up, at a depth other than quick ("direct"), with at least one usable query. Queries:
    the reasoner's own DECISION queries first, then "<component> <attribute>" per "no" entry
    (the attribute of the named part, else of the per-component request), each dropped when it
    rewords an earlier query (repeats_query), at most REPAIR_MAX_SEARCHES."""
    if pass_n != 1 or followup_done:
        return False, [], "not the first pass"
    if depth == "direct":
        return False, [], "quick depth"
    missing = [part for part, mark in parsed.get("coverage") or [] if mark == "no"]
    if not missing:
        return False, [], "no coverage gap"
    named = {x["part"].lower(): x["attribute"] for x in requested_parts if x.get("part")}
    shared = next((x["attribute"] for x in requested_parts if x.get("per_component_of")), None)
    proposed = list(parsed.get("queries") or [])
    for part in missing:
        attr = named.get(part.lower()) or shared or next(iter(named.values()), "")
        proposed.append(clean(f"{part} {attr}") if attr and attr.lower() not in part.lower()
                        else part)
    queries = []
    for q in proposed:
        if q and not repeats_query(q, list(earlier) + queries):
            queries.append(q)
        if len(queries) >= REPAIR_MAX_SEARCHES:
            break
    if not queries:
        return False, [], "every follow-up query repeats an earlier search"
    return True, queries, f"coverage no: {', '.join(missing)}"


def validate_plan(out):
    """Problems with a raw planner output (pure; [] when valid): case_frame must be the last
    field, every search needs a known type, and the depth's total cap and the per-type caps
    (TYPE_MAX_SEARCHES) must hold. normalize_plan still enforces the caps; this reports them."""
    problems = []
    if not isinstance(out, dict):
        return ["plan is not an object"]
    keys = list(out)
    if "case_frame" in out and keys[-1] != "case_frame":
        problems.append(f"case_frame is not the last field (order: {keys})")
    depth = out.get("depth")
    searches = [s for s in out.get("searches") or [] if isinstance(s, dict)]
    limit = DEPTH_MAX_SEARCHES.get(depth)
    if limit is None:
        problems.append(f"unknown depth {depth!r}")
    elif len(searches) > limit:
        problems.append(f"{len(searches)} searches over the {depth} cap of {limit}")
    bad = [s.get("query") for s in searches if s.get("type") not in SEARCH_TYPES]
    if bad:
        problems.append(f"searches without a valid type: {bad}")
    for kind, most in TYPE_MAX_SEARCHES.items():
        n = sum(1 for s in searches if s.get("type") == kind)
        if n > most:
            problems.append(f"{n} {kind} searches over the cap of {most}")
    return problems


# Words that name the kind of text sought, not its subject: they do not make a query new.
GENERIC_QUERY_WORDS = frozenset(
    "make making made prepare preparing preparation method methods recipe recipes way ways "
    "process procedure steps step instructions separate separating separation use using used "
    "about said say says author".split())


def query_terms_set(query, other=()):
    """A query's normalized subject terms (pure): lowercase words without stopwords or generic
    query words, with adjacent words joined when the joined form is a term of `other` (so
    "expense claim" matches "expenseclaim")."""
    words = [w for w in re.findall(r"[a-z0-9]+", (query or "").lower()) if w not in QUERY_STOPWORDS]
    other, terms, i = set(other), [], 0
    while i < len(words):
        if i + 1 < len(words) and words[i] + words[i + 1] in other:
            terms.append(words[i] + words[i + 1])
            i += 2
            continue
        terms.append(words[i])
        i += 1
    return {t for t in terms if t not in GENERIC_QUERY_WORDS}


def query_overlap(a, b):
    """Overlap of two queries' subject terms (pure): shared terms over the smaller set, 0..1."""
    raw_a = set(re.findall(r"[a-z0-9]+", (a or "").lower()))
    raw_b = set(re.findall(r"[a-z0-9]+", (b or "").lower()))
    ta, tb = query_terms_set(a, raw_b), query_terms_set(b, raw_a)
    if not ta or not tb:
        return 1.0 if ta == tb else 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def repeats_query(query, earlier):
    """The earlier query that `query` rewords (overlap >= QUERY_OVERLAP_MAX), else None."""
    return next((q for q in earlier if query_overlap(query, q) >= QUERY_OVERLAP_MAX), None)


def unwrap_plan(out):
    """A text plan made usable (pure), or None: a field nested inside an object of its own
    name ({"requirements": {"requirements": [...]}}) is unwrapped, and the plan must have a
    known depth and non-empty requirements and searches lists."""
    if not isinstance(out, dict):
        return None
    out = dict(out)
    for key in ("requirements", "searches", "requested_parts", "case_frame", "depth"):
        value = out.get(key)
        if isinstance(value, dict) and set(value) == {key}:
            out[key] = value[key]
    ok = (out.get("depth") in DEPTH_MAX_SEARCHES
          and all(isinstance(out.get(k), list) and out[k] for k in ("requirements", "searches")))
    return out if ok else None


FOLLOW_UP_PASSAGES_MAX = 10  # the previous run's kept passages offered to a follow-up


def short_answer(answer):
    """An answer's first section (pure): its text up to the next markdown heading, without the
    section's own heading; the whole answer when it has no heading."""
    lines, body = (answer or "").strip().splitlines(), []
    if lines and HEADING.match(lines[0]):
        lines = lines[1:]
    for line in lines:
        if HEADING.match(line):
            break
        body.append(line)
    return "\n".join(body).strip()


TURN_FILE = "turn.json"  # The compact record of an answered turn, in its run folder
THREAD_TURNS_MAX = 3  # earlier turns of the thread the planner sees
RELATED_PASSAGES_MAX = 20  # the related turn's cited passages offered as memory candidates


def answer_headings(answer):
    """The answer's section headings after the Short answer (pure)."""
    heads = [re.sub(r"^#{1,6}\s+", "", line).strip() for line in (answer or "").splitlines()
             if HEADING.match(line)]
    return [h for h in heads if h.lower() != "short answer"]


def retrieved_passages(sources, cited=()):
    """Every evidence passage of a run, from its result's sources (pure): id, source,
    title and text (the passage with any recovered continuation), the cited ones first. A later
    turn answered from this one's evidence (ANSWER_FROM_TURN) reads all of them, not only the
    cited ones."""
    out = []
    for src in sources or []:
        for e in src.get("excerpts") or []:
            for n, p in enumerate(e.get("passages") or []):
                if not p.get("text"):
                    continue
                text = p["text"]
                if n == 0 and e.get("continuation"):
                    text = f"{text}\n{e['continuation']}"
                out.append({"id": p.get("hit_id"), "source_id": src["source_id"],
                            "source_title": src.get("title"), "text": text})
    cited = set(cited)
    return ([p for p in out if p["id"] in cited]
            + [p for p in out if p["id"] not in cited])


def turn_record(question, standalone, answer, citations, run_dir, follow=None, sources=None):
    """Compact record of an answered turn, built from the answer (pure, no model call): the
    question, its standalone rewrite, the Short answer, the section headings and the cited
    passages (ids and texts, to offer again when a later turn builds on this one). `follow` is
    the run folder of the turn before it in the thread. "retrieved" holds every evidence
    passage of the run (see retrieved_passages)."""
    cited = [{"id": c["id"], "source_id": c["source_id"],
              "source_title": c.get("title"), "text": c["text"]}
             for c in citations or [] if c.get("kind") == "passage"]
    return {"question": question, "standalone": standalone,
            "short_answer": short_answer(answer), "headings": answer_headings(answer),
            "cited": cited, "retrieved": retrieved_passages(sources, [c["id"] for c in cited]),
            "run_dir": str(run_dir) if run_dir else None, "follow": follow}


def load_turn(folder):
    """The turn record in a run folder; for an older run without one, one built from its
    result.json (its passages stand in for cited ones). Raises ResearchError when the folder
    holds no completed result."""
    folder = Path(folder)
    try:
        record = json.loads((folder / TURN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = None
    try:
        result = json.loads((folder / RESULT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        if record is not None:
            return record
        raise ResearchError(f"no completed result to follow up in {folder}: {e}")
    if record is not None:
        if "retrieved" not in record:  # an older turn record: its result's evidence
            record["retrieved"] = retrieved_passages(
                result.get("sources"), [c["id"] for c in record.get("cited") or []])
        return record
    citations = result.get("citations")
    if citations is None:
        citations = [{"id": p.get("hit_id"), "kind": "passage", "source_id": src["source_id"],
                      "title": src.get("title"), "text": p["text"]}
                     for src in result.get("sources") or []
                     for e in src.get("excerpts") or [] for p in e.get("passages") or []
                     if p.get("text")][:FOLLOW_UP_PASSAGES_MAX]
    follow = ((result.get("details") or {}).get("follow_up") or {}).get("previous_run")
    return turn_record(result.get("question") or "", result.get("question") or "",
                       result.get("answer") or "", citations, folder, follow,
                       result.get("sources"))


def previous_exchange(run_dir):
    """The conversation a follow-up continues, from the run folder of the thread's latest
    answered turn: the last THREAD_TURNS_MAX turn records (oldest first, ids t1..tn), following
    each record's `follow` back. question, short_answer and passages describe the latest turn.
    Raises ResearchError when that folder holds no completed result."""
    turns, folder = [], run_dir
    while folder and len(turns) < THREAD_TURNS_MAX:
        try:
            turns.append(load_turn(folder))
        except ResearchError:
            if not turns:
                raise
            break
        folder = turns[-1].get("follow")
    turns.reverse()
    for n, t in enumerate(turns, 1):
        t["turn_id"] = f"t{n}"
    last = turns[-1]
    return {"run_dir": str(Path(run_dir)), "question": last["standalone"] or last["question"],
            "short_answer": last["short_answer"],
            "passages": [{"hit_id": c["id"], "source_id": c["source_id"],
                          "source_title": c["source_title"], "text": c["text"]}
                         for c in last["cited"]],
            "turns": turns}


def community_block(community):
    """The COMMUNITY RECORDS block of the planner's input (pure): each record's id (s1..,
    as the answer pass numbers them), claim type, claim and a context excerpt, without the
    member's name; None without records."""
    if not community:
        return None
    lines = []
    for n, s in enumerate(community, 1):
        claim = s["claim"]
        context = clean(claim.get("context"), PLANNER_RECORD_CONTEXT_CHARS)
        lines.append(f"[s{n}] ({claim.get('claim_type') or 'unclassified'}) "
                     f"{clean(claim.get('claim_text'), PLANNER_RECORD_CHARS)}"
                     + (f"\n  Context: {context}" if context else ""))
    return ("COMMUNITY RECORDS (what community members wrote; not evidence):\n"
            + "\n".join(lines))


def planner_prompt(question, previous=None, community=None, prior=None):
    """The planner's input (pure): the question, after the thread's earlier turns for a
    follow-up (each with its turn id, question, short answer and section headings), and then
    the community records found for it (see community_block). For a repeated
    question, the EARLIER ANSWER to it (short answer, headings, how many passages it cited)."""
    block = community_block(community)
    tail = f"\n\n{block}" if block else ""
    if prior and not previous:
        tail = (f"\n\nEARLIER ANSWER (this same question, answered before; its "
                f"{len(prior.get('cited') or [])} cited passages are already in the evidence):\n"
                f"Short answer: {prior.get('short_answer') or ''}"
                + (f"\nSections: {'; '.join(prior['headings'])}" if prior.get("headings") else "")
                + tail)
    if not previous:
        return f"USER QUESTION:\n{question}" + tail
    turns = previous.get("turns") or [{"turn_id": "t1", "question": previous["question"],
                                       "short_answer": previous["short_answer"], "headings": []}]
    lines = []
    for t in turns:
        lines.append(f"[{t['turn_id']}] Question: {t['question']}\n"
                     f"Short answer: {t['short_answer']}"
                     + (f"\nSections: {'; '.join(t['headings'])}" if t.get("headings") else "")
                     # What an answer_from_turn follow-up would answer from
                     + f"\nPassages retrieved: {len(t.get('retrieved') or t.get('cited') or [])}")
    return ("EARLIER TURNS (this conversation, oldest first):\n" + "\n\n".join(lines)
            + f"\n\nUSER QUESTION:\n{question}" + tail)


def related_turn(out, previous):
    """The earlier turn the question builds on, per the planner's related_turn (pure), or None.
    A plan without the field relates a follow-up to the latest turn."""
    if not previous:
        return None
    turns = previous.get("turns") or [{"turn_id": "t1", **previous, "headings": [],
                                       "cited": [{"id": p["hit_id"], "source_id": p["source_id"],
                                                  "source_title": p["source_title"],
                                                  "text": p["text"]}
                                                 for p in previous.get("passages") or []]}]
    if not isinstance(out, dict) or "related_turn" not in out:
        return turns[-1]
    wanted = out.get("related_turn")
    return next((t for t in turns if isinstance(wanted, str) and t["turn_id"] == wanted.strip()),
                None)


def standalone_question(question, out, previous=None):
    """The question research uses (pure): the planner's standalone rewrite when the question
    builds on an earlier turn, else the question itself (without earlier turns, or when
    related_turn is null, the planner's field is ignored)."""
    rewrite = out.get("standalone") if isinstance(out, dict) else None
    if (not previous or related_turn(out, previous) is None or not isinstance(rewrite, str)
            or not rewrite.strip()):
        return question
    return " ".join(rewrite.split())


def previous_candidates(previous, related=None, everything=False):
    """The related turn's cited passages as remembered primary passages (pure; see
    merge_memory_primary), at most RELATED_PASSAGES_MAX, in citation order. None without a
    related turn. (offered the previous answer's first FOLLOW_UP_PASSAGES_MAX passages.)
    `everything` (ANSWER_FROM_TURN): every passage the turn retrieved, cited first,
    uncapped (the evidence budget still applies in select)."""
    if related is None:
        return []
    passages = ((related.get("retrieved") or related.get("cited") or []) if everything
                else related.get("cited", [])[:RELATED_PASSAGES_MAX])
    return [{"unit_id": f"prev:{p['id']}", "score": 1.0, "matched": ["(earlier turn)"],
             "text": p["text"], "source_id": p["source_id"], "source_title": p["source_title"]}
            for p in passages]


def already_told(related, candidates, evidence):
    """The ALREADY TOLD THE USER block for the answer pass (pure), or None without a related
    turn: its question, short answer and headings, and the ids its cited passages carry in this
    run's evidence (when they made it in)."""
    if related is None:
        return None
    labeled = evidence_blocks(evidence)
    ids = [c["hit_id"] for c in candidates if c["hit_id"] in labeled
           and any(u.startswith("prev:") for u in c.get("memory_units") or [])]
    return (f"Question (the user's original text): {related['question']}\n"
            f"Short answer: {related['short_answer']}"
            + (f"\nSections: {'; '.join(related['headings'])}" if related.get("headings") else "")
            + (f"\nPassages it cited, as labeled in the evidence below: "
               f"{', '.join(f'[{i}]' for i in ids)}" if ids else ""))


def plan(run, question, community=None):
    """The planner (PLANNER_MODEL) lists the question's answer requirements, picks a research
    depth and writes distinct source-search queries, each naming the requirements it covers;
    Python cleans the plan and enforces the depth's search limit (see normalize_plan). Returns
    (depth, requirements, searches as {"query", "covers"}).

    the plan comes back as JSON text (PLANNER_TEXT_SYSTEM, see unwrap_plan); only an
    unreadable one is asked for again through --json-schema (planner-2)."""
    prompt = planner_prompt(question, run.previous, community, run.prior)
    # Streamed: a long question can need a plan that takes over STAGE_TIMEOUT to write.
    text = claude(run, "planner-1", PLANNER, PLANNER_TEXT_SYSTEM, prompt, stream=True)
    out = unwrap_plan(parse_json_object(str(text)))
    if out is None:
        run.log("planner_text_unreadable", reply=str(text)[:500])
        out = claude(run, "planner-2", PLANNER, PLANNER_SYSTEM, prompt, PLANNER_SCHEMA,
                     stream=True)
    run.save("planner-1.json", json.dumps(out, indent=2, ensure_ascii=False))
    run.standalone = standalone_question(question, out, run.previous)
    run.related = related_turn(out, run.previous)
    run.reuse = normalize_reuse(out.get("reuse"), run.related)
    if run.previous:
        run.log("related_turn", related_turn=(run.related or {}).get("turn_id"),
                offered=[t.get("turn_id") for t in run.previous.get("turns") or []])
    if run.standalone != question:
        run.log("standalone", question=question, standalone=run.standalone)
    question = run.standalone
    run.case_frame_raw = out.get("case_frame")
    run.requested_parts = normalize_requested_parts(out.get("requested_parts"))
    if run.reuse == ANSWER_FROM_TURN:  # At most one ask, for one missing premise
        run.asks = normalize_asks(out.get("asks"), question, ANSWER_FROM_TURN_ASKS, True)
        run.verifications = []
        run.log("reuse", mode=run.reuse, related_turn=run.related.get("turn_id"),
                passages=len(run.related.get("retrieved") or run.related.get("cited") or []),
                premise_asks=run.asks)
    else:
        run.asks = normalize_asks(out.get("asks"), question)
        run.verifications = normalize_verifications(out.get("verifications"), community,
                                                    run.asks)
    if community is not None:  # The planner picks the records the answer uses
        picked, by_planner = pick_community(out.get("community"), community, run.verifications)
        kept = {s["unit_id"] for s in picked}
        run.trace["memory"]["community_pick"] = {
            "pool": len(community), "picked": [s["unit_id"] for s in picked],
            "by_planner": by_planner}
        run.trace["memory"].setdefault("secondary_dropped", []).extend(
            {"unit_id": s["unit_id"], "score": s.get("score"), "key": s.get("key"),
             "reason": "not picked by the planner" if by_planner
                       else f"ranked below the top {MEMORY_SECONDARY_MAX}",
             "preview": preview(s["claim"].get("claim_text") or "")}
            for s in community if s["unit_id"] not in kept)
        run.community_pool = [s["unit_id"] for s in community]
        run.community = picked
    problems = validate_plan(out)
    if problems:
        run.log("planner_validation", problems=problems)
    depth, requirements, searches, notes = normalize_plan(out, question)
    if notes:
        run.log("planner_notes", **notes)
    if not searches:
        run.fail("planner returned no search queries")
    run.save("plan-1.json", json.dumps({"depth": depth, "requirements": requirements,
                                        "searches": searches, "asks": run.asks,
                                        "verifications": run.verifications},
                                       indent=2, ensure_ascii=False))
    return depth, requirements, searches


def parse_json_object(text):
    """The JSON object in a model's text reply (bare, or inside a ```json fence), or None."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        out = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None


def preview(text, limit=160):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


# The planner writes the verification question for a community record that attributes a
# statement to the corpus author (normalize_verifications); it is asked with the planner's asks, and its
# search string also runs as a source search (fallback path, follow-up round).
PLANNER_RECORD_CHARS = 400  # a community record's claim in the planner's input
PLANNER_RECORD_CONTEXT_CHARS = 200  # and its context excerpt


def search_terms(text, extra=(), limit=REPAIR_QUERY_WORDS):
    """The key terms of a premise or requirement as a short search string (pure): content words
    in order, stopwords and repeats dropped, plus `extra` terms, at most `limit` words."""
    words = []
    for w in re.findall(r"[\w'’-]+", str(text or "").lower()):
        w = w.strip("'’-")
        if w and w not in QUERY_STOPWORDS and not w.isdigit() and w not in words:
            words.append(w)
    for w in extra:
        if w not in words:
            words.append(w)
    return " ".join(words[:limit])


def cap_query(query, limit=REPAIR_QUERY_WORDS):
    return " ".join(str(query or "").split()[:limit])
