"""Writing the answer, coverage checks and repair searches.

Part of the research pipeline; research.py re-exports everything. See docs/architecture.md."""

import json
import time
from research_base import (
    ANSWER_FROM_TURN,
    COVERAGE,
    COVERAGE_SYSTEM,
    EVIDENCE_BUDGET,
    REASONER,
    REASONER_SYSTEM,
    REPAIR_MAX_SEARCHES,
    ReasonerText,
    ResearchError,
    claude,
    clean,
    parse_coverage,
    parse_decision,
)
from research_checks import (
    GAP_TERMS,
    repair_leads,
    requirement_line,
    ungrounded_quantities,
)
from research_plan import (
    cap_query,
    repeats_query,
    search_terms,
)
from research_search import (
    build_evidence,
    collapse_duplicates,
    fragment_start,
    gemini_task,
    hit_chars,
    hydrate,
    search,
    select,
    trimmed,
)
from research_reuse import (
    capture_primary,
    prior_block,
)


def user_text(question, standalone=None, previous=None, related=None):
    """What the user wrote (pure): the question and its standalone rewrite, plus, for a turn
    that builds on an earlier one, the thread's earlier questions. Quoted strings and numbers
    found here are the user's own, not claims to ground in the evidence."""
    texts = [question, standalone]
    if previous and related is not None:
        texts += [t.get("question") for t in previous.get("turns") or []]
    return "\n\n".join(dict.fromkeys(t for t in texts if t))


def forced_repair(requirements, coverage, answer, evidence, searches):
    """A targeted repair round Python requests when the reasoner answered anyway although a
    material exact detail is missing but retrievable: a quantity or component gap on a
    requirement that needs it, with a lead passage pointing at it or with amounts in the answer
    that the evidence does not state. [] otherwise. Each item's query is a short search string:
    the requirement's key terms plus the kind of detail missing (amounts, ingredients). The
    selector's gap note is the premise, never part of the query."""
    invented = ungrounded_quantities(answer, evidence)
    reqs = {r["id"]: r for r in requirements}
    request, seen = [], {q.lower() for q in searches}
    for lead in repair_leads(requirements, coverage):
        r = reqs[lead["requirement_id"]]
        if lead["gap"] not in ("quantity", "component"):
            continue
        material = r.get("exact") or r["kind"] in ("quantity", "procedure", "composition")
        if not material or not (lead["leads"] or invented):
            continue
        query = search_terms(r["text"], [GAP_TERMS[lead["gap"]]])
        if not query or query.lower() in seen or repeats_query(query, list(searches) + [
                x["search"] for x in request]):
            continue
        seen.add(query.lower())
        request.append({"requirement_id": r["id"],
                        "premise": clean(f"exact detail not in the evidence: {lead['missing'] or lead['gap']}"),
                        "search": query})
    return request[:REPAIR_MAX_SEARCHES]


COVERAGE_RANK = {"covered": 3, "partial": 2, "unassessed": 1, "missing": 0}


def final_coverage(coverage, repaired):
    """The run's final coverage per requirement (pure): the selector's round-1 coverage, downgraded
    where the repair round judged a premise serving the requirement partial or missing (the worst
    premise counts). Repair never upgrades, and a failed follow-up search judges nothing. A
    downgraded requirement cites no hits; the hits it cited become leads. Returns (coverage,
    downgrades [{requirement_id, from, to, source: "repair", premise}])."""
    if not repaired or repaired.get("error"):
        return [dict(c) for c in coverage], []
    verdict = {}
    for p in repaired.get("coverage") or []:
        if p.get("for") and p.get("status") in ("partial", "missing"):
            cur = verdict.get(p["for"])
            if cur is None or COVERAGE_RANK[p["status"]] < COVERAGE_RANK[cur["status"]]:
                verdict[p["for"]] = p
    final, downgrades = [], []
    for c in coverage:
        p = verdict.get(c["requirement_id"])
        if p is None or COVERAGE_RANK[p["status"]] >= COVERAGE_RANK.get(c["status"], 1):
            final.append(dict(c))
            continue
        final.append({"requirement_id": c["requirement_id"], "status": p["status"], "hit_ids": [],
                      "missing": p.get("missing") or "judged not covered by the follow-up search",
                      "gap": p.get("gap") or "other",
                      "leads": list(dict.fromkeys(c.get("leads", []) + c["hit_ids"])),
                      "downgraded_from": c["status"]})
        downgrades.append({"requirement_id": c["requirement_id"], "from": c["status"],
                           "to": p["status"], "source": "repair", "premise": p["requirement_id"]})
    return final, downgrades


def coverage_note(entry):
    if not entry:
        return "unassessed"
    return entry["status"] + (f"; missing: {entry['missing']}" if entry.get("missing") else "")


def requested_part_line(x):
    """One requested part as the reasoner reads it (pure)."""
    if x.get("per_component_of"):
        return f"each component of {x['per_component_of']}: {x['attribute']}"
    return f"{x['part']}: {x['attribute']}"


def reasoner_prompt(question, depth, evidence, requirements, coverage, repaired=None,
                    evidence_map=None, secondary=None, trimmed=False, requested_parts=(),
                    told=None, referenced=None, findings=None, earlier=None,
                    from_turn=False):
    """The reasoner's input (pure): the question, its answer requirements with the selector's
    coverage, the repair state, the evidence map (how the kept statements relate, see
    evidence_map), then the evidence. The first call (repaired=None) may request a repair round
    and is told which gaps targeted repair could resolve; the final call after it lists each
    premise searched and what the follow-up evidence covered, and must answer.

    ask path (findings is NotebookLM's reply): no requirements, the reply as a lead before
    the evidence, and the repair round is one follow-up NotebookLM ask with fact questions.

    from_turn (ANSWER_FROM_TURN): the evidence is what the related turn retrieved; the
    repair round is one fact question, only for a missing premise that could change the
    conclusion, and none once the planner already asked one."""
    cov = {c["requirement_id"]: c for c in coverage}
    needs = "\n".join(f"{requirement_line(r)} (coverage: {coverage_note(cov.get(r['id']))})"
                      for r in requirements)
    if from_turn and repaired is None:
        repair = ("EVIDENCE REPAIR: answer from the evidence below. It is what the earlier turn "
                  "retrieved (cited and uncited passages); no new search was run, because the "
                  "question is an inference from it. Request one follow-up NotebookLM ask only "
                  "when one specific premise the evidence does not settle could change the "
                  "conclusion; then give exactly one query, the fact question for that premise. "
                  "Never ask merely to be more certain."
                  + (" A premise was already asked (see the FACT QUESTION heading), so answer "
                     "now." if findings else ""))
    elif findings is not None and repaired is None:
        repair = ("EVIDENCE REPAIR: available. You may request one follow-up NotebookLM ask "
                  "instead of answering: its queries are specific fact questions, not already "
                  "among the FACT QUESTION headings.")
    elif findings is not None:
        asked = "\n".join(f"- {q}" for q in repaired.get("questions") or [])
        outcome = (f"The follow-up ask failed: {repaired['error']}" if repaired.get("error")
                   else f"{repaired['selected']} new passage(s) from it were added to the evidence.")
        repair = ("EVIDENCE REPAIR: done. A follow-up NotebookLM ask was sent"
                  + (f" with these fact questions:\n{asked}\n" if asked else ".\n")
                  + f"{outcome} No more asks are possible; answer now. A material premise that "
                    "is still unresolved gets one short neutral line, without describing the "
                    "research.")
    elif repaired is None:
        repair = ("EVIDENCE REPAIR: available. You may request one round of follow-up searches "
                  "instead of answering.")
        leads = repair_leads(requirements, coverage)
        if leads:
            repair += ("\nTargeted repair candidates (exact details the selector found missing; "
                       "search for them rather than supplying a value):\n" + "\n".join(
                           f"- {x['requirement_id']}: {x['gap']} missing"
                           + (f" ({x['missing']})" if x["missing"] else "")
                           + (f"; leads: {', '.join(x['leads'])}" if x["leads"] else "")
                           for x in leads))
    else:
        found = {c["requirement_id"]: c for c in repaired.get("coverage") or []}
        searched = "\n".join(
            f"{requirement_line(p)} (search: {p['search']}; coverage: "
            f"{coverage_note(found.get(p['id']))})" for p in repaired["premises"])
        outcome = (f"The follow-up search failed: {repaired['error']}" if repaired.get("error")
                   else f"{repaired['selected']} new passage(s) from it were added to the evidence.")
        repair = ("EVIDENCE REPAIR: done. Follow-up searches were run for these missing premises:\n"
                  f"{searched}\n{outcome} No more searches are possible; answer now, and state "
                  "any material requirement that is still unresolved.")
    emap = (f"EVIDENCE MAP (the selector's labels for each kept passage, checked against source "
            f"dates; verify them against the evidence):\n\n{evidence_map}\n\n" if evidence_map else "")
    if coverage and all(c["status"] == "unassessed" for c in coverage) and not evidence_map:
        emap = ("EVIDENCE SELECTION: none. The retrieved passages fit the evidence budget, so all "
                "of them are included unjudged, in retrieval order grouped by source. Judge "
                "relevance yourself and silently ignore what does not bear on the question.\n\n")
        if trimmed:
            emap = ("EVIDENCE SELECTION: none. The retrieved passages exceeded the evidence "
                    "budget, so the lowest-ranked ones were dropped; the rest are included "
                    "unjudged, in retrieval order grouped by source. Judge relevance yourself and "
                    "silently ignore what does not bear on the question.\n\n")
    parts = "\n".join(f"- {requested_part_line(x)}" for x in requested_parts or ())
    parts = (f"REQUESTED PARTS (answer every one):\n{parts}\n\n"
             if parts else "")
    told = (f"ALREADY TOLD THE USER (the earlier turn this question builds on; do not repeat "
            f"it):\n{told}\n\n" if told else "")
    if earlier:
        told += ("EARLIER ANSWER (a previous run's answer to this same question: a draft to "
                 "re-check against the evidence below, not evidence; your answer replaces it "
                 f"entirely):\n{earlier}\n\n")
    if referenced:
        told += ("REFERENCED RECIPES (sub-recipes that retrieved recipes name as ingredients, "
                 f"searched separately; the passages found for each):\n{referenced}\n\n")
    if findings is not None:
        emap = ("EVIDENCE SELECTION: exact source text grouped by fact question: each FACT "
                "QUESTION heading (a precise question asked of the sources for this user "
                "question) is followed by the passages cited for it; passages from research "
                "memory and the earlier turn follow under OTHER PASSAGES, and community material "
                "last. Judge relevance yourself and silently ignore what does not bear on the "
                "question.\n\n")
        if from_turn:
            emap = ("EVIDENCE SELECTION: the passages the earlier turn retrieved (the ones its "
                    "answer cited first, then the uncited ones), plus, under its FACT QUESTION "
                    "heading, any passage asked for one missing premise; community material "
                    "last. Judge relevance yourself and silently ignore what "
                    "does not bear on the question.\n\n")
        if findings or not from_turn:
            told += ("NotebookLM findings (lead only; verify against the passages; never cite "
                     "it as a source). Its short reply to each fact question, with its citation "
                     f"marks replaced by the ids of the passages they cite:\n"
                     f"{findings or '(none)'}\n\n")
    needs = ("ANSWER REQUIREMENTS (from the question, before retrieval; coverage is the evidence "
             f"selector's assessment, which you must verify):\n{needs}\n\n" if requirements else "")
    return (f"USER QUESTION:\n{question}\n\nRESEARCH DEPTH: {depth}\n\n"
            f"{needs}{parts}{repair}\n\n{emap}"
            f"{told}"
            f"SOURCE EVIDENCE:\n\n{evidence}"
            + (f"\n\nSECONDARY EVIDENCE (community material from research memory; not primary "
               f"evidence):\n\n{secondary}" if secondary else ""))


def reason(run, stage, question, depth, evidence, requirements, coverage, repaired=None,
           evidence_map=None, secondary=None, stop_when=None, requested_parts=(), told=None,
           referenced=None, findings=None):
    """One reasoner call (see reasoner_prompt) in the plain-text protocol (see
    ReasonerText): no schema, so no forced structured-output turn; only the answer text streams.

    On the first call (repaired=None), stop_when(parsed control lines) returning True ends the
    call before any answer text (DECISION: search, or a coverage follow-up). The second call
    must answer: its DECISION line is ignored. Returns the fields the pipeline reads, in the
    shape the structured reasoner had: decision, answer, research_request (from the DECISION
    queries), synthesis (from META; [] when META is missing or invalid), plus coverage (parsed
    COVERAGE entries), coverage_line, queries, meta_status, turns and stopped."""
    prompt = reasoner_prompt(question, depth, evidence, requirements, coverage, repaired,
                             evidence_map, secondary, trimmed=trimmed(run),
                             requested_parts=requested_parts, told=told, referenced=referenced,
                             findings=findings,
                             earlier=None if run.related else prior_block(run.prior),
                             from_turn=run.reuse == ANSWER_FROM_TURN)
    run.save(f"{stage}.input.txt", prompt)

    def on_answer(text, reset):
        if run.first_answer_seconds is None:
            run.first_answer_seconds = round(time.monotonic() - run.started, 1)
            run.log("answer_first_text", stage=stage, seconds=run.first_answer_seconds)
        run.reading(False)
        run.writing(True)
        run.emit("answer_delta", stage=stage, text=text, reset=reset)

    def on_control(reader):
        if repaired is not None or stop_when is None:
            return False
        return bool(stop_when(reader.result()))
    run.reading(True)
    try:
        parsed = claude(run, stage, REASONER[depth], REASONER_SYSTEM, prompt,
                        text_reader=ReasonerText(on_answer, on_control))
    finally:
        run.reading(False)  # a call that stopped to search, or failed, wrote no text
    if repaired is not None:
        parsed["decision"] = "answer"  # the second call must answer
    meta = parsed["meta"] or {}
    out = {"decision": parsed["decision"], "answer": parsed["answer"],
           "research_request": [{"requirement_id": "", "premise": q, "search": q}
                                for q in parsed["queries"]] if parsed["decision"] == "search" else [],
           "synthesis": meta.get("synthesis") if isinstance(meta.get("synthesis"), list) else [],
           **{k: parsed[k] for k in ("coverage", "coverage_line", "decision_line", "queries",
                                     "meta_status", "turns", "stopped")}}
    run.log("reasoner_protocol", stage=stage, coverage_line=parsed["coverage_line"],
            decision_line=parsed["decision_line"], meta_status=parsed["meta_status"],
            turns=parsed["turns"], stopped=parsed["stopped"])
    run.save(f"{stage}.json", json.dumps(out, indent=2, ensure_ascii=False))
    return out


def coverage_check(run, question, evidence, requested_parts, secondary=None):
    """Coverage pre-check, before the answer pass: COVERAGE_MODEL reads the evidence and
    writes only a COVERAGE line (one entry per requested part, or per component of a
    per-component part; "yes" only when a passage states that attribute) and a DECISION line
    with queries for the "no" entries. Returns {"coverage", "queries", "coverage_line",
    "decision_line"} (the shape coverage_followup reads), or None when the check failed or its
    reply could not be parsed; the pipeline then goes straight to the answer pass."""
    parts = "\n".join(f"- {requested_part_line(x)}" for x in requested_parts)
    prompt = (f"USER QUESTION:\n{question}\n\nREQUESTED PARTS:\n{parts}\n\n"
              f"SOURCE EVIDENCE:\n\n{evidence}"
              + (f"\n\nSECONDARY EVIDENCE (community material):\n\n{secondary}" if secondary else ""))
    run.save("coverage-1.input.txt", prompt)
    # Gemini Flash first; Haiku only when Gemini fails.
    def parse(t):
        line = next((x.strip() for x in str(t).splitlines() if x.strip().startswith("COVERAGE:")),
                    None)
        return (t, None) if parse_coverage(line) else (None, "unusable_output")
    text = gemini_task(run, "coverage-1", "coverage", f"{COVERAGE_SYSTEM}\n\n{prompt}", parse)
    if text is None:
        try:
            text = claude(run, "coverage-1", COVERAGE, COVERAGE_SYSTEM, prompt)
        except ResearchError as e:
            run.log("coverage_check_failed", error=str(e))
            return None
    lines = [x.strip() for x in str(text).splitlines()]
    cov_line = next((x for x in lines if x.startswith("COVERAGE:")), None)
    dec_line = next((x for x in lines if x.startswith("DECISION:")), None)
    coverage = parse_coverage(cov_line)
    if not coverage:
        run.log("coverage_check_failed", error="unparsable reply", reply=str(text)[:500])
        return None
    _, queries = parse_decision(dec_line)
    return {"coverage": coverage, "queries": queries, "coverage_line": cov_line,
            "decision_line": dec_line}


def second_call_needed(decision, request):
    """Whether the repair round and a final answer call run (pure): there are follow-up
    searches, or the first call (None after a coverage follow-up) stopped or asked to search
    without writing an answer. The latter also when every query it proposed was rejected
    as a repeat, so the run still ends with an answer."""
    if request:
        return True
    return bool(decision) and (decision["stopped"] or (
        decision["decision"] == "search" and not (decision.get("answer") or "").strip()))


def repair_request(run, decision, searches, requirements):
    """The follow-up searches a first reasoner call asked for: at most REPAIR_MAX_SEARCHES, each
    with a premise, a query not already searched, and the requirement it serves ("" when none
    or unknown). [] means the call answered: a "decision" of "answer" with an answer ignores any
    request it also filled."""
    if decision.get("decision") == "answer" and (decision.get("answer") or "").strip():
        if decision.get("research_request"):
            run.log("repair_request_dropped", reason="decision was answer",
                    count=len(decision["research_request"]))
        return []
    valid = {r["id"] for r in requirements}
    request, seen, earlier = [], {q.lower() for q in searches}, list(searches)
    for item in decision.get("research_request") or []:
        if not isinstance(item, dict):
            continue
        # The reasoner's proposed search, else the premise's key terms; a short search string.
        premise = clean(item.get("premise"))
        query = cap_query(clean(item.get("search"))) or search_terms(premise)
        rid = clean(item.get("requirement_id"))
        repeat = repeats_query(query, earlier) if query else None
        if repeat:  # a reworded repeat of an earlier query: the next proposed one instead
            run.log("repair_query_rejected", query=query, repeats=repeat)
            continue
        if premise and query and query.lower() not in seen:
            seen.add(query.lower())
            earlier.append(query)
            request.append({"requirement_id": rid if rid in valid else "", "premise": premise,
                            "search": query})
    dropped = len(decision.get("research_request") or []) - len(request)
    if dropped:
        run.log("repair_request_dropped", reason="empty or already searched", count=dropped)
    return request[:REPAIR_MAX_SEARCHES]


def repair(run, question, depth, request, candidates, selected, context_ids, titles):
    """The single repair round: search the requested premises, drop hits already known, complete
    and select only the new hits against the premises, and rebuild the evidence with any newly
    selected ones.

    Returns (evidence text or None when nothing new was selected, stats, sources, info). info
    has the premises as requirement-like entries (p1, p2, each "for" the requirement it serves)
    and their coverage by the follow-up evidence; picked is the list of newly selected hits. A
    NotebookLM failure here is not fatal: info["error"] is set and the evidence is unchanged."""
    premises = [{"id": f"p{i}", "kind": "premise", "for": r["requirement_id"],
                 "text": r["premise"], "search": r["search"]} for i, r in enumerate(request, 1)]
    info = {"premises": premises, "searches": [r["search"] for r in request], "raw_hits": 0,
            "candidates": 0, "selected": 0, "context_hits": 0, "coverage": [], "error": None}

    def uncovered(why):
        return [{"requirement_id": p["id"], "for": p["for"], "status": "missing", "hit_ids": [],
                 "missing": why} for p in premises]

    try:
        raw, fresh = search(run, info["searches"], round_n=2, known=candidates)
    except ResearchError as e:
        info.update(error=str(e), coverage=uncovered("follow-up search failed"))
        return None, None, None, info, []
    collapse_duplicates(run, fresh, titles, round_n=2, known=candidates)
    info.update(raw_hits=len(raw), candidates=len(fresh))
    prior = sum(hit_chars(h) for h in selected)  # round-1 evidence the new hits join
    if not fresh:
        info["coverage"] = uncovered("follow-up search found no new passages")
        return None, None, None, info, []
    if any(c["needs_continuation"] or fragment_start(c["text"]) for c in fresh):
        hydrate(run, fresh, titles, round_n=2, budget=EVIDENCE_BUDGET[depth],
                prior_chars=prior)
    capture_primary(run, raw, fresh, titles, 2)
    picked, picked_context, coverage = select(run, question, depth, fresh, titles, premises,
                                              round_n=2, follow_up=True, prior_chars=prior)
    info.update(selected=len(picked), context_hits=len(picked_context), coverage=coverage)
    if not picked:
        return None, None, None, info, []
    evidence, ev, sources = build_evidence(run, selected + picked, context_ids + picked_context,
                                           depth, titles, round_n=2)
    return evidence, ev, sources, info, picked


def stage_usage(usage):
    """Per Claude stage (pure): configured model, input (fresh + cache read + cache write) and
    output tokens (output includes thinking), wall seconds. Plan usage per run."""
    rows = []
    for u in usage:
        if u.get("provider") != "claude":
            continue
        t = u.get("usage") or {}
        rows.append({"stage": u["stage"], "model": u.get("model") or ",".join(u.get("models") or []),
                     "input": sum(t.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens",
                                                          "cache_creation_input_tokens")),
                     "output": t.get("output_tokens") or 0, "seconds": u.get("wall_seconds"),
                     **({"stopped_early": True} if u.get("stopped_early") else {}),
                     **({"timed_out": True} if u.get("timed_out") else {})})
    return rows


def tokens_by_model(usage):
    """{model: {"calls", "input", "output"}} summed over the run's Claude stages (pure)."""
    out = {}
    for row in stage_usage(usage):
        m = out.setdefault(row["model"], {"calls": 0, "input": 0, "output": 0})
        m["calls"] += 1
        m["input"] += row["input"]
        m["output"] += row["output"]
    return out
