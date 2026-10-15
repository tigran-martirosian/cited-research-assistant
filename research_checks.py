"""The plain-Python checks: evidence map, quotes, numbers and the citation list.

Part of the research pipeline; research.py re-exports everything. See docs/architecture.md."""

import re
import unicodedata
from research_base import (
    APPLIES,
    TREATMENTS,
    clean,
)


HEADING = re.compile(r"^#{1,6}\s+\S")


def requirement_line(r):
    """One requirement (or follow-up premise, tagged with the requirement it serves) as a line.
    A requirement whose answer needs exact details (amounts, components) says so."""
    tag = f"for {r['for']}" if r.get("for") else r["kind"]
    if r.get("exact"):
        tag += "; exact details needed"
    return f"- {r['id']} [{tag}] {r['text']}"


def squash(text):
    """Lowercase text with runs of whitespace and punctuation collapsed, for verbatim checks."""
    return " ".join(re.sub(r"[^\w%./-]+", " ", str(text or "").lower()).split())


PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)", re.I)


def ungrounded_percentages(answer, evidence):
    """Percentages the answer states that appear nowhere in the evidence (100% excepted): a
    diagnostic for invented ratios, shown in Research Details. The answer is never changed."""
    known = {m.group(1) for m in PERCENT.finditer(evidence)} | {"100"}
    return list(dict.fromkeys(m.group(0) for m in PERCENT.finditer(answer)
                              if m.group(1) not in known))


# ---- evidence map: how the kept statements relate, per requirement ---------------------------

DATE_NUMERIC = re.compile(r"(?<!\d)(19[4-9]\d|20[0-4]\d)(?:[-_./](0?[1-9]|1[0-2])"
                          r"(?:[-_./](0?[1-9]|[12]\d|3[01]))?)?(?!\d)")
DATE_WORDS = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+"
                        r"(?:(\d{1,2})(?:st|nd|rd|th)?,?\s+)?(19[4-9]\d|20[0-4]\d)\b", re.I)
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def source_date(title):
    """The date a source title carries, as a sortable "YYYY", "YYYY-MM" or "YYYY-MM-DD", else
    None. Only the title is used: a date is never guessed from the passage."""
    title = title or ""
    m = DATE_WORDS.search(title)
    if m:
        month = f"{MONTHS.index(m.group(1).lower()[:3]) + 1:02d}"
        return m.group(3) + f"-{month}" + (f"-{int(m.group(2)):02d}" if m.group(2) else "")
    m = DATE_NUMERIC.search(title)
    if not m:
        return None
    return m.group(1) + (f"-{int(m.group(2)):02d}" if m.group(2) else "") \
        + (f"-{int(m.group(3)):02d}" if m.group(3) else "")


# Readable source names (citations, the sources panel, the evidence SOURCE line).
# Compilations gather material from many dates; a heading or date inside the passage is added.
COMPILATIONS = {"Misc": "Miscellaneous writings", "Questions And Answers": "Q&A compilation",
                "Newsletters": "Newsletters", "Interviews": "Interviews",
                "Videos": "Video transcripts"}
# Corpus-specific: single-topic compilation titles of the sample corpus.
TOPICAL_COMPILATIONS = {"Travel Notes", "Vacation Notes"}
TITLE_QA = re.compile(r"^Q&A Of (.+)$")
TITLE_WORKSHOP = re.compile(r"^(?:.+? )?Workshop(?: \+ Q&A)? Of (.+?)(?: \(([^)]+)\))?$")
TITLE_COURSE = re.compile(r"^(?:.+? )?Crash Course Of (.+)$")
PASSAGE_HEADING = re.compile(r"^\s*(?:#{1,6}\s*(.+?)\s*#*|\*\*([^*]{3,80})\*\*)\s*$", re.M)
DAY_FIRST_DATE = re.compile(r"\b(\d{1,2}) (jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? "
                            r"((?:19|20)?\d\d)\b", re.I)
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December"]


def passage_label(text):
    """A heading (markdown heading or a bold line) or else a date found inside a compilation
    passage (pure), else None."""
    text = text or ""
    m = PASSAGE_HEADING.search(text)
    if m:
        heading = " ".join((m.group(1) or m.group(2)).replace("*", "").split()).strip(" :")
        if 3 <= len(heading) <= 80:
            return heading
    m = DATE_WORDS.search(text)
    if m:
        month = MONTH_NAMES[MONTHS.index(m.group(1).lower()[:3])]
        return f"{month} {int(m.group(2))}, {m.group(3)}" if m.group(2) else f"{month} {m.group(3)}"
    m = DAY_FIRST_DATE.search(text)
    if m:
        year = m.group(3) if len(m.group(3)) == 4 else f"20{m.group(3)}"
        return f"{MONTH_NAMES[MONTHS.index(m.group(2).lower()[:3])]} {int(m.group(1))}, {year}"
    return None


def readable_source(title, text=None):
    """A source title as people read it (pure): no ".md", "Q&A Of April 12, 2008" -> "Q&A, April 12,
    2008", "Benefits Workshop + Q&A Of March 9, 2021" -> "Workshop, March 9, 2021"; a
    compilation gets a readable name plus a heading or date found in `text` (its passage)."""
    if not title:
        return "(title unavailable)"
    base = re.sub(r"\.(md|txt)$", "", title.strip(), flags=re.I)
    m = TITLE_QA.match(base)
    if m:
        return f"Q&A, {m.group(1)}"
    m = TITLE_WORKSHOP.match(base)
    if m:
        kind = f" ({m.group(2).replace(' Of ', ' of ')})" if m.group(2) else ""
        return f"Workshop{kind}, {m.group(1)}"
    m = TITLE_COURSE.match(base)
    if m:
        return f"Crash course, {m.group(1)}"
    if base in COMPILATIONS or base in TOPICAL_COMPILATIONS:
        label = passage_label(text) if text else None
        name = COMPILATIONS.get(base, base)
        return f"{name} — {label}" if label else name
    return base


def date_order(a, b):
    """-1 when date a is before b, 1 when after, 0 when equal or not comparable at the shared
    precision, None when either is unknown."""
    if not a or not b:
        return None
    n = min(len(a), len(b))
    return (a[:n] > b[:n]) - (a[:n] < b[:n])


def statement_label(st):
    where = st["source"] + (f" ({st['date']})" if st["date"] and st["date"] not in st["source"] else "")
    scope = st["scope"] + (f": {st['applies_to']}" if st["applies_to"] else "")
    pred = f'"{st["predicate"]}"' if st["predicate"] else "(no predicate given)"
    if st["predicate"] and not st["predicate_verbatim"]:
        pred += " (not verbatim in the passage)"
    return f"{st['hit_id']} | {where} | {scope} | {pred}" + (" | context only" if st["use"] == "context" else "")


def evidence_map(requirements, coverage, selected, decisions, titles):
    """How the kept statements relate, per requirement (pure). Returns (map entries, text for the
    reasoner).

    Built only from the selector's claim structure and the source titles' dates; it adds no
    content. Relationships are checked where Python can check them: an "updates" link whose
    source is older than its target is not supported by the dates, and a "narrows" link from a
    general statement contradicts its own scope. Several general statements with different dates
    and no stated relationship are listed as such, because a later date alone does not make a
    statement an update. Kept hits of a follow-up search count for the requirement their premise
    serves."""
    kept = {h["hit_id"]: h for h in selected}
    parent = {c["requirement_id"]: c.get("for") for c in coverage if c.get("for")}
    cov = {c["requirement_id"]: c for c in coverage if not c.get("for")}
    premise_cov = [c for c in coverage if c.get("for")]

    def statement(i):
        d, h = decisions.get(i) or {}, kept[i]
        title = titles.get(h["source_id"]) or "(title unavailable)"
        return {"hit_id": i, "source": readable_source(title, h["text"]), "date": source_date(title),
                "role": d.get("role"),
                "scope": d.get("scope") or "unclear", "applies_to": d.get("applies_to") or "",
                "predicate": d.get("predicate") or "",
                "predicate_verbatim": bool(d.get("predicate_verbatim")),
                "use": d.get("use") or "answer", "relations": d.get("relations") or []}

    entries, assigned = [], set()
    for r in requirements:
        ids = [i for i in kept if any(c == r["id"] or parent.get(c) == r["id"]
                                      for c in (decisions.get(i) or {}).get("covers", []))]
        for c in [cov.get(r["id"])] + [p for p in premise_cov if p["for"] == r["id"]]:
            ids += [i for i in (c or {}).get("hit_ids", []) if i in kept and i not in ids]
        assigned.update(ids)
        statements = [statement(i) for i in ids]
        relations = []
        for st in statements:
            for rel in st["relations"]:
                target = statement(rel["hit_id"]) if rel["hit_id"] in kept else None
                if target is None:
                    continue
                check = "ok"
                if rel["type"] == "updates":
                    order = date_order(st["date"], target["date"])
                    check = ("older_than_target" if order == -1 else "ok" if order == 1
                             else "not_dated")
                elif rel["type"] == "narrows" and st["scope"] == "general":
                    check = "general_scope"
                relations.append({"from": st["hit_id"], "type": rel["type"], "to": rel["hit_id"],
                                  "check": check, "to_predicate": target["predicate"]})
        linked = {frozenset((x["from"], x["to"])) for x in relations}
        general = [st for st in statements if st["scope"] == "general" and st["use"] == "answer"]
        dated = sorted((st for st in general if st["date"]), key=lambda st: st["date"])
        unlinked = [(a["hit_id"], b["hit_id"]) for n, a in enumerate(dated) for b in dated[n + 1:]
                    if date_order(a["date"], b["date"]) and frozenset((a["hit_id"], b["hit_id"])) not in linked]
        predicates = {}
        for st in statements:
            if st["use"] == "answer" and st["predicate"]:
                predicates.setdefault(squash(st["predicate"]), (st["predicate"], []))[1].append(st["hit_id"])
        c = cov.get(r["id"]) or {}
        entries.append({
            "requirement_id": r["id"], "statements": statements, "relations": relations,
            "changed": sorted({x["to"] for x in relations if x["type"] == "updates" and x["check"] == "ok"}),
            "unlinked_dated": unlinked,
            "predicates": [{"predicate": p, "hit_ids": hs} for p, hs in predicates.values()],
            "gap": ({"kind": c["gap"], "missing": c.get("missing", ""), "leads": c.get("leads", [])}
                    if c.get("gap") else None)})
    other = [i for i in kept if i not in assigned]
    return entries, render_map(requirements, entries, [statement(i) for i in other])


def render_map(requirements, entries, other):
    """The evidence map as text for the reasoner (see evidence_map)."""
    reqs = {r["id"]: r for r in requirements}
    out = []
    for e in entries:
        lines = [requirement_line(reqs[e["requirement_id"]]).lstrip("- ")]
        sts = {st["hit_id"]: st for st in e["statements"]}
        if sts:
            lines.append("  Statements:")
            lines += [f"  - {statement_label(st)}" for st in sts.values()]
        else:
            lines.append("  Statements: none kept")
        rel_lines = []
        for x in e["relations"]:
            text = f"{x['from']} {x['type'].replace('_', ' ')} {x['to']}"
            if x["type"] == "qualifies":
                text += (f" only (the statement \"{x['to_predicate']}\"); it does not qualify any "
                         "other statement") if x["to_predicate"] else " only; it does not qualify any other statement"
            if x["check"] == "older_than_target":
                text += f": NOT supported by the dates ({x['from']} is older than {x['to']}); treat the relationship as unresolved"
            elif x["check"] == "not_dated":
                text += ": the dates do not confirm which is later; treat it as an update only if the passage says so"
            elif x["check"] == "general_scope":
                text += f": but {x['from']} is labeled general, so check its scope"
            rel_lines.append(f"  - {text}")
        if rel_lines:
            lines.append("  Relationships:")
            lines += rel_lines
        notes = []
        for old in e["changed"]:
            by = [x["from"] for x in e["relations"] if x["type"] == "updates" and x["to"] == old and x["check"] == "ok"]
            notes.append(f"{old} is changed by the later {', '.join(by)}: the change replaces only what it "
                         f"addresses; what it does not change still comes from {old}.")
        if e["unlinked_dated"]:
            pairs = ", ".join(f"{a} ({sts[a]['date']}) and {b} ({sts[b]['date']})" for a, b in e["unlinked_dated"])
            notes.append(f"General statements from different dates with no stated relationship: {pairs}. "
                         "A later date alone does not make one an update of the other.")
        for scope, label in (("condition", "Condition-specific"), ("stage", "Stage-specific")):
            hits = [f"{st['hit_id']} ({st['applies_to'] or 'unspecified'})" for st in sts.values() if st["scope"] == scope]
            if hits:
                notes.append(f"{label}: {', '.join(hits)}; applies only where the user's stated situation matches.")
        cases = [f"{st['hit_id']} ({st['applies_to'] or 'one case'})" for st in sts.values() if st["scope"] == "individual"]
        if cases:
            notes.append(f"Individual cases: {', '.join(cases)}; examples for that person or case, not general rules.")
        if len(e["predicates"]) > 1:
            notes.append("Different predicates, not interchangeable: "
                         + "; ".join(f"\"{p['predicate']}\" ({', '.join(p['hit_ids'])})" for p in e["predicates"]) + ".")
        conflicts = [f"{x['from']} and {x['to']}" for x in e["relations"] if x["type"] == "contradicts"]
        if conflicts:
            notes.append(f"Possible contradiction to resolve: {'; '.join(conflicts)}.")
        context = [st["hit_id"] for st in sts.values() if st["use"] == "context"]
        if context:
            notes.append(f"Context only (informs interpretation; need not appear in the answer): {', '.join(context)}.")
        if e["gap"]:
            g = e["gap"]
            notes.append(f"Gap ({g['kind']}): {g['missing'] or 'not specified'}"
                         + (f"; leads: {', '.join(g['leads'])}" if g["leads"] else "")
                         + ". Resolve it from the evidence or a targeted follow-up search; never supply a value.")
        if notes:
            lines.append("  Notes:")
            lines += [f"  - {n}" for n in notes]
        out.append("\n".join(lines))
    if other:
        out.append("Other kept passages (no requirement named):\n"
                   + "\n".join(f"  - {statement_label(st)}" for st in other))
    return "\n\n".join(out)


def repair_leads(requirements, coverage):
    """Requirements with a named gap that targeted repair could resolve: a missing quantity or
    component with a lead passage, or on a requirement that needs exact details."""
    reqs = {r["id"]: r for r in requirements}
    leads = []
    for c in coverage:
        r = reqs.get(c["requirement_id"])
        if r is None or not c.get("gap") or c["gap"] not in ("quantity", "component", "referent", "chronology"):
            continue
        if c.get("leads") or r.get("exact") or r["kind"] == "quantity":
            leads.append({"requirement_id": r["id"], "gap": c["gap"], "missing": c.get("missing", ""),
                          "leads": c.get("leads", [])})
    return leads


def check_synthesis(out, entries):
    """Normalize the reasoner's synthesis (how it combined the evidence) and check it against the
    evidence map. Returns (items, issues). Issues are diagnostics for Research Details; the answer
    is never changed."""
    statements = {st["hit_id"]: st for e in entries for st in e["statements"]}
    qualifies = {(x["from"], x["to"]) for e in entries for x in e["relations"] if x["type"] == "qualifies"}
    changed = {old: [x["from"] for x in e["relations"] if x["type"] == "updates" and x["to"] == old and x["check"] == "ok"]
               for e in entries for old in e["changed"]}
    items, issues = [], []
    for item in out.get("synthesis") or []:
        if not isinstance(item, dict) or item.get("treatment") not in TREATMENTS:
            continue
        ids = [i for i in dict.fromkeys(item.get("hit_ids") or []) if i in statements]
        if not ids:
            continue
        target = clean(item.get("qualifies"))
        items.append({"hit_ids": ids, "treatment": item["treatment"],
                      "applies_to_user": item.get("applies_to_user") if item.get("applies_to_user") in APPLIES else "unknown",
                      "qualifies": target if target in statements else ""})
    treated = {i: it["treatment"] for it in items for i in it["hit_ids"]}
    for it in items:
        for i in it["hit_ids"]:
            st = statements[i]
            if it["treatment"] == "exception":
                if not it["qualifies"]:
                    issues.append({"issue": "exception_without_target", "hit_id": i})
                elif qualifies and any(src == i for src, _ in qualifies) and (i, it["qualifies"]) not in qualifies:
                    issues.append({"issue": "exception_target_differs", "hit_id": i,
                                   "applied_to": it["qualifies"],
                                   "labeled": sorted(t for src, t in qualifies if src == i)})
            if it["treatment"] == "base" and st["scope"] == "individual":
                issues.append({"issue": "individual_case_used_as_base", "hit_id": i})
            if it["treatment"] == "base" and st["scope"] in ("condition", "stage") and it["applies_to_user"] != "yes":
                issues.append({"issue": "specific_guidance_used_as_general_base", "hit_id": i})
            if it["treatment"] == "base" and i in changed and all(
                    treated.get(u) in (None, "not_used", "context_only") for u in changed[i]):
                issues.append({"issue": "earlier_version_used_without_its_update", "hit_id": i,
                               "updated_by": changed[i]})
    return items, issues


THRESHOLD_PHRASES = re.compile(
    r"\b(?:only (?:in|when \w+ in) excess|in excess|excessive amounts?|excess amounts?|normal amounts?|"
    r"moderate amounts?|in moderation|safe (?:amounts?|levels?|quantities)|reasonable amounts?)\b", re.I)
NUMBER_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
                "seven": "7", "eight": "8", "nine": "9", "ten": "10", "twelve": "12", "half": "1/2",
                "a half": "1/2", "a quarter": "1/4", "a third": "1/3"}
QUANTITY = re.compile(
    r"\b(\d+(?:[.,/]\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|twelve|a half|half|"
    r"a quarter|a third)\s*(?:-\s*|of an?\s+|an?\s+)?"
    r"(cups?|tablespoons?|tbsps?|teaspoons?|tsps?|ounces?|oz|grams?|g|ml|milliliters?|millilitres?|"
    r"liters?|litres?|quarts?|pints?|pounds?|lbs?|glass(?:es)?|handfuls?|spoonfuls?|parts?)\b", re.I)
MECHANISM_VERBS = {"strip": r"strip(?:s|ped|ping)?\b", "leach": r"leach(?:es|ed|ing)?\b",
                   "deplete": r"deplet(?:e|es|ed|ing)\b", "drain": r"drain(?:s|ed|ing)?\b",
                   "rob": r"rob(?:s|bed|bing)?\b", "extract": r"extract(?:s|ed|ing)?\b",
                   "remove": r"remov(?:e|es|ed|ing)\b", "pull": r"pull(?:s|ed|ing)?\b",
                   "bind": r"(?:bind(?:s|ing)?|bound)\b", "draw": r"(?:draw(?:s|ing|n)?|drew) out\b"}


def threshold_phrases(answer, evidence):
    """Threshold wording ("only in excess", "normal amounts", ...) in the answer that the evidence
    never uses: a diagnostic for a manufactured safe/unsafe boundary."""
    source = squash(evidence)
    return list(dict.fromkeys(m.group(0).lower() for m in THRESHOLD_PHRASES.finditer(answer)
                              if squash(m.group(0)) not in source))


# Temperatures and durations are checked like amounts. °F, "degrees" and "degrees
# Fahrenheit" are one unit; a bare "degrees" counts as Fahrenheit (the sources' unit).
TEMPERATURE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:°|º|˚|degrees?\b|deg\b)\s*"
                         r"(f\b|c\b|fahrenheit|celsius|centigrade)?"
                         r"|(?<![\w.])(\d+(?:\.\d+)?)\s?([FC])\b", re.I)
# Recipe shorthand in the sources: "1 T of sugar to 1 t of salt" (case matters).
SPOON_ABBREVIATION = re.compile(r"(?<![\w.])(\d+(?:[./]\d+)?)\s?(T|t)\b(?=\.?\s+(?:of\b|[a-z]))")
DURATION = re.compile(
    r"\b(\d+(?:[.,/]\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|twelve|a half|half)"
    r"\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?)\b", re.I)
# An answer number labeled as a conversion ("93°F (about 34°C)", "converted", "equivalent")
# restates a sourced number in another unit; it is not an unverified number.
CONVERSION_LABEL = re.compile(r"conver\w*|equivalent|equals|≈|~|\bin (?:metric|celsius|"
                              r"fahrenheit|grams|ml)\b|\bi\.e\.", re.I)


def number_key(n):
    n = NUMBER_WORDS.get(n.lower(), n.replace(",", "."))
    try:
        return n if "/" in n else f"{float(n):g}"
    except ValueError:
        return n


def quantity_keys(text):
    """{(number, unit): (matched text, start)} for the amounts, temperatures and durations."""
    keys = {}
    for m in QUANTITY.finditer(text):
        unit = m.group(2).lower().rstrip("s").replace("glasse", "glass")
        unit = {"tbsp": "tablespoon", "tsp": "teaspoon", "oz": "ounce", "lb": "pound", "g": "gram",
                "millilitre": "ml", "milliliter": "ml", "litre": "liter"}.get(unit, unit)
        keys.setdefault((number_key(m.group(1)), unit), (m.group(0), m.start()))
    for m in SPOON_ABBREVIATION.finditer(text):
        unit = "tablespoon" if m.group(2) == "T" else "teaspoon"
        keys.setdefault((number_key(m.group(1)), unit), (m.group(0), m.start()))
    for m in TEMPERATURE.finditer(text):
        n, scale = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        unit = "degC" if (scale or "").lower()[:1] == "c" else "degF"
        keys.setdefault((number_key(n), unit), (m.group(0).strip(), m.start()))
    for m in DURATION.finditer(text):
        unit = m.group(2).lower().rstrip("s")
        unit = {"sec": "second", "min": "minute", "hr": "hour"}.get(unit, unit)
        keys.setdefault((number_key(m.group(1)), unit), (m.group(0), m.start()))
    return keys


def labeled_conversion(answer, start):
    """Whether the number at `start` is labeled as a conversion: a conversion word just before
    it, or it opens a parenthesis right after another number ("93°F (about 34°C)")."""
    before = answer[max(0, start - 30):start]
    return bool(CONVERSION_LABEL.search(before) or re.search(
        r"\d[^\d()]{0,12}\(\s*(?:about|approx\w*|roughly|around)?\s*$", before, re.I))


def ungrounded_quantities(answer, evidence):
    """Numbers with a unit in the answer (amounts such as "2 cups" or "half a glass",
    temperatures, durations) that the evidence never states, with number words and unit
    spellings normalized: a diagnostic for invented numbers ("unverified numbers" in Research
    Details). A number the answer labels as a conversion is exempt."""
    known = quantity_keys(check_text(evidence))
    return [text for key, (text, start) in quantity_keys(answer).items()
            if key not in known and not labeled_conversion(answer, start)]


QUOTED = re.compile(r'"([^"\n]*)"|“([^”\n]*)”')
# Pipeline labels and page markers that the evidence text interleaves with source text.
EVIDENCE_MARKERS = re.compile(r"^\s*(?:PAGE \d+|CONTINUATION:|PRECEDING:|CONTEXT:|={3,})\s*$",
                              re.M)
# A degree sign that the book scans turned into "0" ("above 105 0 Fahrenheit").
OCR_DEGREE = re.compile(r"(\d) [0o] (?=fahrenheit\b|f\b)", re.I)


def check_text(evidence):
    """Evidence as the grounding checks read it: pipeline markers removed, OCR degrees fixed."""
    return OCR_DEGREE.sub(r"\1° ", EVIDENCE_MARKERS.sub(" ", evidence))
QUOTE_MIN_WORDS = 4
QUOTE_CHARS = str.maketrans({"'": None, "‘": None, "’": None, "‛": None})


def grounding_norm(text):
    """Text for verbatim quote checks: lowercase, apostrophes dropped, quote marks,
    punctuation, markdown and runs of whitespace collapsed to single spaces."""
    text = unicodedata.normalize("NFKC", str(text or ""))  # "½" -> "1⁄2", like "1/2"
    return " ".join(re.sub(r"[^\w%]+", " ", text.lower().translate(QUOTE_CHARS)).split())


def quote_segments(quote):
    """The checkable pieces of one quotation: split at ellipses and [editorial insertions],
    pieces of at least QUOTE_MIN_WORDS words."""
    parts = re.split(r"\.\.\.|…|\[[^\]]*\]", quote)
    return [p.strip() for p in parts if len(grounding_norm(p).split()) >= QUOTE_MIN_WORDS]


def ungrounded_quotes(answer, evidence):
    """Grounding check: quoted strings in the answer (in double quotes, or a blockquote
    line without quote marks, its trailing attribution removed) of at least QUOTE_MIN_WORDS
    words that do not appear verbatim in the evidence after normalizing whitespace, quote marks
    and punctuation. Each miss is a grounding failure. It never changes or blocks the answer."""
    text = check_text(answer.replace("*", "").replace("_", " "))  # an OCR "105 0 F" quoted as is
    source = f" {grounding_norm(check_text(evidence))} "
    quotes = [m.group(1) or m.group(2) for m in QUOTED.finditer(text)]
    for line in text.splitlines():
        body = line.strip()
        if body.startswith(">") and '"' not in body and "“" not in body:
            body = re.sub(r"\s*(?:\([^)]*\)|[—–]\s*[^—–]*)\s*$", "", body.lstrip("> "))
            if body:
                quotes.append(body)
    misses = []
    for q in quotes:
        for seg in quote_segments(q):
            words = grounding_norm(seg).split()
            # The first or last word may be adapted to the sentence ("[It'll →] will just stink").
            tries = [words] + ([words[1:], words[:-1], words[1:-1]]
                               if len(words) > QUOTE_MIN_WORDS + 1 else [])
            if (not any(f" {' '.join(w)} " in source for w in tries if len(w) >= QUOTE_MIN_WORDS)
                    and seg not in misses):
                misses.append(seg)
    return misses


# Citations: the answer cites evidence ids in brackets, "[h15]", "[s2]", "[h3][h7]" or
# "[h3, h7]"; the UI numbers them in order of first appearance.
CITATION = re.compile(r"\[((?:[hs]\d+)(?:\s*[,;]\s*[hs]\d+)*)\]")
BLOCK_LABEL = re.compile(r"^(?:PASSAGE|PRECEDING \(exact source text immediately before|SECONDARY) "
                         r"\[([hs]\d+)\]", re.M)


def cited_ids(text):
    """Every id the text cites, in order of first appearance (pure)."""
    ids = [i.strip() for m in CITATION.finditer(text or "") for i in re.split(r"[,;]", m.group(1))]
    return list(dict.fromkeys(ids))


def evidence_blocks(*texts):
    """{id: the text of the block that labels it} for evidence or secondary text (pure): a
    CONTINUATION, PRECEDING or CONTEXT belongs to the passages of its block."""
    blocks = {}
    for text in texts:
        for block in (text or "").split("\n\n=====\n\n"):
            for i in BLOCK_LABEL.findall(block):
                blocks.setdefault(i, block)
    return blocks


def answer_body(answer):
    """The answer after its first section (the Short answer), where citations are required."""
    lines = (answer or "").strip().splitlines()
    for n, line in enumerate(lines[1:], 1):
        if HEADING.match(line):
            return "\n".join(lines[n:])
    return "" if lines and HEADING.match(lines[0]) else answer or ""


def citation_checks(answer, evidence, secondary=None):
    """Citation grounding (pure; never changes the answer): cited ids that label no
    evidence block ("unknown_ids"); quotations whose words are in the evidence but not in any
    block they cite ("misattributed_quotes", with the ids whose blocks do contain them); body
    quotations with no citation in their sentence
    ("uncited_quotes"); and whether the Short answer carries citations."""
    blocks = evidence_blocks(evidence, secondary)
    norm = {i: f" {grounding_norm(check_text(b))} " for i, b in blocks.items()}
    text = check_text((answer or "").replace("*", "").replace("_", " "))
    body_start = len(text) - len(answer_body(text))
    unknown = [i for i in cited_ids(answer) if i not in blocks]
    misattributed, uncited = [], []
    quotes = list(QUOTED.finditer(text))
    for n, m in enumerate(quotes):
        quote = m.group(1) or m.group(2)
        segments = quote_segments(quote)
        if not segments:
            continue
        # A quotation's citations follow it within its sentence (or right after the sentence
        # ends): those before the next quotation, else the sentence's ("A" and "B" [h3]).
        line_end = text.find("\n", m.end())
        tail = text[m.end():line_end if line_end != -1 else len(text)]
        stop = re.search(r"[.!?](?=\s|$)", tail)
        if stop:
            after = re.match(r"\s*(?:\[[^\]\n]*\]\s*)*", tail[stop.end():]).group(0)
            tail = tail[:stop.end()] + after
        nxt = quotes[n + 1].start() - m.end() if n + 1 < len(quotes) else len(tail)
        cited = cited_ids(tail[:nxt]) or cited_ids(tail)
        words = [f" {grounding_norm(s)} " for s in segments]

        def contains(i):
            return all(w in norm.get(i, "") for w in words)
        if not cited:
            if m.start() >= body_start:
                uncited.append(quote)
            continue
        known = [i for i in cited if i in blocks]
        if known and not any(contains(i) for i in known):
            found = [i for i in blocks if contains(i)]
            if found:  # a quote found nowhere is already a grounding failure
                misattributed.append({"quote": quote, "cited": cited, "found_in": found})
    return {"unknown_ids": unknown, "misattributed_quotes": misattributed,
            "uncited_quotes": uncited,
            "short_answer_cited": bool(CITATION.search(text[:body_start]))}


def build_citations(answer, sources, secondary=None):
    """The answer's citations for display (pure), numbered in order of first appearance: each
    with its id, kind ("passage" or "community"), readable name, date and excerpt. Ids that
    label no evidence are left out (citation_checks flags them)."""
    by_hit = {}
    for src in sources or []:
        for e in src.get("excerpts") or []:
            for p in e.get("passages") or []:
                by_hit[p["hit_id"]] = {
                    "kind": "passage", "source_id": src["source_id"], "title": src.get("title"),
                    "name": e.get("label") or readable_source(src.get("title")),
                    "date": source_date(src.get("title")), "text": p["text"],
                    "preceding": p.get("preceding"), "continuation": e.get("continuation"),
                    "context": e.get("context")}
    for i, block in evidence_blocks(secondary).items():
        origin = re.search(r"^SECONDARY SOURCE \([^)]*\): (.*)$", block, re.M)
        claim = re.search(r"^SECONDARY CLAIM:\n(.*?)(?=^(?:RECORD|PLATFORMS|EARLIER VERIFICATION|VERIFICATION|"
                          r"CITED PRIMARY|SECONDARY WORDING)\b|\Z)", block, re.M | re.S)
        wording = re.search(r"^SECONDARY WORDING \(excerpt\):\n(.*)", block, re.M | re.S)
        by_hit[i] = {"kind": "community", "source_id": None, "title": None,
                     "name": "Community — " + (origin.group(1).strip() if origin else "record"),
                     "date": None, "text": (claim.group(1).strip() if claim else block),
                     "preceding": None, "continuation": None,
                     "context": wording.group(1).strip() if wording else None}
    out = []
    for i in cited_ids(answer):
        if i in by_hit:
            out.append({"n": len(out) + 1, "id": i, **by_hit[i]})
    return out


def unsourced_mechanism_verbs(answer, evidence):
    """Mechanism verbs the answer uses that no evidence passage uses (for example "strips" where
    the source says "pulls"): a diagnostic for normalized or strengthened predicates."""
    return [verb for verb, pattern in MECHANISM_VERBS.items()
            if re.search(r"\b" + pattern, answer, re.I) and not re.search(r"\b" + pattern, evidence, re.I)]


REPAIR_QUERY_WORDS = 12  # a follow-up NotebookLM query is a short search string
QUERY_STOPWORDS = frozenset("""
a an the any some or and but with without of for to in on at by from into about as is are was were
be been being it its this that these those there their them they he his she her you your i me my we
our what which who whom how when where why whether if does do did done should would could can may
might must will shall each every all both either neither much many more most other such only own
same so than too very just also well give show tell list full complete exact exactly please need
needed need's said says say saying author author's instructor created made make recommended
recommend recommends according per not no one ones missing given stated specified unknown
unclear evidence detail details
""".split())
GAP_TERMS = {"quantity": "amounts", "component": "ingredients"}
