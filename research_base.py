"""Settings, constants, the Run object and the subprocess calls to claude and NotebookLM.

Part of the research pipeline; research.py re-exports everything. See docs/architecture.md."""

import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
import settings


ROOT = Path(__file__).resolve().parent
PROMPTS_DIR = ROOT / "prompts"  # stage system prompts, loaded below
# The NotebookLM notebook that holds the source library (CRA_NOTEBOOK_ID); live runs need it.
NOTEBOOK = settings.env("CRA_NOTEBOOK_ID")

# Model names are passed to `claude --model`: an alias ("haiku", "opus") or a full model id.
FAST = (settings.env("CRA_FAST_MODEL", "haiku"), "low")
# Model mix: every call shares the Claude subscription's usage limit, so each stage uses the
# smallest model that held quality on the evals. The planner and both answer depths use Opus,
# chosen after trying Sonnet on a private library.
PLANNER_MODEL = settings.env("CRA_PLANNER_MODEL", "opus")
COVERAGE_MODEL = settings.env("CRA_COVERAGE_MODEL", "haiku")  # the requested-parts coverage pre-check (see coverage_check)
ANSWER_MODEL = settings.env("CRA_ANSWER_MODEL", "opus")  # normal and deep depth
QUICK_ANSWER_MODEL = settings.env("CRA_QUICK_ANSWER_MODEL", "opus")  # quick ("direct") depth
PLANNER = (PLANNER_MODEL, "medium")
SELECTOR = FAST
COVERAGE = (COVERAGE_MODEL, None)
# Reasoner effort by research depth: deep questions get more thinking.
REASONER = {"direct": (QUICK_ANSWER_MODEL, "medium"), "normal": (ANSWER_MODEL, "medium"),
            "deep": (ANSWER_MODEL, "high")}
# Cap on the answer pass's extended thinking (MAX_THINKING_TOKENS for its claude -p calls).
# Thinking stays on; uncapped it ran to ~4k tokens before the first answer character. The
# planner and coverage check already did the structuring, so a small budget is enough.
ANSWER_THINKING_BUDGET = 1024
# No stage waits longer than this on a failing dependency. Non-streaming Claude stages
# (planner, coverage check) are killed after it; a streaming answer pass after this long without
# any stream event (a stall; a live stream sends thinking and text deltas continuously).
STAGE_TIMEOUT = 30
# Output ceiling for the selector. Haiku writes a short analysis (~500-650 tokens for ~26
# candidates) before its structured-output call; a ceiling below that stops the first request at
# max_tokens and makes the CLI send a second request that re-reads the whole prompt. Keep headroom
# for deep runs with ~48 candidates; each kept hit also carries its claim structure (predicate,
# scope, relations), which roughly doubles the output of a large selection.
SELECTOR_MAX_OUTPUT_TOKENS = "8192"

CLAUDE = settings.env("CRA_CLAUDE_CMD") or shutil.which("claude") or "claude"
NOTEBOOKLM = settings.env_command("CRA_NOTEBOOKLM_CMD", [
    shutil.which("uv") or "uv", "run", "--no-project", "--quiet", "--with", "notebooklm-py",
    "notebooklm"])
# Claude stages run outside the project so CLAUDE.md is not auto-loaded; the reasoning rules
# each stage needs are in its own system prompt in prompts/.
STAGE_CWD = tempfile.gettempdir()
ENV = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}  # use the subscription login
# Seconds; hard limit for one NotebookLM call (no automatic retry), so no
# stage waits longer than that on a failing NotebookLM; searches take ~3-7s.
NOTEBOOKLM_TIMEOUT = 30
# Total searches per depth (component, vocabulary and community searches come on top of
# the planner prompt's literal/qualifier maximums of 2 / 4 / 6).
DEPTH_MAX_SEARCHES = {"direct": 5, "normal": 8, "deep": 12}
SEARCH_TYPES = ["literal", "qualifier", "component", "vocabulary", "community"]
TYPE_MAX_SEARCHES = {"component": 6, "vocabulary": 4}  # per question (4 with formula aliases)
# A follow-up query whose normalized terms overlap an earlier query's this much is a repeat.
QUERY_OVERLAP_MAX = 0.7
# Concurrent NotebookLM calls (searches, fulltext fetches); Claude calls stay serial. The
# search cap, so a planned round of searches runs in one wave.
WORKERS = max(DEPTH_MAX_SEARCHES.values())
MAX_SEARCHES = max(DEPTH_MAX_SEARCHES.values())
SEARCH_LIMIT = 8  # passages per search
# Top hits kept per NotebookLM search: a candidate is kept when some search ranked it
# within this many; the rest never reach continuation or the evidence. Tuned on a private
# library with tools/trim_sim.py; it equals SEARCH_LIMIT.
PER_QUERY_KEEP = 8
# Soft upper evidence-size budgets (chars, after context expansion). A budget is a maximum, never
# a minimum or a desired size, and never a truncation limit: when evidence runs far past it, the
# context windows of the lowest-priority context hits shrink first; no selected passage is ever
# dropped. Without the runtime selector the budget also caps the candidates: over it,
# they are trimmed deterministically (see trim_candidates).
# Tuned offline with tools/trim_sim.py on a private library, as the lowest budgets that keep
# the required eval facts in the evidence.
EVIDENCE_BUDGET_NORMAL = 43_000
EVIDENCE_BUDGET_DEEP = 57_000
EVIDENCE_BUDGET_DIRECT = 20_000  # the quick depth
EVIDENCE_BUDGET = {"direct": EVIDENCE_BUDGET_DIRECT, "normal": EVIDENCE_BUDGET_NORMAL,
                   "deep": EVIDENCE_BUDGET_DEEP}
FAR_OVER_BUDGET = 1.25  # shrink context only when evidence exceeds the budget by this factor
CONTEXT_WINDOW = (600, 1000)  # original text kept before / after a context hit
REDUCED_WINDOW = (250, 400)  # the same, for context hits shrunk to stay near the budget
ALIGN_SLACK = 300  # how far a window edge may move outward to reach a line/sentence boundary
QA_SLACK = 1200  # how far a window may reach to complete a clipped question/answer pair
MERGE_GAP = 200  # windows of one source closer than this are merged into one block
# Forward continuation of a search hit whose chunk stops before its answer: the immediate
# answer runs to the next speaker question or section boundary; past CONTINUATION_SOFT answer
# chars it stops at the next line end, and CONTINUATION_MAX is a last-resort cap.
CONTINUATION_SOFT = 2500
CONTINUATION_MAX = 6000
CONTINUATION_MAX_FETCHES = 4  # fulltexts fetched (not cached) for continuation per round
# Selector bypass: when every candidate (with its continuation) fits the depth's
# evidence budget, the reasoner gets them all, unjudged, and the selector does not run.
BYPASS_HIT_OVERHEAD = 150  # chars per hit for its PASSAGE/SOURCE/provenance header lines
# The runtime selector is switched off. Candidates over the budget are trimmed instead (see
# trim_candidates); the selector code stays intact behind this flag.
RUNTIME_SELECTOR_ENABLED = False
# Backward continuation: a chunk that starts mid-list gets the source text before it,
# back to its recipe/section heading, at most this many chars.
BACKWARD_MAX = 1500
# Runtime Gemini selector: one attempt is capped, and a network/timeout failure opens a
# process-wide circuit breaker so later attempts go straight to the Haiku fallback.
GEMINI_SELECTOR_TIMEOUT_SECONDS = 30
GEMINI_COOLDOWN_SECONDS = 600
# Research memory (research_memory.py): primary passages earlier runs retrieved, and community
# (secondary) claims. It supplements NotebookLM and never replaces a search. None: the memory
# module's default ($CRA_MEMORY_DB or data/research-memory.db); CRA_MEMORY=off disables it.
MEMORY_DB = None
MEMORY_PRIMARY_MAX = 4  # remembered primary passages added as candidates per run
MEMORY_CITED_MAX = 6  # Passages earlier answers cited for matching questions, added too
MEMORY_SECONDARY_MAX = 5  # top community claims from the memory lookup, shown to the reasoner
MEMORY_COMMUNITY_MAX = 3  # community claims per community-facet search key; all of them are shown
# Corpus identity recorded in memory's run metadata; only the disabled
# established-requirement reuse reads it. Reuse uses corpus_identity() (CORPUS_EPOCH).
CORPUS_VERSION = os.environ.get("CRA_CORPUS_VERSION") or f"{NOTEBOOK}:1"
RESULT_FILE = "result.json"  # the completed result, saved in the run folder for exact reuse
# Related-question reuse (established requirements: skipped searches, reused selector
# judgments and coverage). Off: fuzzy requirement matching must never suppress retrieval, and a
# selector judgment depends on the question and the whole candidate set. Code and data are kept.
LEGACY_RELATED_REUSE_ENABLED = False
# ---- reuse -------------------------------------------------------------------------------
# Exact reuse serves a completed result only for the same identity: normalized question, answer-
# affecting options, corpus identity and pipeline policy. The retrieval cache serves a stored
# NotebookLM response only for the identical request on the same corpus identity. Index entries
# point into run history (logs/<run>/result.json) and research memory (primary units).
REUSE_DIR = settings.DATA_DIR / "reuse"  # results/<key>.json, retrieval/<key>.json
# A stored result is never served as the answer (the pipeline changes between runs and
# the answer would not show it). The index still points at the latest run of each question, and
# that run's answer and cited passages feed the new run as a draft to re-check (prior_answer).
EXACT_REUSE_SERVE = False
# Bump after changing the notebook's sources: every exact and retrieval entry then misses.
CORPUS_EPOCH = os.environ.get("CRA_CORPUS_EPOCH", "").strip() or "0"
# No local source manifest exists, so corpus identity is "weak": entries older than this miss.
REUSE_MAX_AGE_HOURS_WEAK_CORPUS = float(os.environ.get("CRA_REUSE_MAX_AGE_HOURS") or 168)
# Bump for pipeline behavior that the prompt templates, schemas and models do not capture; a
# new value invalidates cached results, retrieval entries and ledger entries.
PIPELINE_POLICY_VERSION = "22"

# The app version shown in the UI and recorded on each run: the one line of VERSION at the repo
# root, which the frontend build also reads. Bump it for each release. PIPELINE_POLICY_VERSION
# above is internal (cache and ledger invalidation) and is not shown.
APP_VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip()


def code_commit():
    """The git short commit of the code this process loaded, or "unknown"."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# Read once at import, so it names the code the running app started with (the web app
# compares it with the commit its frontend was built from; Research Details shows both).
CODE_COMMIT = code_commit()


def code_files_digest():
    """{relative path: sha256} of the backend's code and prompt files as they are on disk now
   . Prompts are read once at import, so an edit takes effect only after a restart."""
    out = {}
    files = [*PROMPTS_DIR.glob("*.txt"), *ROOT.glob("*.py"), *(ROOT / "server").glob("*.py")]
    for p in sorted(files):
        try:
            out[p.relative_to(ROOT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            pass
    return out


LOADED_CODE = code_files_digest()  # What this process started with


def code_changed_since_start():
    """The code and prompt files that differ on disk from what this process loaded:
    committed or not, the running app does not use them until it is restarted."""
    now = code_files_digest()
    return sorted(k for k in LOADED_CODE.keys() | now.keys() if LOADED_CODE.get(k) != now.get(k))
RETRIEVAL_PARSE_VERSION = "1"  # bump when search() starts reading different response fields
# Primary memory recorded before discoveries carried a corpus identity came from this notebook,
# before epochs existed: it counts as epoch "0".
LEGACY_CORPUS = {"notebooks": [NOTEBOOK], "epoch": "0",
                 "manifest": None}
SECONDARY_CLAIM_CHARS = 600
# A record's method is often past its first few hundred characters, so the wording shown to
# the answer model is long enough to include its temperatures and timings.
SECONDARY_WORDING_CHARS = 2400
CACHE_DIR = settings.CACHE_DIR / "fulltext"  # <source_id>.txt: NotebookLM fulltext, keyed by source id
TITLES_FILE = settings.CACHE_DIR / "source-titles.json"  # source id -> title
TICK = 5  # seconds between wait-timer updates
POLL = 0.25  # seconds between child-process checks, so Ctrl+C is handled promptly
STREAM_FLUSH = 0.1  # seconds: streamed answer text is passed on at most this often
# Exit codes of a child killed by Ctrl+C (Windows STATUS_CONTROL_C_EXIT, POSIX SIGINT).
CTRL_C_EXIT = (0xC000013A, -2)
CANCELLED = "cancelled"
STOPPED = "stopped"  # a streamed call ended early on purpose (stream_child)

PLANNER_SYSTEM = (PROMPTS_DIR / "planner.txt").read_text(encoding="utf-8")

# Answer requirements: what the question itself asks the answer to cover, planned before any
# search (a simple question has one; a compound one has one per thing it asks). Every search
# names the requirements it covers; the selector reports coverage per requirement and the
# reasoner receives both, so a requirement the evidence leaves open is visible, not silent.
REQUIREMENT_KINDS = ["claim", "purpose", "procedure", "composition", "quantity", "applicability",
                     "chronology", "comparison"]
MAX_REQUIREMENTS = 8
ASKS_MAX = 8  # The planner's fact questions for NotebookLM (the prompt asks for 3-8)
VERIFY_MAX = 2  # The planner's verification questions for community attributions
# How a follow-up is researched. "answer_from_turn": the question is an
# inference from what the related turn already retrieved, so its passages (cited and uncited)
# go straight to the answer pass, with at most ANSWER_FROM_TURN_ASKS ask for one missing premise;
# "research": the normal ask path.
REUSE_MODES = ["research", "answer_from_turn"]
ANSWER_FROM_TURN = "answer_from_turn"
ANSWER_FROM_TURN_ASKS = 1
PLANNER_COMMUNITY_POOL = 15  # community records shown to the planner, which picks the used ones
COMMUNITY_PICK_MAX = 5  # records the planner may pick for the answer (verified ones always kept)

PLANNER_SCHEMA = {
    "type": "object",
    "properties": {
        # The earlier turn (t1..t3 of EARLIER TURNS) the question builds on, or null.
        "related_turn": {"type": ["string", "null"]},
        # The question rewritten to stand alone when it builds on an earlier turn;
        # otherwise the question exactly as written. Research uses it (see plan()).
        "standalone": {"type": "string"},
        # Answer a follow-up from the related turn's evidence, or research it anew.
        "reuse": {"type": "string", "enum": REUSE_MODES},
        "requirements": {"type": "array", "minItems": 1, "maxItems": MAX_REQUIREMENTS, "items": {
            "type": "object",
            "properties": {"id": {"type": "string"},
                           "kind": {"type": "string", "enum": REQUIREMENT_KINDS},
                           "text": {"type": "string"},
                           "exact": {"type": "boolean"}},
            "required": ["id", "kind", "text", "exact"]}},
        "depth": {"type": "string", "enum": list(DEPTH_MAX_SEARCHES)},
        "searches": {"type": "array", "minItems": 1, "maxItems": MAX_SEARCHES, "items": {
            "type": "object",
            "properties": {"query": {"type": "string"},
                           "covers": {"type": "array", "items": {"type": "string"}},
                           "type": {"type": "string", "enum": SEARCH_TYPES}},
            "required": ["query", "covers", "type"]}},
        # Precise fact questions for NotebookLM, the main retrieval (the searches above
        # are the fallback's). Empty (or one missing premise) with reuse answer_from_turn.
        "asks": {"type": "array", "maxItems": ASKS_MAX, "items": {"type": "string"}},
        # Self-contained questions (and a source-search string) that check what a
        # COMMUNITY RECORD attributes to the corpus author; asked with the asks, searched in the fallback.
        "verifications": {"type": "array", "maxItems": VERIFY_MAX, "items": {
            "type": "object",
            "properties": {"record": {"type": "string"}, "question": {"type": "string"},
                           "search": {"type": "string"}},
            "required": ["record", "question", "search"]}},
        # The COMMUNITY RECORDS (s1..) the answer uses; the others are left out.
        "community": {"type": "array", "maxItems": COMMUNITY_PICK_MAX, "items": {"type": "string"}},
        # Parts the user explicitly asks about individually (the reasoner's COVERAGE
        # line has one entry per part; a "no" drives the coverage follow-up). Empty otherwise.
        "requested_parts": {"type": "array", "maxItems": 8, "items": {
            "type": "object",
            "properties": {"part": {"type": "string"}, "per_component_of": {"type": "string"},
                           "attribute": {"type": "string"}},
            "required": ["part", "per_component_of", "attribute"]}},
        # Last, so it is generated after all search planning; used only for the research-need
        # signature (research_need.py), never for retrieval.
        "case_frame": {"type": "object", "properties": {
            "subject": {"type": "string"},
            "qualifiers": {"type": "array", "items": {"type": "string"}},
            "processing_action": {"type": "string"},
            "purpose": {"type": "string", "enum": ["source_statement", "practical_applicability",
                                                   "procedure", "mechanism", "comparison", "other"]},
            "context": {"type": "string"}},
            "required": ["subject", "qualifiers", "processing_action", "purpose", "context"]},
    },
    "required": ["related_turn", "standalone", "reuse", "requirements", "depth", "searches", "asks",
                 "verifications", "community", "requested_parts", "case_frame"],
}
# The planner writes its plan as plain JSON text against this schema (one model turn),
# not through the CLI's --json-schema tool, which costs a second turn; Sonnet also nested the first array
# ({"requirements": {"requirements": [...]}}), the CLI rejected it and the whole plan was
# generated again (+4-10s in 6 of 12 runs). Such nesting is unwrapped in Python instead; an
# unreadable plan falls back to one --json-schema call.
PLANNER_TEXT_SYSTEM = (
    PLANNER_SYSTEM + "\n\n<json_schema>\nWrite the plan as one JSON object and nothing else: no "
    "prose and no code fence. It must validate against this JSON Schema. Keep the property order "
    "related_turn, standalone, reuse, requirements, depth, searches, asks, verifications, community, "
    "requested_parts, case_frame, "
    "each "
    "directly at the "
    "top level "
    "of the object:\n" + json.dumps(PLANNER_SCHEMA) + "\n</json_schema>")

SELECTOR_SYSTEM = (PROMPTS_DIR / "selector.txt").read_text(encoding="utf-8")

# Evidence roles the selector assigns to every candidate (shown in Research Details):
# CORE is needed to establish or materially qualify an answer requirement; CONTRAST is an
# opposite condition or direction that materially changes interpretation; SUPPORT is needed to
# understand a CORE passage; DROP is related but unnecessary. DROP hits never reach the reasoner.
# "covers" names the requirements a kept hit serves; "coverage" rates every requirement.
SELECTOR_ROLES = ["CORE", "CONTRAST", "SUPPORT", "DROP"]
COVERAGE_STATUSES = ["covered", "partial", "missing"]
# Claim structure of every kept hit, so the relationships between statements survive to the
# reasoner instead of being flattened into one list of passages:
#   predicate  the source's own verb phrase for what the passage claims (kept verbatim, because
#              "requires", "creates demand for", "causes deficiency" and "pulls out" differ);
#   scope      who or when it applies to: everyone (general), a condition, a stage, one person or
#              case (individual), or unclear; applies_to names the condition/stage/case;
#   relations  how it relates to another kept hit (see RELATION_TYPES);
#   use        "answer" when the answer needs the passage itself, "context" when it only informs
#              how another passage is read and need not appear in the answer.
SCOPES = ["general", "condition", "stage", "individual", "unclear"]
# restates: same proposition, same scope. updates: a later statement that changes the same
# proposition (only with dates or an explicit correction). adds_to: adds a component or dimension.
# narrows: a condition/stage/case-specific version of it. qualifies: an exception or limit to that
# one statement only. contradicts: incompatible claim about the same proposition under comparable
# conditions. compatible: a different mechanism or predicate that can hold alongside it.
# context_for: needed only to interpret it.
RELATION_TYPES = ["restates", "updates", "adds_to", "narrows", "qualifies", "contradicts",
                  "compatible", "context_for"]
USES = ["answer", "context"]
# What a partial or missing requirement lacks. lead_hit_ids name kept or candidate hits that point
# at the missing detail (for example a component mentioned without its amount): such a gap is a
# candidate for targeted repair, never for an invented value.
GAP_KINDS = ["none", "quantity", "component", "condition", "chronology", "referent", "mechanism",
             "other"]
SELECTOR_SCHEMA = {
    "type": "object",
    "properties": {
        "decisions": {"type": "array", "items": {
            "type": "object",
            "properties": {"hit_id": {"type": "string"},
                           "role": {"type": "string", "enum": SELECTOR_ROLES},
                           "covers": {"type": "array", "items": {"type": "string"}},
                           "reason": {"type": "string"}},
            "required": ["hit_id", "role", "covers", "reason"]}},
        # One entry per kept hit only, so dropped hits cost no extra output.
        "claims": {"type": "array", "items": {
            "type": "object",
            "properties": {"hit_id": {"type": "string"},
                           "predicate": {"type": "string"},
                           "scope": {"type": "string", "enum": SCOPES},
                           "applies_to": {"type": "string"},
                           # "type:hit_id", e.g. "qualifies:h3" (flat strings keep the
                           # schema simple enough for the fast selector model)
                           "relations": {"type": "array", "items": {"type": "string"}},
                           "use": {"type": "string", "enum": USES}},
            "required": ["hit_id", "predicate", "scope", "applies_to", "relations", "use"]}},
        "coverage": {"type": "array", "items": {
            "type": "object",
            "properties": {"requirement_id": {"type": "string"},
                           "status": {"type": "string", "enum": COVERAGE_STATUSES},
                           "hit_ids": {"type": "array", "items": {"type": "string"}},
                           "missing": {"type": "string"},
                           "gap": {"type": "string", "enum": GAP_KINDS},
                           "lead_hit_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["requirement_id", "status", "hit_ids", "missing", "gap",
                         "lead_hit_ids"]}},
        "selected_hit_ids": {"type": "array", "items": {"type": "string"}},
        "context_hit_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["decisions", "claims", "coverage", "selected_hit_ids", "context_hit_ids"],
}

REASONER_SYSTEM = (PROMPTS_DIR / "reasoner.txt").read_text(encoding="utf-8")
# The requested-parts coverage pre-check (COVERAGE_MODEL) before the answer pass.
COVERAGE_SYSTEM = (PROMPTS_DIR / "coverage.txt").read_text(encoding="utf-8")
# The ask-ledger match (COVERAGE_MODEL): planned fact questions against earlier ones.
LEDGER_SYSTEM = (PROMPTS_DIR / "ledger.txt").read_text(encoding="utf-8")

# The reasoner states how it combined the evidence before writing the answer: each item names
# kept hits, how the answer treats them, whether they apply to the user, and for an exception the
# one statement it qualifies. Python checks this against the evidence map (see check_synthesis).
TREATMENTS = ["base", "update", "addition", "condition", "stage", "individual_example",
              "mechanism", "exception", "contrast", "conflict", "context_only", "not_used"]
APPLIES = ["yes", "no", "partly", "unknown"]
SYNTHESIS_SCHEMA = {"type": "array", "items": {
    "type": "object",
    "properties": {"hit_ids": {"type": "array", "items": {"type": "string"}},
                   "treatment": {"type": "string", "enum": TREATMENTS},
                   "applies_to_user": {"type": "string", "enum": APPLIES},
                   "qualifies": {"type": "string"}},
    "required": ["hit_ids", "treatment", "applies_to_user", "qualifies"]}}

# Answer first. A short decision field, then (first call only) the follow-up request,
# then the answer, then the synthesis bookkeeping, so the streamed answer starts right after the
# decision instead of after the synthesis.
REASONER_SCHEMA = {
    "type": "object",
    "properties": {"decision": {"type": "string", "enum": ["answer"]},
                   "answer": {"type": "string"}, "synthesis": SYNTHESIS_SCHEMA},
    "required": ["decision", "answer", "synthesis"],
}

# Evidence repair: the first reasoner call may, instead of answering, ask for one round of
# follow-up searches for missing premises. Then only the new hits go through continuation,
# selection and context, and the reasoner answers from the augmented evidence (no further repair).
REPAIR_MAX_SEARCHES = 4  # follow-up searches per repair round
REPAIRABLE_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["answer", "search"]},
        "research_request": {
            "type": "array", "maxItems": REPAIR_MAX_SEARCHES,
            "items": {"type": "object",
                      "properties": {"requirement_id": {"type": "string"},
                                     "premise": {"type": "string"},
                                     "search": {"type": "string"}},
                      "required": ["requirement_id", "premise", "search"]},
        },
        "answer": {"type": "string"},
        "synthesis": SYNTHESIS_SCHEMA,
    },
    "required": ["decision", "answer", "synthesis"],
}


class ResearchError(Exception):
    """The research failed. run_dir holds its logs (None when it failed before they existed).

    provider ("claude", "notebooklm" or None) is the service whose call failed, and kind how:
    "auth" (sign-in missing, expired or rejected: the connection needs reauthentication),
    "network" (unreachable, timed out, rate-limited or overloaded), "provider" (any other
    failure of that service), or None when no provider was involved."""

    def __init__(self, message, run_dir=None, provider=None, kind=None):
        super().__init__(message)
        self.run_dir = run_dir
        self.provider = provider
        self.kind = kind


# Failure classification for provider calls. Only unmistakable sign-in failures count as "auth";
# network trouble, rate limits, overload and model errors never do, so a flaky connection does
# not send the user to sign in again.
AUTH_FAILURE = re.compile(
    r"\b(?:not (?:logged|signed) in|log ?in again|please (?:run )?/login|run /login|sign in again|"
    r"reauthenticat\w*|re-authenticat\w*|authentication (?:expired|failed|required|error)|"
    r"auth_error|authentication_error|unauthenticated|unauthori[sz]ed|invalid (?:api key|token|"
    r"credentials?|grant)|oauth token (?:has )?(?:expired|revoked)|token (?:has )?(?:expired|been "
    r"revoked)|credentials? (?:expired|revoked|invalid|missing)|login (?:expired|required)|"
    r"storage file not found|no (?:saved |stored )?credentials|no active session|"
    r"(?:please|must|need to) (?:sign|log) ?in|sign-?in (?:is )?required|401\b)", re.I)
NETWORK_FAILURE = re.compile(
    r"\b(?:network|connection (?:error|refused|reset|timed out)|timed? ?out|timeout|getaddrinfo|"
    r"name resolution|dns|econn\w+|enotfound|etimedout|temporarily unavailable|unavailable|"
    r"overloaded|rate.?limit\w*|429|5\d\d|resource.?exhausted|deadline.?exceeded|quota)\b", re.I)


def notebooklm_auth_status(returncode, stdout, stderr=""):
    """Read `notebooklm auth check --test --json`; return (status, account email, detail).

    status is "connected"; "signed_out" (no saved session); "auth_failed" (a saved session the
    service rejects or that has expired); or "error" (the check could not tell, for example the
    network is down). Used by the pipeline's preflight and by the Connections status check."""
    try:
        out = json.loads(stdout)
    except (TypeError, ValueError):
        out = None
    out = out if isinstance(out, dict) else {}
    account = out.get("account") if isinstance(out.get("account"), dict) else {}
    email = account.get("email")
    if returncode == 0 and out.get("status") == "ok":
        return "connected", email, None
    checks = out.get("checks") if isinstance(out.get("checks"), dict) else {}
    details = out.get("details") if isinstance(out.get("details"), dict) else {}
    error = clean(details.get("error") or out.get("message") or (stderr or stdout or "")[-300:], 300)
    if checks.get("storage_exists") is False:
        return "signed_out", email, "Not signed in to NotebookLM."
    kind = classify_failure(error)
    if kind == "network":
        return "error", email, f"NotebookLM could not be reached: {error}"
    if kind == "auth" or checks.get("token_fetch") is False or False in checks.values():
        return "auth_failed", email, error or "The NotebookLM sign-in is no longer valid."
    return "error", email, error or "The NotebookLM status check failed."


# ---- preflight -----------------------------------------------------------------------
# One command logs in for the pipeline, the web app and the terminal, with the same package.
NOTEBOOKLM_LOGIN_COMMAND = settings.env(
    "CRA_NOTEBOOKLM_LOGIN_CMD",
    'uvx --from "notebooklm-py[browser]" notebooklm login --browser chrome')
PREFLIGHT_CACHE_SECONDS = 60  # a successful preflight is reused for this long
PREFLIGHT_TIMEOUT = 8  # hard cap per check; the NotebookLM token fetch normally takes ~2s
_PREFLIGHT = {"at": None, "result": None}


def preflight_check(cmd, timeout=PREFLIGHT_TIMEOUT):
    """(returncode, stdout, stderr) of one quick status command; returncode None on a timeout
    or a missing executable (stderr says which)."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=timeout, env=ENV, cwd=STAGE_CWD)
        return out.returncode, out.stdout, out.stderr
    except subprocess.TimeoutExpired:
        return None, "", f"timed out after {timeout}s"
    except OSError as e:
        return None, "", str(e)


def preflight_result(notebooklm_out, claude_out):
    """The preflight verdict (pure) from the NotebookLM `auth check --test --json` and the
    `claude --version` outputs ((returncode, stdout, stderr) each): {"ok", "message",
    "provider", "kind", "notebooklm", "claude"}. A failure message says what to run."""
    state, email, detail = notebooklm_auth_status(*notebooklm_out)
    rc, out, err = claude_out
    claude_ok = rc == 0
    result = {"ok": False, "provider": None, "kind": None, "message": None,
              "notebooklm": {"state": state, "account": email, "detail": detail},
              "claude": {"ok": claude_ok, "version": out.strip() if claude_ok else None,
                         "detail": None if claude_ok else (err or out).strip()[-300:]}}
    if state in ("signed_out", "auth_failed"):
        what = "NotebookLM is not logged in" if state == "signed_out" else "NotebookLM login expired"
        result.update(provider="notebooklm", kind="auth",
                      message=f"{what} — run: {NOTEBOOKLM_LOGIN_COMMAND}")
    elif state != "connected":
        result.update(provider="notebooklm", kind=classify_failure(detail) if detail else "provider",
                      message=f"NotebookLM login check failed: {detail or 'unknown error'}")
    elif not claude_ok:
        result.update(provider="claude", kind="provider",
                      message=f"The claude CLI is not callable ({result['claude']['detail']}) — "
                              "install Claude Code or fix PATH, then run: claude /login")
    else:
        result["ok"] = True
    return result


def preflight(force=False, now=None, checker=preflight_check):
    """Preflight before planning: a NotebookLM token fetch and `claude --version` (no model
    call), run concurrently. A success is cached for PREFLIGHT_CACHE_SECONDS; a failure is
    never cached, so a fresh login takes effect on the next question."""
    if not NOTEBOOK:
        detail = "CRA_NOTEBOOK_ID is not set"
        return {"ok": False, "provider": "notebooklm", "kind": "provider", "cached": False,
                "message": f"{detail} — set it to your NotebookLM notebook id (see .env.example)",
                "notebooklm": {"state": "error", "account": None, "detail": detail},
                "claude": {"ok": False, "version": None, "detail": "not checked"}}
    now = time.monotonic() if now is None else now
    cached = _PREFLIGHT["result"]
    if (not force and cached and cached["ok"]
            and now - _PREFLIGHT["at"] <= PREFLIGHT_CACHE_SECONDS):
        return {**cached, "cached": True}
    with ThreadPoolExecutor(max_workers=2) as pool:
        nlm = pool.submit(checker, NOTEBOOKLM + ["auth", "check", "--test", "--json"])
        cli = pool.submit(checker, [CLAUDE, "--version"])
        result = preflight_result(nlm.result(), cli.result())
    _PREFLIGHT.update(at=now, result=result)
    return {**result, "cached": False}


def classify_failure(text):
    """"auth", "network" or "provider" for a provider's error text (see AUTH_FAILURE)."""
    text = str(text or "")
    if NETWORK_FAILURE.search(text) and not re.search(r"\b(?:401|unauthenticated|not (?:logged|signed) in)\b", text, re.I):
        return "network"
    if AUTH_FAILURE.search(text):
        return "auth"
    return "provider"


class ResearchCancelled(Exception):
    def __init__(self, run_dir=None):
        super().__init__("Research cancelled.")
        self.run_dir = run_dir


class Run:
    """State of one question's research: its log directory, stage timings, Claude usage, the
    fulltexts loaded so far, running children and cancellation.

    Progress goes to on_event(dict). Event types: stage_start / stage_end / stage_skip (stage
    keys auth, plan, search, continuation, select, context, reason, repair; Adds check,
    the coverage check and its follow-up retrieval, and write, from the answer's first text to
    completion; Adds read, from an answer call's start to its first text), plan (depth,
    searches, requirements, standalone),
    waiting / waiting_end (NotebookLM wait timer), answer_delta (the reasoner's answer text as it
    streams: stage, text, reset), answer.
    """

    def __init__(self, question, on_event=None, cancel=None, fresh=False, previous=None):
        self.question = question
        # Follow-up: the previous exchange (see previous_exchange), or None; and the
        # question as research uses it (the planner's standalone rewrite of a follow-up).
        self.previous = previous
        self.standalone = question
        # The earlier turn the planner says this question builds on (see related_turn)
        self.related = None
        # The planner's reuse decision, "research" or ANSWER_FROM_TURN (normalize_reuse)
        self.reuse = "research"
        # The latest earlier answer to this same question, re-checked by this run (see
        # prior_answer), or None
        self.prior = None
        self.on_event = on_event
        self.cancel = cancel or threading.Event()
        # Fresh run: no exact reuse and no retrieval cache reads (entries are still written).
        self.fresh = fresh
        # Primary units the retrieval cache created in this run, which capture_primary still
        # counts as new.
        self.cache_units = set()
        self.dir = None
        self.usage = []  # one entry per Claude stage, for the run summary
        self.times = []  # (stage label, seconds, chars or None), measured by Python wall clock
        self.output_wait = 0.0  # seconds spent reporting progress between stages
        # Fulltexts loaded during this run, shared by continuation recovery and context: source id
        # -> content, source ids whose fetch failed (not retried), and locate()'s per-source data.
        self.sources = {"texts": {}, "failed": set(), "aux": {}}
        # Children running now, so a cancel seen by one thread can kill those started by workers.
        self.live = set()
        self.live_lock = threading.Lock()
        # Evidence trace for Research Details: raw hits (with their merge fate), the candidate
        # objects themselves, and one selector decision per candidate, across both rounds.
        self.trace = {"raw": [], "candidates": [], "selector": [],
                      "memory": {"status": "not_used", "primary": [], "secondary": [],
                                 "written": {"units_new": 0, "units_seen": 0, "discoveries": 0,
                                             "selections": 0, "relationships": 0, "derived": 0},
                                 "reuse": {"exact_result": False, "previous_run": None,
                                           "requirements": [], "primary": [],
                                           "searches_skipped": [], "searches_fresh": [],
                                           "selector_reused": [], "selector_fresh": []},
                                 "errors": []},
                      # Where each NotebookLM search response came from (fresh call or the
                      # exact-request cache), across both rounds.
                      "retrieval": {"queries": 0, "from_cache": 0, "fresh": 0,
                                    "passages_from_cache": 0, "passages_fresh": 0,
                                    "detail": []},
                      # Research-need classification and the shadow reuse gate (see
                      # need_shadow): recorded, never acted on.
                      "reuse_decision": {"memory_lookup": None, "need": None, "gate": None,
                                         "stages": None, "versions": None},
                      # Per selector round, "bypassed", "trimmed" (with the
                      # dropped hit ids) or "run" with candidate chars vs the evidence budget;
                      # per Gemini selector attempt, the breaker state.
                      "selector_mode": [], "gemini_breaker": [],
                      # The NotebookLM ask path (see ask_research); None before it runs
                      "ask": None}
        # Selector decisions (with claim structure) of every kept hit, across both rounds: the
        # evidence map is built from them.
        self.claims = {}
        # Why the last selector stage fell back from Gemini to Haiku (None: no fallback).
        self.selector_fallback = None
        self.gemini_fallback = None  # why the last gemini_task fell back to Haiku
        # A Gemini selector network/timeout failure in this run: skip Gemini for the rest of it.
        self.gemini_tripped = False
        # The planner's raw case_frame, and this run's research-need record for the ledger.
        self.case_frame_raw = None
        self.requested_parts = []  # the planner's requested_parts, normalized
        self.asks = []  # The planner's fact questions for NotebookLM (see normalize_asks)
        # The community records looked up before the planner (None: no lookup ran) and
        # the planner's verification questions for them (see normalize_verifications)
        self.community = None
        self.community_pool = []  # Unit ids of the records the planner was shown
        self.verifications = []
        self.planned = None  # (depth, requirements, searches) the fallback reuses
        self.need = None
        # When the run started (monotonic) and when the first streamed answer text arrived
        # (seconds after the start; None until then).
        self.started = time.monotonic()
        self.first_answer_seconds = None
        self.writing_since = None  # wall time the current answer's first text arrived
        self.checking_since = None  # wall time the coverage check / follow-up round began
        self.reading_since = None  # wall time the current answer call began
        self.emit_lock = threading.Lock()  # the preflight thread reports its end too

    def emit(self, kind, **data):
        """Report progress, timing the callback. A Windows console blocks writes while text is
        selected in it (QuickEdit), which once stalled a run for ~228s after the reasoner."""
        if self.on_event:
            with self.emit_lock:
                start = time.monotonic()
                self.on_event({"type": kind, "at": time.time(), **data})
                self.output_wait += time.monotonic() - start

    def writing(self, active):
        """The web app's Writing step: stage "write" starts when an answer's first text
        arrives and ends when the answer is complete, or when a follow-up round interrupts it."""
        if active and self.writing_since is None:
            self.writing_since = time.time()
            self.emit("stage_start", stage="write", label="Writing")
        elif not active and self.writing_since is not None:
            secs = round(time.time() - self.writing_since, 1)
            self.writing_since = None
            self.emit("stage_end", stage="write", seconds=secs, timed=f"{secs:.1f}s")

    def reading(self, active):
        """The web app's Reading sources step: stage "read" runs from the start of an
        answer call to its first text (or its end, when it stops to search instead)."""
        if active and self.reading_since is None:
            self.reading_since = time.time()
            self.emit("stage_start", stage="read", label="Reading sources")
        elif not active and self.reading_since is not None:
            secs = round(time.time() - self.reading_since, 1)
            self.reading_since = None
            self.emit("stage_end", stage="read", seconds=secs, timed=f"{secs:.1f}s")

    def checking(self, active):
        """The web app's Checking step: stage "check" covers the coverage check and any
        follow-up retrieval, up to the answer pass that follows it."""
        if active and self.checking_since is None:
            self.checking_since = time.time()
            self.emit("stage_start", stage="check", label="Checking")
        elif not active and self.checking_since is not None:
            secs = round(time.time() - self.checking_since, 1)
            self.checking_since = None
            self.emit("stage_end", stage="check", seconds=secs, timed=f"{secs:.1f}s")

    def log(self, event, **data):
        if self.dir is None:
            return
        entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **data}
        with open(self.dir / "run.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def save(self, name, text):
        (self.dir / name).write_text(text, encoding="utf-8")

    def fail(self, msg, provider=None, kind=None):
        self.log("error", msg=msg, provider=provider, kind=kind)
        raise ResearchError(msg, self.dir, provider, kind)

    def cancelled(self):
        self.log("cancelled")
        raise ResearchCancelled(self.dir)

    def begin(self, stage, label, cli=None):
        """Start a stage; return its start time. `cli` is the terminal's same-line stage text."""
        if self.cancel.is_set():
            self.cancelled()
        self.emit("stage_start", stage=stage, label=label, cli=cli)
        return time.monotonic()

    def timed(self, label, start, chars=None):
        """Record a finished stage and return its '12.3s, 4,567 chars' summary."""
        secs = time.monotonic() - start
        self.times.append((label, secs, chars))
        return f"{secs:.1f}s" + (f", {chars:,} chars" if chars is not None else "")

    def done(self, stage, timed, detail=None, summary=None):
        """Report a finished stage: `timed` from timed(), a short `detail` for the web app and
        the terminal's `summary` line."""
        self.emit("stage_end", stage=stage, seconds=round(self.times[-1][1], 1), timed=timed,
                  detail=detail, summary=summary)


def kill_tree(proc):
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        else:
            proc.kill()
    except OSError:
        pass


def stop(proc):
    """Kill a child (and its process tree) and collect whatever output it produced."""
    try:
        kill_tree(proc)
        out, err = proc.communicate(timeout=10)
    except (subprocess.TimeoutExpired, KeyboardInterrupt, OSError, ValueError):
        proc.kill()
        out, err = "", ""
    return out or "", err or ""


def run_child(run, cmd, input=None, cwd=None, env=None, timeout=None):
    """Run a child process; return (returncode, stdout, stderr, status).

    status is None on normal exit, "timeout" or "cancelled" (Ctrl+C or run.cancel) otherwise; in
    those cases the child has been killed and returncode is None.
    """
    if run.cancel.is_set():
        return None, "", "", CANCELLED
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE if input is not None else None,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            encoding="utf-8", errors="replace", cwd=cwd, env=env)
    with run.live_lock:
        run.live.add(proc)
    if run.cancel.is_set():  # cancelled while this child was starting
        kill_tree(proc)
    start = time.monotonic()
    try:
        while True:
            elapsed = time.monotonic() - start
            wait_s = POLL if timeout is None else min(POLL, max(timeout - elapsed, 0.01))
            try:
                out, err = proc.communicate(input, timeout=wait_s)
                # The child shares the console, so Ctrl+C may kill it before we see the interrupt.
                status = CANCELLED if proc.returncode in CTRL_C_EXIT or run.cancel.is_set() else None
                return proc.returncode, out or "", err or "", status
            except subprocess.TimeoutExpired:
                input = None  # already sent; communicate() keeps the output collected so far
                if run.cancel.is_set():
                    return (None, *stop(proc), CANCELLED)
                if timeout is not None and time.monotonic() - start >= timeout:
                    return (None, *stop(proc), "timeout")
    except KeyboardInterrupt:
        return (None, *stop(proc), CANCELLED)
    finally:
        with run.live_lock:
            run.live.discard(proc)


def stream_child(run, cmd, input, cwd=None, env=None, on_line=None, idle_timeout=None):
    """run_child for a child whose stdout is consumed line by line as it arrives: on_line(line)
    runs on the calling thread, which keeps polling run.cancel, so a cancel or Ctrl+C mid-stream
    kills the child promptly. Returns (returncode, stdout, stderr, status) like run_child.

    on_line returning True stops the call early (the reasoner decided to search before
    any answer text): the child is killed and status is "stopped". With idle_timeout,
    a child that prints no line for that many seconds is killed and status is "timeout"."""
    if run.cancel.is_set():
        return None, "", "", CANCELLED
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8",
                            errors="replace", cwd=cwd, env=env)
    with run.live_lock:
        run.live.add(proc)
    lines, err, out = queue.Queue(), [], []

    def feed():
        try:
            proc.stdin.write(input)
            proc.stdin.close()
        except (OSError, ValueError):
            pass

    def read_out():
        for line in proc.stdout:
            lines.put(line)
        lines.put(None)

    readers = [threading.Thread(target=f, daemon=True) for f in
               (feed, read_out, lambda: err.append(proc.stderr.read()))]
    for t in readers:
        t.start()
    status, last = None, time.monotonic()
    try:
        while True:
            if run.cancel.is_set():
                status = CANCELLED
                break
            try:
                line = lines.get(timeout=POLL)
            except queue.Empty:
                if idle_timeout is not None and time.monotonic() - last >= idle_timeout:
                    status = "timeout"
                    break
                continue
            last = time.monotonic()
            if line is None:
                break
            out.append(line)
            if on_line and on_line(line) is True:
                status = STOPPED
                break
    except KeyboardInterrupt:
        status = CANCELLED
    finally:
        if status in (CANCELLED, STOPPED, "timeout"):
            kill_tree(proc)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        for t in readers:
            t.join(timeout=5)
        with run.live_lock:
            run.live.discard(proc)
    if status is None and (proc.returncode in CTRL_C_EXIT or run.cancel.is_set()):
        status = CANCELLED
    return (None if status else proc.returncode), "".join(out), "".join(err), status


def stream_mark(t, line):
    """A compact timing record of one stream-json line (diagnostics: where the time before the
    first answer character goes): seconds since the stage started, the event and block/delta
    type, the delta's length, the CLI's thinking estimate, and the text of plain text deltas
    (a turn written as text instead of the structured-output call). None for unparsable lines."""
    try:
        e = json.loads(line)
    except json.JSONDecodeError:
        return None
    ev = e.get("event") or {}
    delta = ev.get("delta") or {}
    mark = {"t": round(t, 2), "type": e.get("type"), "sub": e.get("subtype") or ev.get("type")}
    if ev.get("type") == "content_block_start":
        mark["block"] = (ev.get("content_block") or {}).get("type")
    if delta:
        mark["delta"] = delta.get("type")
        mark["chars"] = len(delta.get("partial_json") or delta.get("text") or delta.get("thinking") or "")
        if delta.get("type") == "text_delta":
            mark["text"] = delta.get("text")
    if e.get("subtype") == "thinking_tokens":
        mark["thinking_est"] = e.get("estimated_tokens")
    if e.get("type") == "user":  # a tool result (e.g. a structured-output validation error)
        mark["text"] = json.dumps(e.get("message"), ensure_ascii=False)[:400]
    return mark


def stream_event_type(line):
    """The "type" of one stream-json line, or None when it is not a JSON object."""
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return None
    return event.get("type") if isinstance(event, dict) else None


class JsonStringField:
    """Incremental decoder of one top-level string field of a JSON object that arrives in chunks
    (feed(chunk) returns the field's newly decoded text, possibly ""). It tracks nesting and
    strings only as far as needed to find `"<field>": "` at depth 1, then decodes that string's
    escapes (including \\uXXXX surrogate pairs split across chunks) until its closing quote."""

    ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "/": "/", "\\": "\\",
               '"': '"'}

    def __init__(self, field):
        self.field = field
        self.depth = 0
        self.in_str = self.esc = self.after_colon = self.streaming = self.is_key = False
        self.key = []
        self.last_key = None
        self.uni = None  # hex digits of a \u escape being read
        self.high = None  # a pending high surrogate

    def feed(self, chunk):
        out = []
        for ch in chunk:
            if self.in_str:
                if self.uni is not None:
                    self.uni += ch
                    if len(self.uni) == 4:
                        code, self.uni = int(self.uni, 16), None
                        if 0xD800 <= code < 0xDC00:
                            self.high = code
                            continue
                        if 0xDC00 <= code < 0xE000 and self.high is not None:
                            code = 0x10000 + ((self.high - 0xD800) << 10) + (code - 0xDC00)
                        self.high = None
                        self._char(chr(code), out)
                    continue
                if self.esc:
                    self.esc = False
                    if ch == "u":
                        self.uni = ""
                    else:
                        self._char(self.ESCAPES.get(ch, ch), out)
                    continue
                if ch == "\\":
                    self.esc = True
                elif ch == '"':
                    self.in_str = False
                    if self.streaming:
                        self.streaming = False
                    elif self.is_key:
                        self.last_key = "".join(self.key)
                else:
                    self._char(ch, out)
                continue
            if ch == '"':
                self.in_str = True
                self.is_key = self.depth == 1 and not self.after_colon
                self.key = []
                self.streaming = (self.depth == 1 and self.after_colon
                                  and self.last_key == self.field)
            elif ch in "{[":
                self.depth += 1
            elif ch in "}]":
                self.depth -= 1
            elif self.depth == 1 and ch == ":":
                self.after_colon = True
            elif self.depth == 1 and ch == ",":
                self.after_colon = False
        return "".join(out)

    def _char(self, ch, out):
        if self.streaming:
            out.append(ch)
        elif self.is_key:
            self.key.append(ch)


class AnswerStream:
    """Streams the "answer" field of a structured-output Claude stage from the CLI's stream-json
    lines: the StructuredOutput tool input arrives as input_json_delta chunks. on_text(text,
    reset) receives decoded answer text, coalesced to at most one call per STREAM_FLUSH seconds;
    reset is True for the first text of each tool call (a structured-output retry starts over).

    pre_answer measures what the model produced before the first answer character:
    the CLI's running thinking-token estimate and the structured-output JSON chars (fields that
    precede the answer); None until answer text arrives."""

    def __init__(self, on_text, field="answer"):
        self.on_text, self.field = on_text, field
        self.parser = self.block = None
        self.pending, self.pending_reset, self.reset = [], False, False
        self.last = 0.0
        self.thinking_tokens = 0  # the CLI's cumulative thinking estimate so far
        self.json_chars = 0  # structured-output chars of the current tool call so far
        self.pre_answer = None

    def line(self, raw):
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            return
        if event.get("type") == "system" and event.get("subtype") == "thinking_tokens":
            self.thinking_tokens = event.get("estimated_tokens") or self.thinking_tokens
            return
        if event.get("type") != "stream_event":
            return
        ev = event.get("event") or {}
        kind = ev.get("type")
        if kind == "content_block_start" and (ev.get("content_block") or {}).get("type") == "tool_use":
            self.flush()
            self.parser, self.block, self.reset = JsonStringField(self.field), ev.get("index"), True
            self.json_chars = 0
        elif (kind == "content_block_delta" and self.parser is not None
              and ev.get("index") == self.block
              and (ev.get("delta") or {}).get("type") == "input_json_delta"):
            chunk = ev["delta"].get("partial_json") or ""
            text = self.parser.feed(chunk)
            if text and self.pre_answer is None:
                # JSON chars before this chunk plus this chunk's non-answer prefix.
                self.pre_answer = {"thinking_tokens_est": self.thinking_tokens,
                                   "pre_answer_json_chars": self.json_chars + len(chunk) - len(text)}
            self.json_chars += len(chunk)
            if text:
                if not self.pending:
                    self.pending_reset, self.reset = self.reset, False
                self.pending.append(text)
                if time.monotonic() - self.last >= STREAM_FLUSH:
                    self.flush()

    def flush(self):
        if self.pending:
            text, reset = "".join(self.pending), self.pending_reset
            self.pending, self.pending_reset = [], False
            self.last = time.monotonic()
            self.on_text(text, reset)


META_OPEN, META_CLOSE = "<<<META", "META>>>"
CONTROL_PREFIXES = ("COVERAGE:", "DECISION:")


def parse_coverage(line):
    """[(part, "yes" | "no")] from a "COVERAGE: a=yes; b=no" line (pure); [] for "n/a" or None."""
    body = (line or "").split(":", 1)[1] if line and ":" in line else ""
    out = []
    for item in body.split(";"):
        part, _, mark = item.rpartition("=")
        part, mark = clean(part), mark.strip().lower()
        if part and mark in ("yes", "no"):
            out.append((part, mark))
    return out


def parse_decision(line):
    """("answer" | "search", [queries]) from a DECISION line (pure); ("answer", []) when absent
    or unreadable."""
    body = (line or "").split(":", 1)[1] if line and ":" in line else ""
    head, *queries = [clean(x) for x in body.split("|")]
    if head.lower() == "search":
        return "search", [q for q in queries if q][:3]
    return "answer", []


def parse_meta(raw):
    """The META block's JSON object (pure), or None when missing or invalid."""
    if raw is None:
        return None
    text = raw.split(META_CLOSE, 1)[0].strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        out = json.loads(text)
    except (TypeError, ValueError):
        return None
    return out if isinstance(out, dict) else None


class ReasonerText:
    """The plain-text reasoner protocol, parsed as it streams (feed(text) with text
    deltas): control lines (COVERAGE, DECISION) first, then the markdown answer, then a
    <<<META ... META>>> block. Only answer text reaches on_text(text, reset) (coalesced to one
    call per STREAM_FLUSH seconds; reset on the first); control lines and META never do, and a
    possible partial "<<<META" at the end of a delta is held back until it is decided.

    on_control(self), called once when the control lines are complete (at DECISION, or when the
    answer starts without one), returns True to stop the call before any answer text; stopped
    is then True."""

    def __init__(self, on_text=None, on_control=None):
        self.on_text, self.on_control = on_text, on_control
        self.state = "control"  # control -> answer -> meta
        self.buf, self.answer, self.meta_raw = "", [], None
        self.coverage_line = self.decision_line = None
        self.stopped = self.controlled = False
        self.pending, self.started, self.last = [], False, 0.0

    def _control_done(self):
        if not self.controlled:
            self.controlled = True
            if self.on_control and self.on_control(self):
                self.stopped = True

    def _emit(self, text):
        if not text:
            return
        if not self.answer:
            text = text.lstrip("\n")
            if not text:
                return
        self.answer.append(text)
        self.pending.append(text)
        if time.monotonic() - self.last >= STREAM_FLUSH:
            self.flush()

    def flush(self):
        if self.pending and self.on_text:
            text, reset = "".join(self.pending), not self.started
            self.pending, self.started, self.last = [], True, time.monotonic()
            self.on_text(text, reset)
        self.pending = []

    def feed(self, text):
        if self.stopped:
            return
        self.buf += text
        while not self.stopped:
            if self.state == "control":
                nl = self.buf.find("\n")
                head = self.buf.lstrip()
                if nl == -1:
                    # An unfinished first line: wait while it may still be a control line.
                    if not head or any(p.startswith(head[:len(p)]) for p in CONTROL_PREFIXES):
                        return
                    self.state = "answer"
                    self._control_done()
                    continue
                line = self.buf[:nl].strip()
                if not line:
                    self.buf = self.buf[nl + 1:]
                    continue
                if line.startswith("COVERAGE:") and self.coverage_line is None:
                    self.coverage_line, self.buf = line, self.buf[nl + 1:]
                    continue
                if line.startswith("DECISION:") and self.decision_line is None:
                    self.decision_line, self.buf = line, self.buf[nl + 1:]
                    self.state = "answer"
                    self._control_done()
                    continue
                self.state = "answer"
                self._control_done()
                continue
            if self.state == "answer":
                i = self.buf.find(META_OPEN)
                if i != -1:
                    self._emit(self.buf[:i])
                    self.meta_raw, self.buf, self.state = self.buf[i + len(META_OPEN):], "", "meta"
                    continue
                keep = next((k for k in range(min(len(META_OPEN) - 1, len(self.buf)), 0, -1)
                             if META_OPEN.startswith(self.buf[-k:])), 0)
                self._emit(self.buf[:len(self.buf) - keep])
                self.buf = self.buf[len(self.buf) - keep:]
                return
            self.meta_raw += self.buf  # meta
            self.buf = ""
            return

    def finish(self):
        """End of the stream: release held-back text; return the parsed result."""
        if not self.stopped:
            if self.state == "control" and self.buf.strip():
                # A reply may end on its control line without a newline ("DECISION:
                # search | q1 | q2" and nothing else); complete that line so it is read as one.
                self.feed("\n")
            if self.state == "control" and self.buf.strip() and not self.stopped:
                self.state = "answer"
                self._control_done()
            if self.state == "answer" and not self.stopped:
                self._emit(self.buf)
            self.buf = ""
            self.flush()
        return self.result()

    def result(self):
        decision, queries = parse_decision(self.decision_line)
        meta = parse_meta(self.meta_raw)
        return {"decision": decision, "queries": queries,
                "coverage": parse_coverage(self.coverage_line),
                "coverage_line": self.coverage_line, "decision_line": self.decision_line,
                "answer": "".join(self.answer).strip(), "meta": meta,
                "meta_status": ("ok" if meta is not None else
                                "missing" if self.meta_raw is None else "invalid"),
                "stopped": self.stopped}


def parse_reasoner_text(text):
    """The plain-text protocol parsed from a complete reply (pure)."""
    reader = ReasonerText()
    reader.feed(text)
    return reader.finish()


def parallel(run, fn, items, waiting):
    """Run fn(item) for every item on at most WORKERS threads; return results in item order.

    Only NotebookLM children run here, never Claude. Workers return errors instead of raising or
    logging. The calling thread polls, so Ctrl+C or run.cancel is handled promptly: it kills every
    running child and cancels the question.
    """
    if not items:
        return []
    pool = ThreadPoolExecutor(max_workers=min(WORKERS, len(items)))
    futures = [pool.submit(fn, item) for item in items]
    start, next_tick, shown, interrupted = time.monotonic(), TICK, False, False
    try:
        while wait(futures, timeout=POLL).not_done:
            if run.cancel.is_set():
                interrupted = True
                break
            if time.monotonic() - start >= next_tick:
                run.emit("waiting", label=waiting, seconds=next_tick)
                shown = True
                next_tick += TICK
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if shown:
            run.emit("waiting_end")
    if interrupted:
        run.cancel.set()
        with run.live_lock:
            running = list(run.live)
        for proc in running:
            kill_tree(proc)
        pool.shutdown(wait=False, cancel_futures=True)
        run.cancelled()
    pool.shutdown()
    return [f.result() for f in futures]


SYSTEM_PROMPT_DIR = settings.CACHE_DIR / "system-prompts"


def system_prompt_file(system):
    """The system prompt as a file for --system-prompt-file, named by its content hash (the
    answer prompt outgrew Windows' 32,767-character command line)."""
    path = SYSTEM_PROMPT_DIR / f"{hashlib.sha256(system.encode('utf-8')).hexdigest()[:24]}.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.part")
        part.write_text(system, encoding="utf-8")
        os.replace(part, path)
    return path


def claude(run, stage, model_effort, system, prompt, schema=None, on_answer=None,
           text_reader=None, timeout=STAGE_TIMEOUT, stream=False):
    """Run one tool-less Claude stage; return its text or parsed structured output.

    With text_reader or on_answer the call streams. A non-streaming call is killed after `timeout`
    seconds, a streaming one after that long without an event; either raises ResearchError."""
    model, effort = model_effort
    if "haiku" in model:
        effort = None  # Haiku 4.5 does not use the effort setting
    cmd = [CLAUDE, "-p", "--model", model]
    if effort:
        cmd += ["--effort", effort]
    cmd += ["--system-prompt-file", str(system_prompt_file(system)), "--tools", "",
            "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence"]
    streaming = bool(on_answer or text_reader or stream)
    cmd += (["--output-format", "stream-json", "--verbose", "--include-partial-messages"]
            if streaming else ["--output-format", "json"])
    if schema:
        cmd += ["--json-schema", json.dumps(schema)]
    stage_env = ENV.copy()
    if stage.startswith("reasoner-"):
        stage_env["MAX_THINKING_TOKENS"] = str(ANSWER_THINKING_BUDGET)
    if stage.startswith(("selector-", "coverage-", "ledger-")):
        stage_env["MAX_THINKING_TOKENS"] = "0"
        stage_env["DISABLE_PROMPT_CACHING_HAIKU"] = "1"
        stage_env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = SELECTOR_MAX_OUTPUT_TOKENS
    run.log("claude_start", stage=stage, model=model, effort=effort,
            max_thinking_tokens=stage_env.get("MAX_THINKING_TOKENS"),
            disable_prompt_caching=stage_env.get("DISABLE_PROMPT_CACHING_HAIKU"),
            max_output_tokens=stage_env.get("CLAUDE_CODE_MAX_OUTPUT_TOKENS"))
    started = time.monotonic()
    for attempt in (1, 2):
        if streaming:
            reader = AnswerStream(on_answer) if on_answer else None
            timeline, t0 = [], time.monotonic()

            def on_line(line):
                mark = stream_mark(time.monotonic() - t0, line)
                timeline.append(mark)
                if reader:
                    reader.line(line)
                if text_reader:
                    if mark and mark.get("delta") == "text_delta":
                        text_reader.feed(json.loads(line)["event"]["delta"].get("text") or "")
                    # Checked on every line: a coverage verdict may stop the call from outside.
                    return text_reader.stopped
            returncode, stdout, stderr, status = stream_child(run, cmd, prompt, cwd=STAGE_CWD,
                                                              env=stage_env, on_line=on_line,
                                                              idle_timeout=timeout)
            if reader:
                reader.flush()
            run.save(f"{stage}.stream.jsonl", "\n".join(
                json.dumps(m, ensure_ascii=False) for m in timeline if m))
            # The final "result" event is the object --output-format json prints.
            stdout = next((line for line in reversed(stdout.splitlines())
                           if stream_event_type(line) == "result"), stdout)
        else:
            returncode, stdout, stderr, status = run_child(run, cmd, input=prompt, cwd=STAGE_CWD,
                                                           env=stage_env, timeout=timeout)
        if status == STOPPED:  # the reader ended the call on purpose (DECISION: search)
            run.save(f"{stage}.claude.json", json.dumps({"stopped": True}))
            usage = {"stage": stage, "model": model, "effort": effort, "models": [],
                     "usage": None, "cost_usd": None,
                     "seconds": None, "provider": "claude", "stopped_early": True,
                     "wall_seconds": round(time.monotonic() - started, 1)}
            run.usage.append(usage)
            run.log("claude_done", **usage)
            return {**text_reader.result(), "turns": None}
        run.save(f"{stage}.claude.json", stdout or stderr)
        if status == CANCELLED:
            run.cancelled()
        if status == "timeout":
            run.usage.append({"stage": stage, "model": model, "effort": effort, "models": [],
                              "usage": None, "cost_usd": None,
                              "seconds": None, "provider": "claude", "timed_out": True,
                              "wall_seconds": round(time.monotonic() - started, 1)})
            run.fail(f"{stage}: no response from Claude within {timeout}s", provider="claude",
                     kind="network")
        try:
            out = json.loads(stdout)
        except json.JSONDecodeError:
            run.fail(f"{stage}: Claude returned no JSON (exit {returncode}): {stderr[:300]}",
                     provider="claude", kind=classify_failure(stdout + stderr))
        # The CLI gives up after several malformed structured outputs in one call; that is a
        # model slip, not a pipeline error, so the stage is run once more before failing.
        if out.get("subtype") == "error_max_structured_output_retries" and attempt == 1:
            run.log("claude_retry", stage=stage, reason=out.get("subtype"))
            continue
        break
    if out.get("is_error"):
        detail = out.get("result") or "; ".join(map(str, out.get("errors") or [])) or out.get("subtype")
        run.fail(f"{stage}: {detail}", provider="claude",
                 kind=classify_failure(f"{detail} {stderr}"))
    # usage follows Anthropic semantics: input_tokens excludes cache reads and writes, and
    # output_tokens already includes extended thinking. cost_usd is the CLI's own estimate.
    usage = {"stage": stage, "model": model, "effort": effort,
             "models": list(out.get("modelUsage", {})), "usage": out.get("usage"),
             "cost_usd": out.get("total_cost_usd"), "seconds": round(out.get("duration_ms", 0) / 1000),
             "provider": "claude", "wall_seconds": round(time.monotonic() - started, 1)}
    if on_answer:
        usage["pre_answer"] = reader.pre_answer
    if streaming:
        usage["max_thinking_tokens"] = stage_env.get("MAX_THINKING_TOKENS")
        usage["turns"] = out.get("num_turns")
    run.usage.append(usage)
    run.log("claude_done", **usage)
    if text_reader:
        parsed = text_reader.finish()
        if (not parsed["answer"] and parsed["decision_line"] is None and not parsed["stopped"]
                and (out.get("result") or "").strip()):
            # No text deltas arrived (or they could not be read): parse the final text instead.
            # Not when the stream held a DECISION line (a reparse loses "stopped").
            parsed = parse_reasoner_text(out["result"])
        return {**parsed, "turns": out.get("num_turns")}
    if schema:
        if not isinstance(out.get("structured_output"), dict):
            run.fail(f"{stage}: no structured output")
        return out["structured_output"]
    return out["result"].strip()


def notebooklm(run, label, args):
    """Run one NotebookLM CLI command that prints JSON; return (parsed output, error).

    Safe in worker threads: it never raises or logs. error is None on success, CANCELLED after
    a cancel, otherwise a message.
    """
    returncode, stdout, stderr, status = run_child(run, NOTEBOOKLM + args,
                                                   timeout=NOTEBOOKLM_TIMEOUT)
    if status == CANCELLED:
        return None, CANCELLED
    if status == "timeout":
        return None, f"NotebookLM {label} timed out after {NOTEBOOKLM_TIMEOUT}s"
    # Any non-zero exit is a failure, even if stdout happens to hold valid-looking JSON.
    if returncode != 0:
        return None, f"NotebookLM {label} failed (exit {returncode}): {(stderr or stdout)[-300:]}"
    try:
        return json.loads(stdout), None
    except json.JSONDecodeError:
        return None, f"NotebookLM {label} failed: output is not JSON: {stderr[-300:]}"


def clean(text, limit=None):
    text = " ".join(str(text or "").split())
    return text[:limit] if limit else text
