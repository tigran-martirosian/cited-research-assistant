"""The research pipeline: answers one question against the source library.

The code is split by job: research_base (settings, calls to claude and NotebookLM),
research_plan, research_search, research_reuse (memory and reuse of earlier answers),
research_checks (the Python checks on the answer), research_answer and research_run
(research() itself). See docs/architecture.md for the flow.

This file is the entry point, research(question, ...), used by ask.py and server/. It also
re-exports the few names those and the tests use."""

import settings  # noqa: F401  (tests patch research.settings)

from research_base import (  # noqa: F401
    APP_VERSION, classify_failure, CLAUDE, code_changed_since_start, CODE_COMMIT,
    DEPTH_MAX_SEARCHES, ENV, EXACT_REUSE_SERVE, FAST, NOTEBOOKLM, notebooklm_auth_status,
    PLANNER_SCHEMA, preflight, REASONER_SCHEMA, REPAIR_MAX_SEARCHES, REPAIRABLE_SCHEMA,
    ResearchCancelled, ResearchError, Run, SELECTOR_SCHEMA, STAGE_CWD,
)
from research_plan import (  # noqa: F401
    normalize_plan, parse_json_object, plan, turn_record,
)
from research_search import (  # noqa: F401
    duplicate_reason, normalize_selection, open_memory, select, trim_candidates,
)
from research_reuse import (  # noqa: F401
    exact_lookup, secondary_evidence,
)
from research_checks import (  # noqa: F401
    check_synthesis, date_order, evidence_map, source_date, squash, threshold_phrases,
    ungrounded_percentages, ungrounded_quantities, unsourced_mechanism_verbs,
)
from research_answer import (  # noqa: F401
    forced_repair, reason, reasoner_prompt, repair_request,
)
from research_run import (  # noqa: F401
    research,
)

import research_answer
import research_base
import research_checks
import research_plan
import research_reuse
import research_run
import research_search

# The modules the names live in; tests patch settings in each of them.
MODULES = (research_base, research_checks, research_plan, research_search, research_reuse,
           research_answer, research_run)
