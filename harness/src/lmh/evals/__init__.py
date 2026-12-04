"""Agent eval suite: realistic tasks with deterministic checks.

``lmh eval run -m MODEL`` runs it; results are saved under
``<data_dir>/evals/`` and can be compared with ``lmh eval compare A B``. Our own
cases (the *dev set*, tuned on) live in :mod:`lmh.evals.cases`; held-out samples
from public benchmarks come from :mod:`lmh.evals.bench` (``--bench gsm8k:50``).
See ``docs/evals.md`` for the methodology.
"""

from lmh.evals.cases import CASES, Case
from lmh.evals.runner import (
    CaseResult,
    Run,
    SuiteResult,
    compare,
    efficiency,
    mcnemar_exact,
    paired_report,
    regrade,
    revision_effect,
    run_case,
    run_suite,
    vote_effect,
    wilson,
)

__all__ = [
    "CASES",
    "Case",
    "CaseResult",
    "Run",
    "SuiteResult",
    "compare",
    "efficiency",
    "mcnemar_exact",
    "paired_report",
    "regrade",
    "revision_effect",
    "run_case",
    "run_suite",
    "vote_effect",
    "wilson",
]
