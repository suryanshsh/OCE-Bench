"""Two-gate 0/1 scoring — shared ``oce_bench`` verifier functions.

A submission scores ``1`` only if it passes both gates:

1. **Implementation pre-gate** — the deliverable is well formed (parses into a
   :class:`DecisionSubmission` with a valid decision label). In Increment 1 this
   is a structural validity check; later increments give it teeth via hidden
   tests.
2. **Decision-match gate** — the submitted decision is in the acceptable set
   computed by the grader from the data.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import ValidationError

from oce_bench.decision import Decision, DecisionSubmission


def parse_submission(raw: Any) -> DecisionSubmission | None:
    """Pre-gate parser: return a valid submission or ``None`` if malformed."""
    if isinstance(raw, DecisionSubmission):
        return raw
    try:
        if isinstance(raw, (str, bytes, bytearray)):
            return DecisionSubmission.model_validate_json(raw)
        if isinstance(raw, dict):
            return DecisionSubmission.model_validate(raw)
    except (ValidationError, json.JSONDecodeError):
        return None
    return None


def passes_pregate(raw: Any) -> bool:
    """True iff the deliverable is a well-formed decision submission."""
    return parse_submission(raw) is not None


def decision_matches(
    submission: DecisionSubmission, acceptable: set[Decision]
) -> bool:
    """True iff the submitted decision is in the acceptable set."""
    return submission.decision in acceptable


def score(raw: Any, acceptable: set[Decision]) -> int:
    """0/1 score: 1 iff the pre-gate passes AND the decision is acceptable."""
    submission = parse_submission(raw)
    if submission is None:
        return 0
    return int(decision_matches(submission, acceptable))
