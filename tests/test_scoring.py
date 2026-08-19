"""Two-gate 0/1 scoring gate (Increment 1).

The plan's acceptance criteria: an oracle (correct) decision scores 1, a wrong
decision scores 0, and a malformed deliverable fails the pre-gate (scores 0).
"""

from oce_bench import Decision, DecisionSubmission, parse_submission, passes_pregate, score

ACCEPTABLE = {Decision.SHIP}


def test_oracle_decision_scores_1():
    raw = {"decision": "ship", "estimated_effect": 0.05}
    assert score(raw, ACCEPTABLE) == 1


def test_wrong_decision_scores_0():
    raw = {"decision": "kill"}
    assert score(raw, ACCEPTABLE) == 0


def test_json_submission_scores_1():
    raw = '{"decision": "ship", "ci_low": 0.03, "ci_high": 0.07}'
    assert score(raw, ACCEPTABLE) == 1


def test_pydantic_submission_accepted():
    sub = DecisionSubmission(decision=Decision.SHIP)
    assert score(sub, ACCEPTABLE) == 1


def test_malformed_decision_fails_pregate():
    # "launch" is not a valid label -> pre-gate fails -> score 0.
    raw = {"decision": "launch"}
    assert passes_pregate(raw) is False
    assert score(raw, ACCEPTABLE) == 0


def test_missing_decision_fails_pregate():
    raw = {"estimated_effect": 0.05}
    assert parse_submission(raw) is None
    assert score(raw, ACCEPTABLE) == 0


def test_invalid_json_fails_pregate():
    assert passes_pregate("{not valid json") is False
    assert score("{not valid json", ACCEPTABLE) == 0


def test_acceptable_set_membership_scores_1():
    # When the grader admits multiple labels, any member scores 1.
    acceptable = {Decision.SHIP, Decision.ITERATE}
    assert score({"decision": "iterate"}, acceptable) == 1
    assert score({"decision": "kill"}, acceptable) == 0
