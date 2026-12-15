"""The refusal tests load the embedding and reranker models (a few seconds
on first run). Everything runs offline."""
from pathlib import Path

import pytest

from explainer import config
from explainer.checker import _exception_met, check
from explainer.parse import parse_policy
from explainer.schema import Eligibility

POL = config.POLICIES


@pytest.mark.parametrize("pid", list(config.CATALOG))
def test_every_policy_has_the_core_sections(pid):
    kinds = {c.kind for c in parse_policy(pid, POL / f"{pid}.pdf")}
    assert {"definition", "coverage", "exclusion", "condition"} <= kinds


def test_exclusion_codes_become_clause_ids():
    ids = {c.clause_id for c in parse_policy("arogya-sanjeevani", POL / "arogya-sanjeevani.pdf")}
    for code in ("D.Excl01", "D.Excl03", "D.Excl08", "D.Excl09"):
        assert code in ids


def test_contents_page_is_not_mistaken_for_sections():
    clauses = parse_policy("bharat-griha-raksha", POL / "bharat-griha-raksha.pdf")
    assert not any(c.page == 2 for c in clauses)


def test_exception_matching():
    excl = "17. Prolapse inter Vertebral Disc and Spinal Diseases unless arising from accident"
    assert _exception_met(excl, "I slipped a disc in a car accident") is not None
    assert _exception_met(excl, "My back hurts from sitting all day") is None


OUT_OF_SCOPE = [
    ("arogya-sanjeevani", "Does this policy cover my car if it is stolen?"),
    ("arogya-sanjeevani", "Will it pay my child's school fees?"),
    ("saral-suraksha-bima", "Does it cover flood damage to my house?"),
    ("saral-suraksha-bima", "Is my laptop covered if it gets stolen?"),
    ("bharat-griha-raksha", "Is my car's engine covered if it breaks down?"),
]


@pytest.mark.parametrize("pid,q", OUT_OF_SCOPE)
def test_refuses_questions_the_policy_does_not_cover(pid, q):
    r = check(q, pid, engine="offline")
    assert r.verdict == "not_in_document", f"{q!r} got {r.verdict}"
    assert r.covering_clause is None


def test_near_miss_is_never_a_yes():
    # The home policy's terrorism endorsement does say "third party liability"
    # (to exclude it), so "unclear" with that clause is fair. "yes" is not.
    r = check("Does this cover third party liability for my car?", "bharat-griha-raksha", engine="offline")
    assert r.verdict in ("not_in_document", "unclear", "no")
    assert r.covering_clause is None


def test_hindi_summary_is_a_template_with_the_clause_id():
    r = check("Is cosmetic surgery covered?", "arogya-sanjeevani", hindi=True, engine="offline")
    assert r.verdict == "no" and "D.Excl08" in r.summary_hi and "कवर नहीं" in r.summary_hi
    assert check("Is cosmetic surgery covered?", "arogya-sanjeevani", engine="offline").summary_hi is None


def test_never_claims_cover_without_a_clause():
    r = check("Is dental treatment covered if I need it after an accident?", "arogya-sanjeevani", engine="offline")
    assert isinstance(r, Eligibility)
    if r.verdict == "yes":
        assert r.covering_clause is not None and r.covering_clause.quote


def test_exclusion_beats_a_loose_coverage_match():
    r = check("Is cosmetic surgery covered?", "arogya-sanjeevani", engine="offline")
    assert r.verdict == "no"
    assert any(e.clause_id == "D.Excl08" for e in r.exclusions)
