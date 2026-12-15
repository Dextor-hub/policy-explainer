"""The one shape every answer comes back in, whichever engine produced it.

Keeping this strict is the point: a claims team can't do anything with a
paragraph of prose, but it can route on `verdict` and show `clauses`.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Verdict = Literal["yes", "no", "unclear", "not_in_document"]


class ClauseRef(BaseModel):
    clause_id: str = Field(description="e.g. 'D.Excl03' or 'C.1.1'")
    section: str
    page: int
    quote: str = Field(description="exact text from the policy wording")


class Eligibility(BaseModel):
    question: str
    policy_id: str
    verdict: Verdict
    summary: str = Field(description="one or two plain sentences a customer can follow")
    covering_clause: ClauseRef | None = None
    exclusions: list[ClauseRef] = Field(default_factory=list,
                                        description="exclusions or waiting periods that apply or might apply")
    conditions: list[str] = Field(default_factory=list,
                                  description="things that must be true for the claim to be paid")
    confidence: Literal["high", "medium", "low"] = "medium"
    engine: str = "offline"
    summary_hi: str | None = None


# What Claude is asked to fill in (the server adds question/policy/engine).
CLAUDE_TOOL = {
    "name": "record_eligibility",
    "description": "Record the coverage verdict for the question, using only the clauses provided.",
    "input_schema": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["yes", "no", "unclear", "not_in_document"]},
            "summary": {"type": "string"},
            "summary_hi": {"type": ["string", "null"],
                           "description": "the summary in Hindi, only if asked for"},
            "covering_clause_id": {"type": ["string", "null"]},
            "exclusion_clause_ids": {"type": "array", "items": {"type": "string"}},
            "conditions": {"type": "array", "items": {"type": "string"}},
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        },
        "required": ["verdict", "summary", "covering_clause_id", "exclusion_clause_ids",
                     "conditions", "confidence"],
    },
}
