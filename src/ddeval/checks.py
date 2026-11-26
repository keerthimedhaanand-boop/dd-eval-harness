"""Layer 1: fast, deterministic citation checks.

These run before any judge. A sentence that fails here is marked
hallucinated without spending an LLM call.
"""
from __future__ import annotations

from .data import Record, Sentence


def citation_issues(rec: Record, s: Sentence) -> list[str]:
    issues = []
    if not s.citations:
        issues.append("no_citation")
    missing = [c for c in s.citations if c not in rec.sources]
    if missing:
        issues.append("missing_source:" + ",".join(missing))
    wrong = [c for c in s.citations if c in rec.sources
             and rec.sources[c].get("entity_id") != rec.subject_id]
    if wrong:
        # Cited a source about a different entity, e.g. a namesake.
        issues.append("wrong_entity:" + ",".join(wrong))
    return issues
