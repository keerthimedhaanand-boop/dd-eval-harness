"""Run the three evaluation layers over a set of summaries.

Layer 1  citation checks (checks.py)
Layer 2  judge: heuristic or LLM-as-judge (judges.py)
Layer 3  human review queue: the least-confident share of verdicts
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .checks import citation_issues
from .data import SOURCE_QUALITY, Record
from .metrics import cohen_kappa, detection_scores, rate


@dataclass
class Row:
    record_id: str
    sid: str
    text: str
    citations: list[str]
    layer1_issues: list[str]
    verdict: str
    confidence: float
    reason: str
    decided_by: str
    human_label: str | None
    error_type: str | None


def evaluate(records: list[Record], judge) -> list[Row]:
    rows = []
    for rec in records:
        for s in rec.summary:
            issues = citation_issues(rec, s)
            if issues:
                v, c, why, by = "hallucinated", 0.99, "; ".join(issues), "layer1"
            else:
                out = judge.judge(rec, s)
                v, c, why, by = out.verdict, out.confidence, out.reason, judge.name
            rows.append(Row(rec.id, s.sid, s.text, s.citations, issues, v, round(c, 3), why, by,
                            s.label, s.error_type))
    return rows


def review_queue(rows: list[Row], frac: float) -> list[Row]:
    k = max(1, round(len(rows) * frac)) if rows else 0
    return sorted(rows, key=lambda r: (r.confidence, r.sid))[:k]


def summarise(records: list[Record], rows: list[Row], review: list[Row]) -> dict:
    by_sid = {r.sid: r for r in rows}
    sents = [(rec, s) for rec in records for s in rec.summary]
    judged = [by_sid[s.sid].verdict for _, s in sents]

    ent_ok = [all(rec.sources[c].get("entity_id") == rec.subject_id
                  for c in s.citations if c in rec.sources) for rec, s in sents]
    weights = [SOURCE_QUALITY.get(rec.sources[c]["type"], 0.5)
               for rec, s in sents for c in s.citations if c in rec.sources]

    out = {
        "records": len(records),
        "sentences": len(sents),
        "judge": {
            "groundedness": round(rate([v == "grounded" for v in judged]), 4),
            "hallucination_rate": round(rate([v == "hallucinated" for v in judged]), 4),
        },
        "entity_resolution_accuracy": round(rate(ent_ok), 4),
        "source_quality": round(sum(weights) / len(weights), 4) if weights else 0.0,
        "human_review": {"queued": len(review), "share": round(len(review) / max(len(rows), 1), 4)},
    }

    human = [s.label for _, s in sents]
    if all(h is not None for h in human):
        agree = rate([h == j for h, j in zip(human, judged)])
        # After layer 3: reviewers fix the queued sentences.
        queued = {r.sid for r in review}
        after = [h if s.sid in queued else j for (_, s), h, j in zip(sents, human, judged)]
        out["human_labels"] = {
            "groundedness": round(rate([h == "grounded" for h in human]), 4),
            "hallucination_rate": round(rate([h == "hallucinated" for h in human]), 4),
        }
        out["judge_vs_human"] = {
            "agreement": round(agree, 4),
            "cohen_kappa": round(cohen_kappa(human, judged), 4),
            "hallucination_detection": detection_scores(human, judged),
        }
        out["after_human_review"] = {
            "agreement": round(rate([h == a for h, a in zip(human, after)]), 4),
            "cohen_kappa": round(cohen_kappa(human, after), 4),
            "hallucination_detection": detection_scores(human, after),
        }
        by_type: dict[str, list[bool]] = {}
        for (_, s), j in zip(sents, judged):
            if s.error_type:
                by_type.setdefault(s.error_type, []).append(j == "hallucinated")
        out["caught_by_error_type"] = {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_type.items())}
    return out


def write_outputs(out_dir: str | Path, rows: list[Row], review: list[Row], summary: dict) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "verdicts.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    with (out / "review_queue.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sid", "sentence", "citations", "judge_verdict", "confidence", "reason", "reviewer_label"])
        for r in review:
            w.writerow([r.sid, r.text, " ".join(r.citations), r.verdict, r.confidence, r.reason, ""])
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
