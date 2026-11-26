"""Regression gate: CI fails if evaluation quality drops below the stored baseline.

Baselines live in baselines/<judge>.json. After a deliberate improvement,
refresh with:  python scripts/update_baseline.py
"""
import json
from pathlib import Path

from ddeval.data import load_jsonl
from ddeval.evaluate import evaluate, review_queue, summarise
from ddeval.judges import HeuristicJudge

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "data" / "golden" / "v1" / "golden.jsonl"
BASELINE = json.loads((ROOT / "baselines" / "heuristic.json").read_text())
MAX_DROP = 0.02   # 2 percentage points


def current():
    recs = load_jsonl(GOLDEN)
    rows = evaluate(recs, HeuristicJudge())
    return summarise(recs, rows, review_queue(rows, 0.10))


S = current()


def test_golden_dataset_unchanged():
    assert S["records"] == BASELINE["records"] and S["sentences"] == BASELINE["sentences"], \
        "golden set changed: bump the dataset version (data/golden/v2) instead of editing v1"


def test_judge_agreement_with_humans_has_not_dropped():
    assert S["judge_vs_human"]["agreement"] >= BASELINE["agreement"] - MAX_DROP


def test_hallucination_recall_has_not_dropped():
    got = S["judge_vs_human"]["hallucination_detection"]["recall"]
    assert got >= BASELINE["hallucination_recall"] - MAX_DROP


def test_groundedness_estimate_is_close_to_human_labels():
    # The judge should not drift away from the human groundedness figure.
    assert abs(S["judge"]["groundedness"] - S["human_labels"]["groundedness"]) <= MAX_DROP


def test_human_review_closes_the_gap():
    assert S["after_human_review"]["hallucination_detection"]["recall"] == 1.0
