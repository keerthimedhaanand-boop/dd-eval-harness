"""Store the current heuristic-judge scores as the CI baseline."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ddeval.data import load_jsonl  # noqa: E402
from ddeval.evaluate import evaluate, review_queue, summarise  # noqa: E402
from ddeval.judges import HeuristicJudge  # noqa: E402

recs = load_jsonl(ROOT / "data" / "golden" / "v1" / "golden.jsonl")
rows = evaluate(recs, HeuristicJudge())
s = summarise(recs, rows, review_queue(rows, 0.10))
base = {"records": s["records"], "sentences": s["sentences"],
        "agreement": s["judge_vs_human"]["agreement"],
        "hallucination_recall": s["judge_vs_human"]["hallucination_detection"]["recall"],
        "groundedness": s["judge"]["groundedness"]}
out = ROOT / "baselines" / "heuristic.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(base, indent=2) + "\n")
print(json.dumps(base, indent=2))
