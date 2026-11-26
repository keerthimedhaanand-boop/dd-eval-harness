"""Command line.

  python -m ddeval.cli eval --data data/golden/v1/golden.jsonl --judge heuristic
  python -m ddeval.cli eval --judge gemini:gemini-2.0-flash
  python -m ddeval.cli generate --prompt prompts/v1.txt --gen gemini:gemini-2.0-flash
  python -m ddeval.cli eval --data outputs/v1.jsonl --judge gemini:gemini-2.0-flash
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import load_jsonl
from .evaluate import evaluate, review_queue, summarise, write_outputs
from .judges import make_judge


def cmd_eval(a) -> None:
    records = load_jsonl(a.data)
    if a.limit:
        records = records[: a.limit]
    judge = make_judge(a.judge)
    rows = evaluate(records, judge)
    review = review_queue(rows, a.review_frac)
    summary = summarise(records, rows, review)
    summary.update({"data": str(a.data), "judge_name": judge.name})
    out = Path(a.out) / Path(a.data).stem / judge.name.replace(":", "_")
    write_outputs(out, rows, review, summary)
    print(json.dumps(summary, indent=2))
    print(f"\nresults -> {out}")


def cmd_generate(a) -> None:
    from .generate import generate
    generate(a.data, a.prompt, a.gen, a.out, a.limit)


def main() -> None:
    p = argparse.ArgumentParser(prog="ddeval")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="evaluate summaries")
    e.add_argument("--data", default="data/golden/v1/golden.jsonl")
    e.add_argument("--judge", default="heuristic", help="'heuristic' or provider:model")
    e.add_argument("--review-frac", type=float, default=0.10)
    e.add_argument("--out", default="results")
    e.add_argument("--limit", type=int, default=0)
    e.set_defaults(fn=cmd_eval)
    g = sub.add_parser("generate", help="write summaries with an LLM from golden sources")
    g.add_argument("--data", default="data/golden/v1/golden.jsonl")
    g.add_argument("--prompt", required=True)
    g.add_argument("--gen", required=True, help="provider:model")
    g.add_argument("--out", default="outputs")
    g.add_argument("--limit", type=int, default=0)
    g.set_defaults(fn=cmd_generate)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
