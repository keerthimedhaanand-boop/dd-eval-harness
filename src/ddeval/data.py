"""Loading golden records and model outputs."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

SOURCE_QUALITY = {"companies_house": 1.0, "regulator": 1.0, "national_news": 0.8,
                  "trade_press": 0.6, "company_website": 0.5, "blog": 0.3}


@dataclass
class Sentence:
    sid: str
    text: str
    citations: list[str]
    label: str | None = None          # human label: "grounded" / "hallucinated" (golden only)
    error_type: str | None = None


@dataclass
class Record:
    id: str
    subject_id: str
    subject_name: str
    sources: dict[str, dict]
    summary: list[Sentence] = field(default_factory=list)

    def cited_sources(self, s: Sentence) -> list[dict]:
        return [self.sources[c] for c in s.citations if c in self.sources]


def _to_record(raw: dict) -> Record:
    sents = [Sentence(sid=s.get("sid", f"{raw['id']}-{i + 1}"), text=s["text"],
                      citations=list(s.get("citations", [])), label=s.get("label"),
                      error_type=s.get("error_type"))
             for i, s in enumerate(raw["summary"])]
    return Record(id=raw["id"], subject_id=raw["subject"]["entity_id"],
                  subject_name=raw["subject"]["name"],
                  sources={src["id"]: src for src in raw["sources"]}, summary=sents)


def load_jsonl(path: str | Path) -> list[Record]:
    with open(path, encoding="utf-8") as f:
        return [_to_record(json.loads(line)) for line in f if line.strip()]
