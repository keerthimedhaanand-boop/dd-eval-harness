"""Have an LLM write summaries from the golden sources, one prompt version at a time.

The output file uses the golden schema without human labels, so it can be
scored with `ddeval eval --data outputs/<version>.jsonl --judge ...`.
Replies are cached, so a run can be split across days on a free API tier.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .data import load_jsonl
from .judges import call_llm


def split_sentences(text: str) -> list[dict]:
    out = []
    for part in re.split(r"(?<=[.!?])\s+", text.strip()):
        cites = re.findall(r"\[(S\d+)\]", part)
        clean = re.sub(r"\s*\[S\d+\]", "", part).strip()
        if clean:
            out.append({"text": clean, "citations": cites})
    return out


def generate(data: str, prompt_path: str, spec: str, out_dir: str, limit: int = 0) -> Path:
    provider, model = spec.split(":", 1)
    template = Path(prompt_path).read_text()
    version = Path(prompt_path).stem
    cache = Path(".cache/generate")
    cache.mkdir(parents=True, exist_ok=True)
    records = load_jsonl(data)
    if limit:
        records = records[:limit]
    out = Path(out_dir) / f"{version}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            sources = "\n".join(f"[{s['id']}] {s['text']}" for s in rec.sources.values())
            prompt = template.format(subject=rec.subject_name, sources=sources)
            key = hashlib.sha256(f"{spec}\n{prompt}".encode()).hexdigest()[:24]
            cf = cache / f"{key}.json"
            if cf.exists():
                text = json.loads(cf.read_text())["reply"]
            else:
                text = call_llm(provider, model, prompt)
                cf.write_text(json.dumps({"reply": text}))
            row = {"id": rec.id, "subject": {"entity_id": rec.subject_id, "name": rec.subject_name},
                   "sources": list(rec.sources.values()), "summary": split_sentences(text)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} summaries -> {out}")
    return out
