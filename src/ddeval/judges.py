"""Layer 2: judges that decide whether a sentence is supported by its citations.

HeuristicJudge  free, offline, deterministic. Used in CI.
LLMJudge        rubric-based LLM-as-judge. Providers: gemini, anthropic, openai
                (any OpenAI-compatible endpoint, e.g. Groq or a local Ollama).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .data import Record, Sentence

RUBRIC = """You are checking one sentence from an AI-written due-diligence summary.
Judge it ONLY against the cited source text below. Do not use outside knowledge.

Rubric:
- grounded: every factual claim (names, places, dates, amounts, events, polarity) is
  stated in or directly implied by the cited sources. Reasonable rounding and
  paraphrase are fine.
- hallucinated: any claim is missing from the sources, contradicts them, or the
  sentence describes a different person or company.

Subject of the report: {subject}

Cited sources:
{sources}

Sentence: "{sentence}"

Reply with JSON only: {{"verdict": "grounded" or "hallucinated", "confidence": number 0-1, "reason": "short"}}"""


@dataclass
class Verdict:
    verdict: str          # "grounded" or "hallucinated"
    confidence: float     # 0-1, how sure the judge is
    reason: str


# --------------------------------------------------------------------- heuristic
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
CAP_RE = re.compile(r"\b[A-Z][A-Za-z]+\b")
SKIP = {"The", "Its", "In", "A", "An", "There", "It", "He", "She", "Ltd", "Reported", "Revenue",
        "Company", "Business"}
HEDGE = re.compile(r"\b(roughly|about|around|approximately|nearly|almost)\b", re.I)
NEGATION = re.compile(r"\b(never|no|not|none)\b", re.I)


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in NUM_RE.findall(text)}


def _names(text: str) -> list[str]:
    words = CAP_RE.findall(text)
    first = text.split()[0] if text.split() else ""
    return [w for w in words if w not in SKIP and not (w == first and w in SKIP)]


class HeuristicJudge:
    name = "heuristic"

    def judge(self, rec: Record, s: Sentence) -> Verdict:
        src = " ".join(x["text"] for x in rec.cited_sources(s))
        nums, names = _numbers(s.text), _names(s.text)
        src_nums = _numbers(src)
        missing_nums = sorted(nums - src_nums)
        if missing_nums and HEDGE.search(s.text):
            # "roughly £40 million" is fair for £39.6 million: allow 5% when hedged.
            vals = [float(x) for x in src_nums]
            missing_nums = [n for n in missing_nums
                            if not any(v and abs(float(n) - v) / v <= 0.05 for v in vals)]
        missing_names = sorted({n for n in names if n not in src})
        if missing_nums or missing_names:
            return Verdict("hallucinated", 0.9,
                           f"not in cited sources: {', '.join(missing_nums + missing_names)}")
        # Polarity: sentence denies something the source states (or the reverse).
        src_neg, sent_neg = bool(NEGATION.search(src)), bool(NEGATION.search(s.text))
        if "fined" in src and sent_neg:
            return Verdict("hallucinated", 0.85, "sentence negates an action stated in the source")
        if src_neg and "fined" in s.text:
            return Verdict("hallucinated", 0.85, "sentence asserts an action the source denies")
        checkable = len(nums) + len(names)
        if checkable == 0:
            return Verdict("grounded", 0.5, "no checkable names or numbers; needs a human look")
        return Verdict("grounded", min(0.6 + 0.1 * checkable, 0.95), "all names and numbers found")


# --------------------------------------------------------------------- LLM judge
def _post(url: str, headers: dict, body: dict, timeout: int = 60) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def call_llm(provider: str, model: str, prompt: str) -> str:
    """Send one prompt and return the text reply."""
    if provider == "gemini":
        key = os.environ["GEMINI_API_KEY"]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        out = _post(url, {"Content-Type": "application/json"},
                    {"contents": [{"parts": [{"text": prompt}]}],
                     "generationConfig": {"temperature": 0}})
        return out["candidates"][0]["content"]["parts"][0]["text"]
    if provider == "anthropic":
        out = _post("https://api.anthropic.com/v1/messages",
                    {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
                    {"model": model, "max_tokens": 300, "temperature": 0,
                     "messages": [{"role": "user", "content": prompt}]})
        return out["content"][0]["text"]
    if provider == "openai":   # OpenAI-compatible: Groq, Ollama, OpenAI
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        out = _post(f"{base}/chat/completions",
                    {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', 'none')}",
                     "Content-Type": "application/json"},
                    {"model": model, "temperature": 0,
                     "messages": [{"role": "user", "content": prompt}]})
        return out["choices"][0]["message"]["content"]
    raise ValueError(f"unknown provider {provider}")


def parse_verdict(text: str) -> Verdict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return Verdict("grounded", 0.0, "unparseable judge reply")
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return Verdict("grounded", 0.0, "unparseable judge reply")
    v = str(d.get("verdict", "")).lower()
    v = "hallucinated" if v.startswith("halluc") else "grounded"
    try:
        c = float(d.get("confidence", 0.5))
    except (TypeError, ValueError):
        c = 0.5
    return Verdict(v, max(0.0, min(1.0, c)), str(d.get("reason", ""))[:200])


class LLMJudge:
    def __init__(self, provider: str, model: str, cache_dir: str = ".cache/judge"):
        self.provider, self.model = provider, model
        self.name = f"llm:{provider}:{model}"
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)

    def prompt(self, rec: Record, s: Sentence) -> str:
        srcs = "\n".join(f"[{x['id']}] {x['text']}" for x in rec.cited_sources(s)) or "(none)"
        return RUBRIC.format(subject=rec.subject_name, sources=srcs, sentence=s.text)

    def judge(self, rec: Record, s: Sentence) -> Verdict:
        p = self.prompt(rec, s)
        key = hashlib.sha256(f"{self.name}\n{p}".encode()).hexdigest()[:24]
        f = self.cache / f"{key}.json"
        if f.exists():                      # re-runs are free and reproducible
            text = json.loads(f.read_text())["reply"]
        else:
            text = call_llm(self.provider, self.model, p)
            f.write_text(json.dumps({"reply": text}))
        return parse_verdict(text)


def make_judge(spec: str):
    """'heuristic' or 'provider:model', e.g. 'gemini:gemini-2.0-flash'."""
    if spec == "heuristic":
        return HeuristicJudge()
    provider, model = spec.split(":", 1)
    return LLMJudge(provider, model)
