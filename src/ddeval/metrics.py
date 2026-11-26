"""Quality metrics."""
from __future__ import annotations


def rate(xs: list[bool]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Agreement between two labellers, corrected for chance."""
    n = len(a)
    if n == 0:
        return 0.0
    labels = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def detection_scores(human: list[str], judge: list[str], positive: str = "hallucinated") -> dict:
    tp = sum(h == positive and j == positive for h, j in zip(human, judge))
    fp = sum(h != positive and j == positive for h, j in zip(human, judge))
    fn = sum(h == positive and j != positive for h, j in zip(human, judge))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
            "tp": tp, "fp": fp, "fn": fn}
