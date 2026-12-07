"""Metrics for the eval harness: precision/recall/F1, FDR, pairwise, cost/latency."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class Confusion:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def add(self, outcome: str) -> None:
        setattr(self, outcome.lower(), getattr(self, outcome.lower()) + 1)

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn


def prf(c: Confusion) -> Dict[str, float]:
    """Precision, recall, F1, FDR, accuracy from a confusion matrix."""
    precision = c.tp / (c.tp + c.fp) if (c.tp + c.fp) else 0.0
    recall = c.tp / (c.tp + c.fn) if (c.tp + c.fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fdr = c.fp / (c.tp + c.fp) if (c.tp + c.fp) else 0.0
    accuracy = (c.tp + c.tn) / c.total if c.total else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fdr": round(fdr, 4),
        "accuracy": round(accuracy, 4),
    }


@dataclass
class DetectorMetrics:
    name: str
    confusion: Confusion = field(default_factory=Confusion)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    total_loc: int = 0
    # Pairwise (for PrimeVul/PairVul): a pair is correct iff the vuln member is
    # TP and its patched twin is TN.
    pairs_total: int = 0
    pairs_correct: int = 0

    def report(self) -> Dict[str, Any]:
        scores = prf(self.confusion)
        kloc = self.total_loc / 1000.0 if self.total_loc else 0.0
        scores.update({
            "tp": self.confusion.tp,
            "fp": self.confusion.fp,
            "fn": self.confusion.fn,
            "tn": self.confusion.tn,
            "latency_ms": round(self.latency_ms, 2),
            "latency_ms_per_kloc": round(self.latency_ms / kloc, 2) if kloc else 0.0,
            "cost_usd": round(self.cost_usd, 6),
            "cost_usd_per_kloc": round(self.cost_usd / kloc, 6) if kloc else 0.0,
            "kloc": round(kloc, 3),
        })
        if self.pairs_total:
            scores["pairwise_accuracy"] = round(self.pairs_correct / self.pairs_total, 4)
            scores["pairs_total"] = self.pairs_total
            scores["pairs_correct"] = self.pairs_correct
        return scores
