"""Common data types for the eval harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional


@dataclass
class EvalSample:
    """One benchmark example (typically a function).

    label: "vuln" or "safe". For pairwise datasets (PrimeVul/PairVul), a vulnerable
    example and its patched twin share a ``pair_id``.
    """
    id: str
    code: str
    language: str
    label: str  # "vuln" | "safe"
    file: str = "sample"
    vuln_lines: List[int] = field(default_factory=list)
    cwe: Optional[str] = None
    pair_id: Optional[str] = None

    @property
    def is_vuln(self) -> bool:
        return self.label == "vuln"

    @property
    def loc(self) -> int:
        return max(1, self.code.count("\n") + 1)


@dataclass
class PredictResult:
    """A detector's output for one sample."""
    findings: List[Any] = field(default_factory=list)  # Finding / FindingCandidate / dict
    latency_ms: float = 0.0
    cost_usd: float = 0.0


# A predictor maps a sample to a PredictResult.
Predictor = Callable[[EvalSample], PredictResult]
