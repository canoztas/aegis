"""Ground-truth matching for the eval harness.

Reuses the consensus engine's line-overlap (±5) and CWE-family normalization so a
finding is credited against ground truth the same way findings are clustered —
no separate, divergent matching logic.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from aegis.consensus.engine import ConsensusEngine
from aegis.eval.schema import EvalSample


def finding_fields(finding: Any) -> Tuple[str, int, int, Optional[str]]:
    """Normalize a Finding / FindingCandidate / dict to (file, start, end, cwe)."""
    if isinstance(finding, dict):
        file = finding.get("file") or finding.get("file_path") or ""
        start = finding.get("start_line", finding.get("line_start", 0)) or 0
        end = finding.get("end_line", finding.get("line_end", start)) or start
        cwe = finding.get("cwe")
    else:
        file = getattr(finding, "file", None) or getattr(finding, "file_path", None) or ""
        start = getattr(finding, "start_line", None)
        if start is None:
            start = getattr(finding, "line_start", 0)
        end = getattr(finding, "end_line", None)
        if end is None:
            end = getattr(finding, "line_end", start)
        cwe = getattr(finding, "cwe", None)
    return file, int(start or 0), int(end or start or 0), cwe


def finding_hits_sample(finding: Any, sample: EvalSample, require_cwe: bool = True) -> bool:
    """True if a finding localizes to the sample's vulnerable region (+CWE family).

    Falls back to detection-level (any finding hits) when the sample has no
    line-level ground truth.
    """
    _file, start, end, cwe = finding_fields(finding)

    # CWE-family gate (only when both sides declare a CWE).
    if require_cwe and sample.cwe and cwe:
        if ConsensusEngine._normalize_cwe(cwe) != ConsensusEngine._normalize_cwe(sample.cwe):
            return False

    if not sample.vuln_lines:
        return True  # no line-level ground truth -> detection-level credit

    for vline in sample.vuln_lines:
        if ConsensusEngine._line_ranges_overlap(start, end, vline, vline):
            return True
    return False


def classify_sample(
    findings, sample: EvalSample, strict: bool = False, require_cwe: bool = True
) -> str:
    """Return 'TP' | 'FP' | 'FN' | 'TN' for a predictor's findings on a sample.

    detection mode (strict=False): predicted-positive = any finding.
    localization mode (strict=True): a vuln sample is TP only if a finding hits
    its vulnerable line/CWE; otherwise it is a miss (FN).
    """
    predicted = len(findings) > 0
    if sample.is_vuln:
        if not predicted:
            return "FN"
        if strict:
            return "TP" if any(finding_hits_sample(f, sample, require_cwe) for f in findings) else "FN"
        return "TP"
    # safe sample
    return "FP" if predicted else "TN"
