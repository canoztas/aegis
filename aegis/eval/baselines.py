"""Baseline predictors for the eval harness: code-metrics and raw-Semgrep."""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional

from aegis.eval.schema import EvalSample, PredictResult

# Risk-token heuristic for the trivial code-metrics baseline.
_RISK_TOKENS = [
    "mysqli_query", "->query(", "->exec(", "unserialize(", "system(", "exec(",
    "shell_exec(", "passthru(", "eval(", "popen(", "$_GET", "$_POST", "$_REQUEST",
    "$_COOKIE", "Runtime.getRuntime", "ProcessBuilder", "Statement", "os.system",
    "subprocess", "pickle.loads",
]


def code_metrics_predictor(threshold: int = 2) -> Callable[[EvalSample], PredictResult]:
    """A trivial non-LLM/non-symbolic baseline: flag by risk-token density.

    Emits a single finding when the count of risky tokens meets ``threshold``.
    Deliberately weak — it establishes the "dumb heuristic" floor for ablation.
    """
    def predict(sample: EvalSample) -> PredictResult:
        t0 = time.perf_counter()
        score = sum(sample.code.count(tok) for tok in _RISK_TOKENS)
        findings: List[Dict[str, Any]] = []
        if score >= threshold:
            findings.append({
                "file": sample.file, "start_line": 1, "end_line": sample.loc,
                "cwe": sample.cwe or "CWE-000", "severity": "medium", "confidence": 0.3,
            })
        return PredictResult(findings=findings, latency_ms=(time.perf_counter() - t0) * 1000)

    return predict


def raw_semgrep_predictor(
    semgrep_rules: Optional[str] = None, config: Optional[Dict[str, Any]] = None
) -> Callable[[EvalSample], PredictResult]:
    """Raw-Semgrep baseline (no LLM): run Semgrep rules on each sample's code.

    Returns an all-empty predictor if Semgrep is unavailable (so the harness
    still runs; the baseline simply scores zero).
    """
    from aegis.tools.builtin.semgrep_tool import SemgrepTool

    available = SemgrepTool.is_available(config)
    tool = SemgrepTool() if available else None
    base_cfg = dict(config or {})
    if semgrep_rules:
        base_cfg["semgrep_rules"] = semgrep_rules

    def predict(sample: EvalSample) -> PredictResult:
        if not tool:
            return PredictResult(findings=[])
        t0 = time.perf_counter()
        ext = {"php": ".php", "c": ".c", "cpp": ".cpp", "java": ".java",
               "python": ".py", "javascript": ".js", "typescript": ".ts"}.get(sample.language, ".txt")
        result = tool.analyze_snippet(
            sample.code,
            {"file_path": sample.file + ext, "line_start": 1},
            base_cfg,
        )
        return PredictResult(
            findings=list(result.findings),
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    return predict
