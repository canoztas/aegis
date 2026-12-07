"""Eval harness: run predictors over samples, score per-detector and per-strategy."""

from __future__ import annotations

import hashlib
from typing import Any, Callable, Dict, List, Optional

from aegis.consensus.engine import ConsensusEngine
from aegis.data_models import Finding, ModelResponse
from aegis.eval.matching import classify_sample, finding_fields
from aegis.eval.metrics import DetectorMetrics
from aegis.eval.schema import EvalSample, PredictResult

_VALID_SEV = {"low", "medium", "high", "critical"}


def evaluate(
    samples: List[EvalSample],
    predictors: Dict[str, Callable[[EvalSample], PredictResult]],
    strict: bool = False,
    require_cwe: bool = True,
) -> Dict[str, DetectorMetrics]:
    """Score each named predictor over the samples.

    strict=True credits a vuln sample only when a finding localizes to its
    vulnerable line/CWE (localization); strict=False is detection-level
    (matches PrimeVul/PairVul function-level pairwise evaluation).
    """
    results = {name: DetectorMetrics(name=name) for name in predictors}
    pair_tracking: Dict[str, Dict[str, Dict[str, str]]] = {name: {} for name in predictors}

    for sample in samples:
        for name, fn in predictors.items():
            res = fn(sample)
            outcome = classify_sample(res.findings, sample, strict, require_cwe)
            metrics = results[name]
            metrics.confusion.add(outcome)
            metrics.latency_ms += res.latency_ms
            metrics.cost_usd += res.cost_usd
            metrics.total_loc += sample.loc
            if sample.pair_id:
                pair_tracking[name].setdefault(sample.pair_id, {})[sample.label] = outcome

    for name, pairs in pair_tracking.items():
        for outcomes in pairs.values():
            if "vuln" in outcomes and "safe" in outcomes:
                results[name].pairs_total += 1
                if outcomes["vuln"] == "TP" and outcomes["safe"] == "TN":
                    results[name].pairs_correct += 1

    return results


def report(results: Dict[str, DetectorMetrics]) -> Dict[str, Any]:
    """Flatten DetectorMetrics into a serializable report."""
    return {name: metrics.report() for name, metrics in results.items()}


def _to_finding(finding: Any, sample: EvalSample, model_id: str) -> Finding:
    """Normalize a predictor's finding into a core Finding for consensus."""
    file, start, end, cwe = finding_fields(finding)
    file = file or sample.file
    cwe = cwe or sample.cwe or "CWE-000"
    sev = getattr(finding, "severity", None)
    if sev is None and isinstance(finding, dict):
        sev = finding.get("severity")
    sev = sev if sev in _VALID_SEV else "medium"
    conf = getattr(finding, "confidence", None)
    if conf is None and isinstance(finding, dict):
        conf = finding.get("confidence")
    conf = float(conf) if conf is not None else 0.7
    fp = hashlib.sha1(f"{file}|{start}|{end}|{cwe}|{model_id}".encode()).hexdigest()
    return Finding(
        name=cwe, severity=sev, cwe=cwe, file=file,
        start_line=start, end_line=end or start, message="",
        confidence=conf, fingerprint=fp,
    )


def ensemble_predictor(
    detectors: Dict[str, Callable[[EvalSample], PredictResult]],
    strategy: str = "union",
    weights: Optional[Dict[str, float]] = None,
    judge_model: Any = None,
) -> Callable[[EvalSample], PredictResult]:
    """Build a predictor that runs all detectors and merges them under a strategy.

    Used for per-strategy ablation (union / majority_vote / weighted_vote / judge).
    """
    engine = ConsensusEngine()

    def predict(sample: EvalSample) -> PredictResult:
        responses: List[ModelResponse] = []
        latency = 0.0
        cost = 0.0
        for name, fn in detectors.items():
            res = fn(sample)
            latency += res.latency_ms
            cost += res.cost_usd
            findings = [_to_finding(f, sample, name) for f in res.findings]
            responses.append(ModelResponse(model_id=name, findings=findings))
        merged = engine.merge(
            responses, strategy=strategy, weights=weights or {}, judge_model=judge_model
        )
        return PredictResult(findings=merged, latency_ms=latency, cost_usd=cost)

    return predict
