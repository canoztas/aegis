"""Evaluation harness for the Aegis detector ensemble.

Runs detectors / consensus strategies / baselines over benchmark datasets
(PrimeVul pairwise, CWE-Bench-Java, PairVul) and reports precision / recall / F1,
FDR, and cost/latency per KLOC, plus per-detector and per-strategy ablation.
"""

from aegis.eval.schema import EvalSample, PredictResult, Predictor
from aegis.eval.metrics import Confusion, DetectorMetrics, prf
from aegis.eval.harness import evaluate, ensemble_predictor

__all__ = [
    "EvalSample",
    "PredictResult",
    "Predictor",
    "Confusion",
    "DetectorMetrics",
    "prf",
    "evaluate",
    "ensemble_predictor",
]
