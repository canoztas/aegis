"""Cascade presets — the cost-default "symbolic filter -> LLM escalation" wiring.

Step 4 makes cascade the cost default: cheap symbolic detectors (Semgrep, and
later Joern/CodeQL) run over ALL files in pass 1; only files they flag escalate
to the expensive LLM detectors (GPTScan/LLMxCPG/IRIS/Vul-RAG) in pass 2. Pass 2
can use ``weighted_vote`` (context-grounded lanes weighted higher) or ``judge``
(the citation/guard adjudicator) as the final strategy.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from aegis.consensus.cascade import CascadeConfig


def build_cost_default_cascade(
    symbolic_models: List[str],
    llm_models: List[str],
    *,
    pass2_strategy: Optional[str] = None,
    pass2_judge_model_id: Optional[str] = None,
    min_severity: str = "low",
    min_confidence: float = 0.0,
    flag_any_finding: bool = True,
    inject_pass1_context: bool = True,
) -> Dict[str, Any]:
    """Build a cascade config dict: symbolic pass 1 gates LLM pass 2.

    pass2_strategy defaults to ``judge`` when a judge model is supplied (final
    adjudication with the citation/guard gate), else ``weighted_vote`` (so
    context-grounded lanes weigh more). Symbolic hits are injected into pass-2
    prompts by default.
    """
    if pass2_strategy is None:
        pass2_strategy = "judge" if pass2_judge_model_id else "weighted_vote"

    config = CascadeConfig(
        pass1_models=list(symbolic_models),
        pass2_models=list(llm_models),
        pass1_strategy="union",
        pass2_strategy=pass2_strategy,
        pass1_judge_model_id=None,
        pass2_judge_model_id=pass2_judge_model_id,
        min_severity=min_severity,
        min_confidence=min_confidence,
        flag_any_finding=flag_any_finding,
        inject_pass1_context=inject_pass1_context,
    )
    return config.to_dict()


# Tool ids that count as cheap symbolic detectors (cascade pass 1) vs the
# expensive LLM detectors (pass 2).
SYMBOLIC_TOOL_IDS = {"semgrep", "joern", "codeql"}
LLM_DETECTOR_TOOL_IDS = {"gptscan", "llmxcpg", "iris", "vulrag"}


def build_cost_default_cascade_from_registry(
    registry: Any,
    *,
    pass2_judge_model_id: Optional[str] = None,
    enabled_only: bool = True,
) -> Optional[Dict[str, Any]]:
    """Auto-partition registered detectors into the cost-default cascade.

    Symbolic tools (semgrep/joern/codeql) become pass 1; LLM detectors
    (gptscan/llmxcpg/iris/vulrag) become pass 2. Returns a cascade config dict,
    or ``None`` if either lane is empty (caller should fall back to a flat
    strategy). Honors per-detector config flags when ``enabled_only``.
    """
    from aegis.detectors.flags import is_detector_enabled
    from aegis.models.schema import ModelStatus

    status = ModelStatus.REGISTERED if enabled_only else None
    symbolic: List[str] = []
    llm: List[str] = []
    for model in registry.list_models(status=status):
        if enabled_only and not is_detector_enabled(model):
            continue
        tool_id = (model.settings or {}).get("tool_id", "")
        if tool_id in SYMBOLIC_TOOL_IDS:
            symbolic.append(model.model_id)
        elif tool_id in LLM_DETECTOR_TOOL_IDS:
            llm.append(model.model_id)

    if not symbolic or not llm:
        return None
    return build_cost_default_cascade(
        symbolic, llm, pass2_judge_model_id=pass2_judge_model_id
    )
