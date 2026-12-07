"""Register the symbolic engines and neurosymbolic detectors as ModelRecords.

Each is a ``TOOL_ML`` model backed by a ``ToolPlugin`` and gated by an
``AEGIS_ENABLE_<NAME>`` env flag (default OFF, per constraint c). Call
:func:`register_builtin_detectors` after the database is initialized to make them
selectable in a scan (they still won't run unless their flag is set).

New detectors (GPTScan, LLMxCPG, IRIS, Vul-RAG) append their spec here as they
land, so this is the single place that describes how each detector is wired.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from aegis.models.registry import ModelRegistryV2
from aegis.models.schema import ModelRole, ModelType


# Each spec becomes one registered ModelRecord. ``project`` granularity routes it
# through the whole-repo path; ``config_flag`` is the env var that enables it;
# ``lane`` classifies it for the cost-default cascade ("symbolic" = cheap pass-1
# filter, "llm" = expensive pass-2 escalation); ``weight`` feeds weighted_vote
# (context-grounded lanes weigh more than a raw pattern match).
DETECTOR_SPECS: List[Dict[str, Any]] = [
    {
        "model_id": "tool:semgrep",
        "tool_id": "semgrep",
        "display_name": "Semgrep (symbolic)",
        "roles": [ModelRole.TRIAGE, ModelRole.DEEP_SCAN],
        "config_flag": "AEGIS_ENABLE_SEMGREP",
        "lane": "symbolic",
        "settings": {"granularity": "project", "timeout": 600, "weight": 1.0},
    },
    {
        "model_id": "detector:gptscan",
        "tool_id": "gptscan",
        "display_name": "GPTScan (scenario/property + static confirm)",
        "roles": [ModelRole.DEEP_SCAN],
        "config_flag": "AEGIS_ENABLE_GPTSCAN",
        "lane": "llm",
        # llm_model_id must be set to a registered LLM lane at deploy time; the
        # scan can also override it via settings. require_llm keeps it honest.
        "settings": {
            "granularity": "project",
            "timeout": 900,
            "require_llm": True,
            "llm_model_id": None,
            "weight": 1.5,
        },
    },
    {
        "model_id": "detector:vulrag",
        "tool_id": "vulrag",
        "display_name": "Vul-RAG (knowledge-retrieval augmented)",
        "roles": [ModelRole.DEEP_SCAN],
        "config_flag": "AEGIS_ENABLE_VULRAG",
        "lane": "llm",
        # Per-chunk (function-level) lane; needs an LLM lane for the YES/NO judgement.
        # Context-grounded (retrieval) -> weighted higher than a bare LLM opinion.
        "settings": {
            "timeout": 600,
            "llm_model_id": None,
            "retrieval_top_k": 20,
            "max_knowledge": 3,
            "retrieve_by_code": True,
            "weight": 2.0,
        },
    },
    {
        "model_id": "detector:llmxcpg",
        "tool_id": "llmxcpg",
        "display_name": "LLMxCPG (CPGQL query-gen + Joern slice + classify)",
        "roles": [ModelRole.DEEP_SCAN],
        "config_flag": "AEGIS_ENABLE_LLMXCPG",
        "lane": "llm",
        # Whole-repo (needs a Joern CPG). Context-grounded (CPG slice) -> weighted high.
        "settings": {
            "granularity": "project",
            "timeout": 1200,
            "llm_model_id": None,
            "classify_model_id": None,
            "default_cwe": "CWE-000",
            "weight": 2.0,
        },
    },
    {
        "model_id": "detector:iris",
        "tool_id": "iris",
        "display_name": "IRIS (LLM taint specs + static taint + FP filter)",
        "roles": [ModelRole.DEEP_SCAN],
        "config_flag": "AEGIS_ENABLE_IRIS",
        "lane": "llm",
        # Whole-repo taint. CodeQL for supported langs; Semgrep fallback for PHP.
        "settings": {
            "granularity": "project",
            "timeout": 1800,
            "llm_model_id": None,
            "fp_filter_model_id": None,
            "cwe": "CWE-000",
            "require_fp_filter": True,
            "weight": 2.0,
        },
    },
]


def detector_ids_by_lane(lane: str) -> List[str]:
    """Return registered detector model_ids classified into a given lane.

    Used by the cost-default cascade to split symbolic (pass-1 filter) from LLM
    (pass-2 escalation) detectors.
    """
    return [spec["model_id"] for spec in DETECTOR_SPECS if spec.get("lane") == lane]


def register_builtin_detectors(registry: Optional[ModelRegistryV2] = None) -> List[str]:
    """Register all detector specs; return the list of registered model_ids.

    Idempotent: ``register_model`` upserts by ``model_id``. Detectors are stored
    with ``enabled=False`` so they stay dormant until their env flag flips them on
    (or a scan explicitly enables them).
    """
    registry = registry or ModelRegistryV2()
    registered: List[str] = []
    for spec in DETECTOR_SPECS:
        settings: Dict[str, Any] = {
            "tool_id": spec["tool_id"],
            "config_flag": spec["config_flag"],
            "enabled": False,
        }
        settings.update(spec.get("settings", {}))
        registry.register_model(
            model_id=spec["model_id"],
            model_type=ModelType.TOOL_ML,
            provider_id="tool_ml",
            model_name=spec["tool_id"],
            display_name=spec["display_name"],
            roles=spec["roles"],
            parser_id="tool_result",
            settings=settings,
        )
        registered.append(spec["model_id"])
    return registered
