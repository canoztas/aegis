"""Prompts + parsing for IRIS (LLM spec-mining + LLM post-hoc FP filter).

Ported in spirit from iris-sast/iris src/prompts.py (API labelling + post-hoc
filter). Upstream's own model clients are dropped; calls go through Aegis lanes.
"""

from __future__ import annotations

import json
import re
from typing import Dict, List

SPEC_MINING_SYSTEM_PROMPT = (
    "You are a taint-analysis expert. For the given code and CWE, identify which "
    "APIs act as taint SOURCES (attacker-controlled input), which act as SINKS "
    "(dangerous operations), and which are taint PROPAGATORS. Respond with ONLY "
    'a JSON object: {"sources": [...], "sinks": [...], "taint_props": [...]}. '
    "Use concrete API/function names or method names as they appear in the language."
)

FP_FILTER_SYSTEM_PROMPT = (
    "You are reviewing a static taint-analysis result. Given a source->sink data "
    "flow, decide whether it is a REAL vulnerability or a FALSE_POSITIVE "
    "(e.g. the input is validated/sanitized on the path, or is not attacker "
    "controlled). Answer with EXACTLY one of: <verdict>REAL</verdict> or "
    "<verdict>FALSE_POSITIVE</verdict>, then a one-line REASON."
)

_SPEC_KEYS = ("sources", "sinks", "taint_props")
_VERDICT_RE = re.compile(r"<verdict>\s*(real|false_positive)\s*</verdict>", re.IGNORECASE)


def build_spec_mining_prompt(code: str, cwe: str, language: str) -> str:
    return (
        f"CWE under analysis: {cwe}\n\n"
        f"Identify taint sources, sinks, and propagators in this {language} code.\n\n"
        f"```{language}\n{code}\n```"
    )


def build_fp_filter_prompt(source_snippet: str, sink_snippet: str, cwe: str, language: str) -> str:
    return (
        f"CWE: {cwe}\n"
        f"SOURCE:\n```{language}\n{source_snippet}\n```\n"
        f"SINK:\n```{language}\n{sink_snippet}\n```\n"
        "Is the flow from SOURCE to SINK a real vulnerability?"
    )


def parse_specs(raw: str) -> Dict[str, List[str]]:
    """Parse mined source/sink/taint-prop specs from the LLM output."""
    result = {k: [] for k in _SPEC_KEYS}
    if not raw:
        return result
    for candidate in (raw, _first_json_object(raw)):
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, dict):
            for key in _SPEC_KEYS:
                vals = data.get(key)
                if isinstance(vals, list):
                    result[key] = [str(v).strip() for v in vals if str(v).strip()]
            return result
    return result


def parse_fp_verdict(raw: str) -> bool:
    """True iff the finding survives the FP filter (REAL)."""
    if not raw:
        return False
    match = _VERDICT_RE.search(raw)
    if match:
        return match.group(1).lower() == "real"
    lowered = raw.lower()
    if "false_positive" in lowered or "false positive" in lowered:
        return False
    return "real" in lowered


def _first_json_object(text: str) -> str:
    start = text.find("{")
    if start == -1:
        return ""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return ""
