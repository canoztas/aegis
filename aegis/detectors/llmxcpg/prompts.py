"""Prompts + parsing for LLMxCPG (query generation + slice classification).

Ported in spirit from qcri/llmxcpg's prompts/{query,detect}_system_prompt.txt
(language-agnostic role prompts). The bespoke upstream model client is NOT used —
generation is routed through Aegis lanes via call_llm.
"""

from __future__ import annotations

import json
import re
from typing import List

QUERY_SYSTEM_PROMPT = (
    "You are an expert in Joern CPGQL. Given source code, design precise CPGQL "
    "traversals that follow data and control flow from attacker-controlled "
    "sources to dangerous sinks. The FINAL query MUST use reachableByFlows to "
    "surface source->sink vulnerable paths. Respond with ONLY a JSON object: "
    '{"queries": ["<cpgql-1>", "<cpgql-2>", ...]} and nothing else.'
)

CLASSIFY_SYSTEM_PROMPT = (
    "You are a vulnerability classifier. You are given a minimal code slice "
    "representing a source->sink data-flow path. Decide whether it is a real "
    "vulnerability. Answer with EXACTLY one word on the first line: VULNERABLE "
    "or BENIGN."
)

_VERDICT_RE = re.compile(r"\b(vulnerable|benign)\b", re.IGNORECASE)


def build_query_prompt(code: str, language: str) -> str:
    return (
        f"Generate CPGQL queries to find vulnerabilities in this {language} code.\n\n"
        f"```{language}\n{code}\n```"
    )


def build_classify_prompt(slice_code: str, language: str) -> str:
    return (
        "Classify the following data-flow slice as VULNERABLE or BENIGN.\n\n"
        f"```{language}\n{slice_code}\n```"
    )


def parse_queries(raw: str) -> List[str]:
    """Extract the query list from the query-gen model output (robust to fences)."""
    if not raw:
        return []
    # Try direct JSON, then a braced blob.
    for candidate in (raw, _first_json_object(raw)):
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        queries = data.get("queries") if isinstance(data, dict) else None
        if isinstance(queries, list):
            return [str(q) for q in queries if str(q).strip()]
    return []


def parse_verdict(raw: str) -> bool:
    """True iff the classifier said VULNERABLE."""
    if not raw:
        return False
    match = _VERDICT_RE.search(raw)
    return bool(match) and match.group(1).lower() == "vulnerable"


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
