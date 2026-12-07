"""Vul-RAG offline knowledge-base construction.

Distills each CVE pair (vulnerable code + patched code + description) into a
structured knowledge item (functional semantics / vulnerability cause+trigger /
fixing solution), matching the schema consumed by
``aegis.retrieval.vulrag_service``. This is the offline half of Vul-RAG; the LLM
call goes through an Aegis lane (constraint a). Run it to build/extend a KB, then
point the detector at the output via ``kb_path``.

Skeleton note: upstream uses a 4-prompt chain (purpose / functions / analysis /
extraction); here they are folded into one structured-JSON extraction prompt,
which is enough to produce a valid, retrievable KB. Split it further for closer
parity if desired.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from aegis.tools.llm_lane import call_llm  # module-level for test monkeypatching

KB_SYSTEM_PROMPT = (
    "You distill a known vulnerability (a vulnerable function, its patched "
    "version, and a description) into abstract, reusable knowledge. Abstract away "
    "concrete resource names so the knowledge generalizes. Output ONLY JSON."
)

KB_EXTRACT_PROMPT = """Given the vulnerable and patched versions of a function and the CVE
description, produce a JSON object with EXACTLY these keys:
{{
  "functional_semantics": "<one/two sentences: what the function does>",
  "vulnerability_cause_description": "<why the vulnerable version is unsafe>",
  "trigger_condition": "<what an attacker must control/do to trigger it>",
  "specific_code_behavior": "<the concrete unsafe code behavior, resource-abstracted>",
  "solution": "<what the patch does that makes it safe>"
}}

CVE DESCRIPTION: {description}

VULNERABLE CODE:
```
{code_before}
```

PATCHED CODE:
```
{code_after}
```

Return ONLY the JSON object."""


def _extract_json(raw: str) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start = raw.find("{")
        end = raw.rfind("}")
        candidate = raw[start:end + 1] if start != -1 and end > start else None
    if not candidate:
        return None
    try:
        data = json.loads(candidate)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def build_knowledge_item(
    pair: Dict[str, Any], llm_model_id: str, default_cwe: str = "CWE-000"
) -> Optional[Dict[str, Any]]:
    """Distill one CVE pair into a KB item dict (None if the LLM output is unusable)."""
    prompt = KB_EXTRACT_PROMPT.format(
        description=pair.get("cve_description", pair.get("description", "")),
        code_before=str(pair.get("code_before", ""))[:6000],
        code_after=str(pair.get("code_after", ""))[:6000],
    )
    raw = call_llm(llm_model_id, prompt, system_prompt=KB_SYSTEM_PROMPT)
    data = _extract_json(raw)
    if not data or not (data.get("vulnerability_cause_description") or data.get("functional_semantics")):
        return None
    return {
        "cwe": pair.get("cwe", default_cwe),
        "cve": pair.get("cve", pair.get("source", "")),
        "severity": pair.get("severity", "high"),
        "functional_semantics": data.get("functional_semantics", ""),
        "vulnerability_cause_description": data.get("vulnerability_cause_description", ""),
        "trigger_condition": data.get("trigger_condition", ""),
        "specific_code_behavior": data.get("specific_code_behavior", ""),
        "solution": data.get("solution", ""),
        "code_before": pair.get("code_before", ""),
        "code_after": pair.get("code_after", ""),
    }


def build_kb(
    pairs: List[Dict[str, Any]],
    llm_model_id: str,
    out_path: Optional[str] = None,
    default_cwe: str = "CWE-000",
) -> List[Dict[str, Any]]:
    """Distill many CVE pairs into KB items; optionally write them to ``out_path`` (JSON)."""
    items: List[Dict[str, Any]] = []
    for pair in pairs:
        try:
            item = build_knowledge_item(pair, llm_model_id, default_cwe=default_cwe)
        except Exception:
            item = None
        if item:
            items.append(item)
    if out_path:
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(items, fh, indent=2)
    return items
