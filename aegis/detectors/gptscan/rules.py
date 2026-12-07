"""GPTScan rule-pack schema + loader.

A rule pack is a declarative YAML file (ported from GPTScan's Solidity DSL to
PHP/C bug classes) describing one vulnerability type:

  - a natural-language ``scenario`` + ``property`` used for the LLM gate,
  - a cheap ``function_contain_any`` / ``function_not_contain_any`` keyword
    pre-filter, and
  - an inline ``semgrep`` ruleset used for static confirmation.

Only candidates that pass the LLM property check AND the static confirmation are
emitted (GPTScan's ~2/3 false-positive reduction).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml

_RULEPACK_DIR = os.path.join(os.path.dirname(__file__), "rulepacks")


@dataclass
class GPTScanRule:
    id: str
    cwe: str
    title: str
    languages: List[str]
    severity: str
    scenario: str
    property_question: str
    function_contain_any: List[str]
    function_not_contain_any: List[str]
    semgrep: Dict[str, Any]  # inline Semgrep ruleset ({"rules": [...]})
    recommendation: str = ""

    def keyword_candidate(self, code: str) -> bool:
        """Cheap pre-filter: include if any include-keyword present and no
        exclude-keyword present. Empty include list means always a candidate."""
        if self.function_not_contain_any and any(
            kw in code for kw in self.function_not_contain_any
        ):
            return False
        if not self.function_contain_any:
            return True
        return any(kw in code for kw in self.function_contain_any)


def _parse_rule(data: Dict[str, Any]) -> GPTScanRule:
    return GPTScanRule(
        id=data["id"],
        cwe=data.get("cwe", "CWE-000"),
        title=data.get("title", data["id"]),
        languages=[str(l).lower() for l in data.get("languages", [])],
        severity=str(data.get("severity", "medium")).lower(),
        scenario=(data.get("scenario") or "").strip(),
        property_question=(data.get("property") or "").strip(),
        function_contain_any=list(data.get("function_contain_any", []) or []),
        function_not_contain_any=list(data.get("function_not_contain_any", []) or []),
        semgrep=data.get("semgrep", {}) or {},
        recommendation=(data.get("recommendation") or "").strip(),
    )


def load_rulepacks(
    extra_dirs: Optional[List[str]] = None,
    languages: Optional[List[str]] = None,
) -> List[GPTScanRule]:
    """Load bundled rule packs (plus any ``extra_dirs``), optionally filtered by language."""
    dirs = [_RULEPACK_DIR] + list(extra_dirs or [])
    wanted = {l.lower() for l in languages} if languages else None
    rules: List[GPTScanRule] = []
    for directory in dirs:
        if not directory or not os.path.isdir(directory):
            continue
        for name in sorted(os.listdir(directory)):
            if not name.endswith((".yaml", ".yml")):
                continue
            path = os.path.join(directory, name)
            try:
                with open(path, encoding="utf-8") as fh:
                    data = yaml.safe_load(fh)
                if not isinstance(data, dict) or "id" not in data:
                    continue
                rule = _parse_rule(data)
            except Exception:
                continue
            if wanted and rule.languages and not (set(rule.languages) & wanted):
                continue
            rules.append(rule)
    return rules
