"""Judge parser that gates findings on a file:line citation + guard/bypass argument.

Step 4 requires the judge (final adjudicator) to emit a finding ONLY if it can
(a) cite a concrete file:line and (b) give a guard/bypass argument (why the
guard is missing or bypassable). The generic JSON parser defaults a missing line
to 1, which would mask an absent citation — so this parser inspects the raw judge
output and drops findings that lack an explicit positive ``line_start`` or a
non-empty ``guard_analysis``.

The guard argument is stored in metadata and appended to the description so it
survives conversion to the core Finding (whose ``message`` = description).

Config (parser_config): ``require_citation`` (default True), ``require_guard``
(default True).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from aegis.models.parsers.json_schema import JSONFindingsParser
from aegis.models.schema import FindingCandidate

_VALID_SEVERITY = {"critical", "high", "medium", "low", "info"}


class JudgeGateParser(JSONFindingsParser):
    """JSON judge parser enforcing citation + guard/bypass argument."""

    def _extract_findings(
        self, data: Dict[str, Any], context: Dict[str, Any]
    ) -> List[FindingCandidate]:
        require_citation = self.config.get("require_citation", True)
        require_guard = self.config.get("require_guard", True)

        findings_list: Any = None
        if isinstance(data, list):
            findings_list = data
        elif isinstance(data, dict):
            findings_list = data.get("findings")
            if findings_list is None and (
                {"severity", "description", "message", "category", "title"} & set(data.keys())
            ):
                findings_list = [data]
        if not isinstance(findings_list, list):
            return []

        default_file = context.get("file_path", "unknown")
        default_snippet = context.get("snippet", context.get("code", ""))
        out: List[FindingCandidate] = []

        for item in findings_list:
            if not isinstance(item, dict):
                continue
            if item.get("is_valid") is False:  # judge explicitly rejected it
                continue

            # (a) citation gate — require an explicit positive line number.
            raw_line = item.get("line_start", item.get("start_line", item.get("line")))
            try:
                line_val = int(raw_line) if raw_line is not None else 0
            except (TypeError, ValueError):
                line_val = 0
            if require_citation and line_val <= 0:
                continue

            # (b) guard/bypass argument gate.
            guard = (
                item.get("guard_analysis")
                or item.get("guard")
                or (item.get("metadata") or {}).get("guard_analysis")
                or ""
            )
            guard = str(guard).strip()
            if require_guard and not guard:
                continue

            severity = str(item.get("severity", "medium")).lower()
            if severity not in _VALID_SEVERITY:
                severity = "medium"
            category = (
                item.get("category") or item.get("type") or item.get("vulnerability_type") or "unknown"
            )
            description = item.get("description") or item.get("message") or item.get("summary") or ""
            if guard:
                description = f"{description}\n\nGuard/bypass: {guard}".strip()
            try:
                confidence = float(item.get("confidence", 1.0))
            except (TypeError, ValueError):
                confidence = 1.0

            out.append(
                FindingCandidate(
                    file_path=item.get("file_path", item.get("file", default_file)),
                    line_start=line_val,
                    line_end=item.get("line_end", item.get("end_line")),
                    snippet=item.get("snippet", default_snippet),
                    title=item.get("title") or item.get("type"),
                    category=category,
                    cwe=item.get("cwe") or item.get("cwe_id"),
                    severity=severity,
                    description=description,
                    recommendation=item.get("recommendation"),
                    confidence=confidence,
                    metadata={
                        **(item.get("metadata") or {}),
                        "guard_analysis": guard,
                        "judge_gated": True,
                    },
                )
            )
        return out
