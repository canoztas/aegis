"""GPTScan detector — LLM scenario/property decomposition + static confirmation.

Reimplements GPTScan's methodology (arXiv 2308.03314) for PHP/C bug classes
(SQLi, command-injection, insecure deserialization, auth). GPTScan's own code is
Solidity-only, so only the *method* is reused; confirmation is backed by Semgrep
(Joern is a planned addition for interprocedural cases).

Flow per rule pack (see rules.py):
  1. keyword pre-filter selects candidate files (cheap, no LLM);
  2. the LLM scenario/property gate (call_llm, constraint a) answers YES/NO per
     candidate;
  3. Semgrep static confirmation runs over the project;
  4. a finding is emitted only where the LLM said YES **and** Semgrep confirmed
     (the file:line comes from Semgrep) — GPTScan's false-positive reduction.

Config (ModelRecord.settings / tool_config):
  llm_model_id  : registered model id for the scenario/property gate (required
                  unless require_llm is False)
  require_llm   : if False, run static-only (degraded, = raw rule-pack semgrep)
  project_root  : injected by the pipeline for project scans
  rulepack_dirs : extra directories of rule packs
  max_code_chars: truncate each file sent to the LLM (default 8000)
"""

from __future__ import annotations

import os
import tempfile
from typing import Any, Dict, List, Optional

import yaml

from aegis.detectors.gptscan.prompts import (
    SYSTEM_PROMPT,
    build_gate_prompt,
    extract_reason,
    parse_gate_answer,
)
from aegis.detectors.gptscan.rules import GPTScanRule, load_rulepacks
from aegis.models.schema import FindingCandidate, ParserResult
from aegis.tools.base import ToolPlugin
from aegis.tools.builtin.semgrep_tool import SemgrepTool
from aegis.tools.llm_lane import call_llm  # module-level for test monkeypatching
from aegis.utils.workspace import cleanup_source_tree, write_source_tree

_EXT_LANG = {
    ".php": "php", ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp",
    ".cxx": "cpp", ".hpp": "cpp", ".java": "java", ".py": "python",
    ".js": "javascript", ".ts": "typescript",
}


def _file_language(path: str) -> Optional[str]:
    return _EXT_LANG.get(os.path.splitext(path)[1].lower())


class GPTScanTool(ToolPlugin):
    """Scenario/property LLM gate + Semgrep static confirmation."""

    tool_id = "gptscan"
    name = "GPTScan"
    description = "LLM scenario/property decomposition with static (Semgrep) confirmation"

    def analyze_snippet(
        self, code: str, context: Dict[str, Any], config: Optional[Dict[str, Any]] = None
    ) -> ParserResult:
        # GPTScan is project-level; approximate per-snippet by treating the chunk
        # as a one-file project so the tool still works if invoked per-chunk.
        cfg = {**self.config, **(config or {})}
        file_path = context.get("file_path", "snippet")
        return self.analyze_project({file_path: code}, cfg)

    def analyze_project(
        self, source_files: Dict[str, str], config: Optional[Dict[str, Any]] = None
    ) -> ParserResult:
        cfg = {**self.config, **(config or {})}
        llm_model_id = cfg.get("llm_model_id") or cfg.get("judge_model_id")
        require_llm = cfg.get("require_llm", True)
        max_code_chars = int(cfg.get("max_code_chars", 8000) or 8000)

        if not SemgrepTool.is_available(cfg):
            return ParserResult(
                findings=[],
                parse_errors=["gptscan: semgrep unavailable for static confirmation"],
            )
        if require_llm and not llm_model_id:
            return ParserResult(
                findings=[],
                parse_errors=["gptscan: no llm_model_id configured (set require_llm=False for static-only)"],
            )

        langs_present = {
            lang for path in source_files if (lang := _file_language(path))
        }
        rules = load_rulepacks(cfg.get("rulepack_dirs"), languages=list(langs_present) or None)
        if not rules:
            return ParserResult(findings=[], parse_errors=[])

        # Ensure an on-disk root for Semgrep (reuse the pipeline's if provided).
        root = cfg.get("project_root")
        owns_root = False
        if not (root and os.path.isdir(root)):
            root = write_source_tree(source_files)
            owns_root = True

        semgrep = SemgrepTool()
        findings: List[FindingCandidate] = []
        parse_errors: List[str] = []
        try:
            for rule in rules:
                confirmed = self._llm_gate(
                    rule, source_files, llm_model_id, require_llm, max_code_chars, parse_errors
                )
                if not confirmed:
                    continue
                findings.extend(
                    self._static_confirm(rule, source_files, root, semgrep, cfg, confirmed, parse_errors)
                )
        finally:
            if owns_root:
                cleanup_source_tree(root)

        return ParserResult(findings=findings, parse_errors=parse_errors)

    # ---- stage 1+2: keyword pre-filter + LLM scenario/property gate ----

    def _llm_gate(
        self,
        rule: GPTScanRule,
        source_files: Dict[str, str],
        llm_model_id: Optional[str],
        require_llm: bool,
        max_code_chars: int,
        parse_errors: List[str],
    ) -> Dict[str, str]:
        """Return {file_path: llm_reason} for candidates that pass the gate."""
        confirmed: Dict[str, str] = {}
        for path, code in source_files.items():
            lang = _file_language(path)
            if rule.languages and lang not in rule.languages:
                continue
            if not rule.keyword_candidate(code):
                continue

            if not llm_model_id:
                if not require_llm:
                    confirmed[path] = "static-only (LLM gate disabled)"
                continue

            prompt = build_gate_prompt(
                rule.scenario, rule.property_question, code[:max_code_chars], lang or "code"
            )
            try:
                raw = call_llm(llm_model_id, prompt, system_prompt=SYSTEM_PROMPT)
            except Exception as exc:
                parse_errors.append(f"gptscan: LLM gate failed for {path} ({rule.id}): {exc}")
                continue
            if parse_gate_answer(raw):
                confirmed[path] = extract_reason(raw)
        return confirmed

    # ---- stage 3+4: static confirmation, intersected with the LLM gate ----

    def _static_confirm(
        self,
        rule: GPTScanRule,
        source_files: Dict[str, str],
        root: str,
        semgrep: SemgrepTool,
        cfg: Dict[str, Any],
        confirmed: Dict[str, str],
        parse_errors: List[str],
    ) -> List[FindingCandidate]:
        if not rule.semgrep.get("rules"):
            return []
        rules_path = os.path.join(tempfile.mkdtemp(prefix="aegis_gptscan_"), f"{rule.id}.yaml")
        try:
            with open(rules_path, "w", encoding="utf-8") as fh:
                yaml.safe_dump(rule.semgrep, fh)
            sres = semgrep.analyze_project(
                source_files,
                {**cfg, "project_root": root, "semgrep_rules": rules_path},
            )
        finally:
            cleanup_source_tree(os.path.dirname(rules_path))

        parse_errors.extend(f"gptscan/{rule.id} semgrep: {e}" for e in sres.parse_errors)

        out: List[FindingCandidate] = []
        for cand in sres.findings:
            if cand.file_path not in confirmed:
                continue  # static hit without an LLM scenario match -> drop
            cand.cwe = cand.cwe or rule.cwe
            cand.category = rule.id
            cand.title = rule.title
            cand.severity = rule.severity or cand.severity
            cand.recommendation = rule.recommendation or cand.recommendation
            cand.metadata = {
                **(cand.metadata or {}),
                "detector": "gptscan",
                "scenario": rule.title,
                "llm_confirmed": True,
                "llm_reason": confirmed.get(cand.file_path, ""),
            }
            out.append(cand)
        return out
