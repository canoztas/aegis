"""IRIS detector — LLM-mined taint specs -> static taint tracking -> LLM FP filter.

Reimplements iris-sast/iris (arXiv 2405.17238) as an Aegis project-level detector:
  1. an LLM mines CWE-specific source/sink/taint-propagator specs,
  2. static taint tracking runs over the project — CodeQL for its supported
     languages (Java/C/JS/Python/...), or a Semgrep taint fallback for PHP
     (which CodeQL does not support),
  3. an LLM post-hoc filter drops false-positive paths,
  4. surviving paths become file:line-cited findings (sink located; source in
     metadata).

All LLM calls route through Aegis lanes (call_llm). The Semgrep-fallback path is
runnable today; the CodeQL path is availability-gated and mock-tested.

Config (settings / tool_config):
  llm_model_id       : spec-mining lane (required)
  fp_filter_model_id : FP-filter lane (defaults to llm_model_id)
  cwe                : CWE under analysis (drives specs + finding cwe)
  substrate          : "codeql" | "semgrep" (auto by language when unset)
  require_fp_filter  : if False, skip the FP filter (default True)
"""

from __future__ import annotations

import os
import tempfile
from typing import Any, Dict, List, Optional

import yaml

from aegis.detectors.iris.codeql_client import CodeQLClient, TaintPath
from aegis.detectors.iris.prompts import (
    FP_FILTER_SYSTEM_PROMPT,
    SPEC_MINING_SYSTEM_PROMPT,
    build_fp_filter_prompt,
    build_spec_mining_prompt,
    parse_fp_verdict,
    parse_specs,
)
from aegis.models.schema import FindingCandidate, ParserResult
from aegis.tools.base import ToolPlugin
from aegis.tools.builtin.semgrep_tool import SemgrepTool
from aegis.tools.llm_lane import call_llm  # module-level for test monkeypatching
from aegis.utils.workspace import cleanup_source_tree, write_source_tree

_EXT_LANG = {".php": "php", ".c": "c", ".cpp": "cpp", ".java": "java",
             ".py": "python", ".js": "javascript", ".ts": "typescript"}


class CodeQLUnavailable(RuntimeError):
    pass


class IRISTool(ToolPlugin):
    tool_id = "iris"
    name = "IRIS"
    description = "LLM-mined taint specs + static taint tracking + LLM FP filter"

    def analyze_snippet(
        self, code: str, context: Dict[str, Any], config: Optional[Dict[str, Any]] = None
    ) -> ParserResult:
        cfg = {**self.config, **(config or {})}
        return self.analyze_project({context.get("file_path", "snippet"): code}, cfg)

    def analyze_project(
        self, source_files: Dict[str, str], config: Optional[Dict[str, Any]] = None
    ) -> ParserResult:
        cfg = {**self.config, **(config or {})}
        llm_model_id = cfg.get("llm_model_id")
        fp_model_id = cfg.get("fp_filter_model_id") or llm_model_id
        if not llm_model_id:
            return ParserResult(findings=[], parse_errors=["iris: no llm_model_id configured"])

        cwe = cfg.get("cwe", "CWE-000")
        require_fp = cfg.get("require_fp_filter", True)
        language = self._primary_language(source_files)

        root = cfg.get("project_root")
        owns_root = False
        if not (root and os.path.isdir(root)):
            root = write_source_tree(source_files)
            owns_root = True

        errors: List[str] = []
        try:
            # 1) spec-mining (LLM)
            sample = self._sample_code(source_files)
            try:
                specs = parse_specs(
                    call_llm(
                        llm_model_id,
                        build_spec_mining_prompt(sample, cwe, language),
                        system_prompt=SPEC_MINING_SYSTEM_PROMPT,
                    )
                )
            except Exception as exc:
                return ParserResult(findings=[], parse_errors=[f"iris: spec-mining failed: {exc}"])
            if not specs.get("sinks"):
                return ParserResult(findings=[], parse_errors=[])

            # 2) static taint tracking (CodeQL or Semgrep fallback)
            try:
                paths = self._taint_paths(root, specs, source_files, cfg, language, cwe)
            except CodeQLUnavailable as exc:
                return ParserResult(findings=[], parse_errors=[str(exc)])

            # 3) FP filter (LLM) + 4) emit
            findings: List[FindingCandidate] = []
            for path in paths:
                if require_fp and not self._survives_fp_filter(path, fp_model_id, language, cwe, errors):
                    continue
                findings.append(self._path_to_finding(path, cwe))
            return ParserResult(findings=findings, parse_errors=errors)
        finally:
            if owns_root:
                cleanup_source_tree(root)

    # ---- taint substrate --------------------------------------------------

    def _taint_paths(
        self,
        root: str,
        specs: Dict[str, List[str]],
        source_files: Dict[str, str],
        cfg: Dict[str, Any],
        language: str,
        cwe: str,
    ) -> List[TaintPath]:
        substrate = cfg.get("substrate")
        if substrate is None:
            substrate = "codeql" if CodeQLClient.supports_language(language) else "semgrep"

        if substrate == "codeql":
            if not CodeQLClient.is_available(cfg.get("codeql_path")):
                raise CodeQLUnavailable(
                    "iris: codeql is not installed (set AEGIS_CODEQL_PATH, or substrate=semgrep for PHP)"
                )
            client = CodeQLClient(cfg.get("codeql_path"), int(cfg.get("timeout", 1800) or 1800))
            return client.run_taint(root, specs, cfg)

        return self._semgrep_taint(root, source_files, specs, cfg, language, cwe)

    def _semgrep_taint(
        self,
        root: str,
        source_files: Dict[str, str],
        specs: Dict[str, List[str]],
        cfg: Dict[str, Any],
        language: str,
        cwe: str,
    ) -> List[TaintPath]:
        """Synthesize a Semgrep taint rule from mined sinks (PHP/no-CodeQL fallback)."""
        rule = self._build_semgrep_taint_rule(specs.get("sinks", []), language, cwe)
        if not rule["rules"][0]["pattern-sinks"]:
            return []
        rules_path = os.path.join(tempfile.mkdtemp(prefix="aegis_iris_"), "taint.yaml")
        try:
            with open(rules_path, "w", encoding="utf-8") as fh:
                yaml.safe_dump(rule, fh)
            sres = SemgrepTool().analyze_project(
                source_files, {**cfg, "project_root": root, "semgrep_rules": rules_path}
            )
        finally:
            cleanup_source_tree(os.path.dirname(rules_path))

        return [
            TaintPath(
                sink_file=f.file_path, sink_line=f.line_start,
                source_file=f.file_path, source_line=f.line_start,
                message=f.description, cwe=cwe, snippet=f.snippet,
            )
            for f in sres.findings
        ]

    @staticmethod
    def _build_semgrep_taint_rule(sinks: List[str], language: str, cwe: str) -> Dict[str, Any]:
        sink_patterns: List[Dict[str, str]] = []
        for raw in sinks:
            s = raw.strip().rstrip("()")
            if not s:
                continue
            if "->" in s:
                method = s.split("->")[-1].strip()
                sink_patterns.append({"pattern": f"$OBJ->{method}(...)"})
            else:
                sink_patterns.append({"pattern": f"{s}(...)"})
        sources = [{"pattern": p} for p in ("$_GET", "$_POST", "$_REQUEST", "$_COOKIE")]
        return {"rules": [{
            "id": "iris-taint",
            "languages": [language if language != "code" else "php"],
            "severity": "ERROR",
            "mode": "taint",
            "message": f"IRIS: tainted request input reaches a mined sink ({cwe})",
            "metadata": {"cwe": [cwe], "confidence": "MEDIUM"},
            "pattern-sources": sources,
            "pattern-sinks": sink_patterns,
        }]}

    # ---- FP filter + emit -------------------------------------------------

    def _survives_fp_filter(
        self, path: TaintPath, fp_model_id: str, language: str, cwe: str, errors: List[str]
    ) -> bool:
        try:
            verdict = call_llm(
                fp_model_id,
                build_fp_filter_prompt(path.snippet or "(source)", path.snippet or "(sink)", cwe, language),
                system_prompt=FP_FILTER_SYSTEM_PROMPT,
            )
        except Exception as exc:
            errors.append(f"iris: FP filter failed for {path.sink_file}: {exc}")
            return False
        return parse_fp_verdict(verdict)

    @staticmethod
    def _path_to_finding(path: TaintPath, cwe: str) -> FindingCandidate:
        line = path.sink_line or 1
        return FindingCandidate(
            file_path=path.sink_file or "unknown",
            line_start=line,
            line_end=line,
            snippet=path.snippet[:400] if path.snippet else "",
            title="IRIS taint flow",
            category="iris",
            cwe=path.cwe or cwe,
            severity="high",
            description=path.message or "IRIS: tainted source reaches a sink (survived FP filter).",
            confidence=0.75,
            metadata={
                "detector": "iris",
                "source_file": path.source_file,
                "source_line": path.source_line,
            },
        )

    # ---- helpers ----------------------------------------------------------

    @staticmethod
    def _primary_language(source_files: Dict[str, str]) -> str:
        counts: Dict[str, int] = {}
        for path in source_files:
            lang = _EXT_LANG.get(os.path.splitext(path)[1].lower())
            if lang:
                counts[lang] = counts.get(lang, 0) + 1
        return max(counts, key=counts.get) if counts else "code"

    @staticmethod
    def _sample_code(source_files: Dict[str, str], limit: int = 8000) -> str:
        parts: List[str] = []
        total = 0
        for path, code in source_files.items():
            chunk = f"// {path}\n{code}\n"
            parts.append(chunk)
            total += len(chunk)
            if total >= limit:
                break
        return "".join(parts)[:limit]
