"""Semgrep symbolic-analysis backend, exposed as an Aegis ToolPlugin.

Semgrep is the first of the three symbolic engines (Semgrep -> Joern -> CodeQL).
It runs as a project-level detector: the scan pipeline materializes the source
tree to disk (see aegis.utils.workspace) and calls :meth:`analyze_project`, which
shells out to ``semgrep --json`` and maps each result to a file:line-cited
``FindingCandidate``.

It doubles as:
  * the raw-Semgrep baseline for the eval harness (Step 5), and
  * the static-confirmation backend for GPTScan (Step 3).

Config keys (from ModelRecord.settings / tool_config):
  project_root   : on-disk root (injected by the pipeline for project scans)
  semgrep_rules  : --config value (a rules file/dir path, or a registry id like
                   "p/php"); falls back to env AEGIS_SEMGREP_RULES then "auto"
  semgrep_path   : semgrep binary path (else env AEGIS_SEMGREP_PATH / PATH /
                   `python -m semgrep`)
  timeout        : overall subprocess timeout in seconds (default 300)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional

from aegis.models.schema import FindingCandidate, ParserResult
from aegis.tools.base import ToolPlugin
from aegis.utils.workspace import to_relative, write_source_tree, cleanup_source_tree

_CWE_RE = re.compile(r"CWE[-\s]?(\d+)", re.IGNORECASE)

# Semgrep OSS severity -> Aegis severity.
_SEVERITY_MAP = {"ERROR": "high", "WARNING": "medium", "INFO": "low"}
_CONFIDENCE_MAP = {"HIGH": 0.9, "MEDIUM": 0.6, "LOW": 0.3}


class SemgrepTool(ToolPlugin):
    """Run Semgrep over a project (or snippet) and emit cited findings."""

    tool_id = "semgrep"
    name = "Semgrep"
    description = "Pattern/dataflow SAST via the Semgrep OSS engine"

    # ---- availability -------------------------------------------------

    @staticmethod
    def resolve_binary(config: Optional[Dict[str, Any]] = None) -> Optional[List[str]]:
        """Return the semgrep command prefix, or None if unavailable."""
        config = config or {}
        explicit = config.get("semgrep_path") or os.environ.get("AEGIS_SEMGREP_PATH")
        if explicit and (os.path.isfile(explicit) or shutil.which(explicit)):
            return [explicit]
        # Prefer a provisioned/PATH install (aegis.provisioning).
        try:
            from aegis.provisioning.installer import resolve_binary as _provisioned

            found = _provisioned("semgrep")
        except Exception:
            found = shutil.which("semgrep")
        if found:
            return [found]
        # Fall back to the importable module (`python -m semgrep`).
        try:
            import importlib.util

            if importlib.util.find_spec("semgrep") is not None:
                return [sys.executable, "-m", "semgrep"]
        except Exception:
            pass
        return None

    @classmethod
    def is_available(cls, config: Optional[Dict[str, Any]] = None) -> bool:
        return cls.resolve_binary(config) is not None

    # ---- core invocation ---------------------------------------------

    def _resolve_rules(self, config: Dict[str, Any]) -> str:
        return (
            config.get("semgrep_rules")
            or config.get("rules")
            or os.environ.get("AEGIS_SEMGREP_RULES")
            or "auto"
        )

    def _run_semgrep(self, root: str, config: Dict[str, Any]) -> ParserResult:
        """Run semgrep against ``root`` and convert results to FindingCandidates."""
        binary = self.resolve_binary(config)
        if binary is None:
            return ParserResult(
                findings=[],
                parse_errors=["semgrep is not installed (set AEGIS_SEMGREP_PATH or pip install semgrep)"],
            )

        rules = self._resolve_rules(config)
        timeout = int(config.get("timeout", 300) or 300)
        cmd = binary + [
            "--json",
            "--quiet",
            "--disable-version-check",
            "--metrics=off",
            "--config",
            rules,
            ".",
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=root,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ParserResult(findings=[], parse_errors=[f"semgrep timed out after {timeout}s"])
        except Exception as exc:  # pragma: no cover - environment specific
            return ParserResult(findings=[], parse_errors=[f"semgrep invocation failed: {exc}"])

        if not proc.stdout.strip():
            err = (proc.stderr or "").strip().splitlines()
            tail = err[-1] if err else f"semgrep exited {proc.returncode} with no output"
            return ParserResult(findings=[], parse_errors=[f"semgrep: {tail}"])

        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            return ParserResult(findings=[], parse_errors=[f"semgrep JSON parse error: {exc}"])

        findings = [self._result_to_candidate(r, root) for r in payload.get("results", [])]
        parse_errors = [
            e.get("message", str(e)) for e in payload.get("errors", []) if isinstance(e, dict)
        ]
        return ParserResult(findings=[f for f in findings if f], parse_errors=parse_errors)

    def _result_to_candidate(self, result: Dict[str, Any], root: str) -> Optional[FindingCandidate]:
        try:
            extra = result.get("extra", {}) or {}
            metadata = extra.get("metadata", {}) or {}
            path = to_relative(result.get("path", ""), root)
            start = int((result.get("start") or {}).get("line", 0) or 0)
            end = int((result.get("end") or {}).get("line", start) or start)

            cwe = self._extract_cwe(metadata.get("cwe"))
            severity = _SEVERITY_MAP.get(str(extra.get("severity", "")).upper(), "medium")
            confidence = _CONFIDENCE_MAP.get(str(metadata.get("confidence", "")).upper(), 0.5)
            check_id = result.get("check_id", "semgrep")
            snippet = extra.get("lines") or ""
            if snippet == "requires login":  # semgrep pro placeholder
                snippet = ""

            return FindingCandidate(
                file_path=path,
                line_start=start,
                line_end=end,
                snippet=snippet,
                title=check_id.split(".")[-1],
                category=check_id,
                cwe=cwe,
                severity=severity,
                description=extra.get("message", check_id),
                confidence=confidence,
                metadata={"engine": "semgrep", "check_id": check_id},
            )
        except Exception:
            return None

    @staticmethod
    def _extract_cwe(cwe_field: Any) -> Optional[str]:
        """Normalize semgrep's CWE metadata (list or str like 'CWE-89: ...')."""
        if not cwe_field:
            return None
        text = cwe_field[0] if isinstance(cwe_field, list) and cwe_field else cwe_field
        match = _CWE_RE.search(str(text))
        return f"CWE-{match.group(1)}" if match else None

    # ---- ToolPlugin interface ----------------------------------------

    def analyze_project(
        self,
        source_files: Dict[str, str],
        config: Optional[Dict[str, Any]] = None,
    ) -> ParserResult:
        config = {**self.config, **(config or {})}
        root = config.get("project_root")
        if root and os.path.isdir(root):
            return self._run_semgrep(root, config)
        # Fallback: materialize (e.g. when used as a standalone baseline).
        tmp = write_source_tree(source_files)
        try:
            return self._run_semgrep(tmp, config)
        finally:
            cleanup_source_tree(tmp)

    def analyze_snippet(
        self,
        code: str,
        context: Dict[str, Any],
        config: Optional[Dict[str, Any]] = None,
    ) -> ParserResult:
        """Scan a single snippet by materializing it, then rebase to the chunk."""
        config = {**self.config, **(config or {})}
        file_path = context.get("file_path", "snippet")
        base_line = int(context.get("line_start", 1) or 1)
        tmp = tempfile.mkdtemp(prefix="aegis_semgrep_snip_")
        try:
            abs_path = os.path.join(tmp, os.path.basename(file_path))
            with open(abs_path, "w", encoding="utf-8", errors="replace") as fh:
                fh.write(code)
            result = self._run_semgrep(tmp, config)
        finally:
            cleanup_source_tree(tmp)

        # Rebase line numbers onto the original file/chunk and restore its path.
        rebased: List[FindingCandidate] = []
        for cand in result.findings:
            cand.file_path = file_path
            cand.line_start = cand.line_start + base_line - 1
            cand.line_end = (cand.line_end or cand.line_start) + base_line - 1
            rebased.append(cand)
        return ParserResult(findings=rebased, parse_errors=result.parse_errors)
