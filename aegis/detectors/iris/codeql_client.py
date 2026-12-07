"""CodeQL client for IRIS.

Builds a CodeQL database over a project, runs a security query suite, and parses
the SARIF codeFlows into source->sink taint paths. CodeQL is an external CLI
(github/codeql-cli-binaries); it supports Java/C/C++/C#/Go/JS-TS/Python/Ruby/Swift
but NOT PHP (IRIS falls back to Semgrep/Joern for PHP). Availability-gated.

The DB-create / analyze commands and SARIF->TaintPath parsing (incl. CWE
extraction from rule tags) are unit-tested without the binary; the live analysis
should still be validated against a real CodeQL install. LLM-mined specs are
currently used to select/filter by CWE; spec-driven custom query synthesis
(cf. IRIS src/codeql_queries.py) is a further refinement.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

# IRIS/CodeQL language ids. PHP intentionally absent (CodeQL has no PHP support).
_QL_LANGUAGE = {
    "java": "java", "kotlin": "java", "c": "cpp", "cpp": "cpp", "csharp": "csharp",
    "go": "go", "javascript": "javascript", "typescript": "javascript",
    "python": "python", "ruby": "ruby", "swift": "swift",
}
CODEQL_LANGUAGES = set(_QL_LANGUAGE)

_CWE_TAG_RE = re.compile(r"cwe[-/](\d+)", re.IGNORECASE)


@dataclass
class TaintPath:
    sink_file: str
    sink_line: int
    source_file: str = ""
    source_line: int = 0
    message: str = ""
    cwe: str = "CWE-000"
    snippet: str = ""


def _codeql_binary(codeql_path: Optional[str] = None) -> Optional[str]:
    if codeql_path and (os.path.isfile(codeql_path) or shutil.which(codeql_path)):
        return codeql_path if os.path.isfile(codeql_path) else shutil.which(codeql_path)
    # Prefer a provisioned/env/PATH install (aegis.provisioning).
    try:
        from aegis.provisioning.installer import resolve_binary as _provisioned

        found = _provisioned("codeql")
        if found:
            return found
    except Exception:
        pass
    candidate = os.environ.get("AEGIS_CODEQL_PATH") or "codeql"
    return candidate if os.path.isfile(candidate) else shutil.which(candidate)


class CodeQLClient:
    def __init__(self, codeql_path: Optional[str] = None, timeout: int = 1800):
        self.codeql_path = codeql_path
        self.timeout = timeout

    @staticmethod
    def is_available(codeql_path: Optional[str] = None) -> bool:
        return _codeql_binary(codeql_path) is not None

    @staticmethod
    def supports_language(language: str) -> bool:
        return language.lower() in CODEQL_LANGUAGES

    @staticmethod
    def ql_language(language: str) -> Optional[str]:
        return _QL_LANGUAGE.get(language.lower())

    # ---- command construction (unit-tested) ------------------------------

    @staticmethod
    def build_create_cmd(binary: str, db: str, ql_language: str, source_root: str) -> List[str]:
        return [
            binary, "database", "create", db,
            f"--language={ql_language}",
            f"--source-root={source_root}",
            "--overwrite",
        ]

    @staticmethod
    def build_analyze_cmd(binary: str, db: str, suite: str, sarif_out: str) -> List[str]:
        return [
            binary, "database", "analyze", db, suite,
            "--format=sarifv2.1.0",
            f"--output={sarif_out}",
            "--rerun",
        ]

    # ---- run --------------------------------------------------------------

    def run_taint(self, project_root: str, specs: Dict[str, List[str]], cfg: Dict[str, Any]) -> List[TaintPath]:
        """Create a DB, run a security suite, and return (optionally CWE-filtered) taint paths."""
        binary = _codeql_binary(self.codeql_path)
        if binary is None:
            return []
        ql_lang = cfg.get("codeql_language") or self.ql_language(cfg.get("language", ""))
        if not ql_lang:
            return []
        suite = cfg.get("codeql_suite") or f"{ql_lang}-security-and-quality.qls"
        cwe = cfg.get("cwe")

        work = tempfile.mkdtemp(prefix="aegis_codeql_")
        db = os.path.join(work, "db")
        sarif_out = os.path.join(work, "out.sarif")
        try:
            subprocess.run(
                self.build_create_cmd(binary, db, ql_lang, project_root),
                capture_output=True, text=True, timeout=self.timeout, check=False,
            )
            if not os.path.isdir(db):
                return []
            subprocess.run(
                self.build_analyze_cmd(binary, db, suite, sarif_out),
                capture_output=True, text=True, timeout=self.timeout, check=False,
            )
            if not os.path.isfile(sarif_out):
                return []
            with open(sarif_out, encoding="utf-8") as fh:
                sarif = json.load(fh)
        except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError):
            return []
        finally:
            shutil.rmtree(work, ignore_errors=True)

        paths = self.parse_sarif(sarif, project_root, fallback_cwe=cwe or "CWE-000")
        if cwe:
            want = _norm_cwe(cwe)
            paths = [p for p in paths if _norm_cwe(p.cwe) == want]
        return paths

    # ---- SARIF parsing (unit-tested) -------------------------------------

    @staticmethod
    def parse_sarif(sarif: Dict[str, Any], project_root: str = "", fallback_cwe: str = "CWE-000") -> List[TaintPath]:
        """Parse CodeQL SARIF codeFlows into source->sink TaintPaths (CWE from rule tags)."""
        from aegis.utils.workspace import to_relative

        paths: List[TaintPath] = []
        for run in sarif.get("runs", []):
            rule_cwe = _rule_cwe_map(run)
            for result in run.get("results", []):
                message = (result.get("message", {}) or {}).get("text", "")
                cwe = rule_cwe.get(result.get("ruleId", ""), fallback_cwe)
                locs = _result_locations(result)
                if not locs:
                    continue
                source, sink = locs[0], locs[-1]
                paths.append(TaintPath(
                    sink_file=to_relative(sink["uri"], project_root) if project_root else sink["uri"],
                    sink_line=int(sink.get("line", 0) or 0),
                    source_file=to_relative(source["uri"], project_root) if project_root else source["uri"],
                    source_line=int(source.get("line", 0) or 0),
                    message=message,
                    cwe=cwe,
                ))
        return paths


def _norm_cwe(cwe: str) -> str:
    m = re.search(r"(\d+)", cwe or "")
    return str(int(m.group(1))) if m else (cwe or "").lower()


def _rule_cwe_map(run: Dict[str, Any]) -> Dict[str, str]:
    """Map ruleId -> CWE from the SARIF driver rules' tags (external/cwe/cwe-089)."""
    mapping: Dict[str, str] = {}
    driver = (run.get("tool", {}) or {}).get("driver", {}) or {}
    for rule in driver.get("rules", []) or []:
        rid = rule.get("id")
        tags = ((rule.get("properties", {}) or {}).get("tags", []) or [])
        for tag in tags:
            m = _CWE_TAG_RE.search(str(tag))
            if m and rid:
                mapping[rid] = f"CWE-{int(m.group(1))}"
                break
    return mapping


def _result_locations(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Ordered [source..sink] physical locations from a SARIF result's codeFlows."""
    locs: List[Dict[str, Any]] = []
    for flow in result.get("codeFlows", []) or []:
        for tflow in flow.get("threadFlows", []) or []:
            for loc in tflow.get("locations", []) or []:
                phys = (loc.get("location", {}) or {}).get("physicalLocation", {}) or {}
                region = phys.get("region", {}) or {}
                uri = (phys.get("artifactLocation", {}) or {}).get("uri", "")
                locs.append({"uri": uri, "line": region.get("startLine", 0)})
    if not locs:  # fall back to the result's primary location
        for loc in result.get("locations", []) or []:
            phys = loc.get("physicalLocation", {}) or {}
            region = phys.get("region", {}) or {}
            uri = (phys.get("artifactLocation", {}) or {}).get("uri", "")
            locs.append({"uri": uri, "line": region.get("startLine", 0)})
    return locs
