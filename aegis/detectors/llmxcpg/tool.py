"""LLMxCPG detector — LLM CPGQL query-gen -> Joern slice -> LLM classification.

Reimplements qcri/llmxcpg (arXiv 2507.16585) as an Aegis project-level detector:
  1. an LLM generates CPGQL queries for the code (query-gen lane),
  2. Joern runs them and returns source->sink flow slices (file:line provenance),
  3. a second LLM classifies each slice VULNERABLE/BENIGN,
  4. a finding is emitted only for VULNERABLE slices, cited at the slice's lines.

All LLM calls go through Aegis lanes (call_llm, constraint a); Joern is wrapped by
JoernClient. Joern is an external CLI and may be absent — the detector then emits
a parse error and no findings. The orchestration is unit-tested with Joern mocked.

Config (settings / tool_config):
  llm_model_id      : query-gen lane (required)
  classify_model_id : classifier lane (defaults to llm_model_id)
  joern_path        : joern binary (else AEGIS_JOERN_PATH / PATH)
  default_cwe       : CWE assigned to findings (upstream classifier emits none)
  project_root      : injected by the pipeline
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from aegis.detectors.llmxcpg.joern_client import FlowSlice, JoernClient
from aegis.detectors.llmxcpg.prompts import (
    CLASSIFY_SYSTEM_PROMPT,
    QUERY_SYSTEM_PROMPT,
    build_classify_prompt,
    build_query_prompt,
    parse_queries,
    parse_verdict,
)
from aegis.models.schema import FindingCandidate, ParserResult
from aegis.tools.base import ToolPlugin
from aegis.tools.llm_lane import call_llm  # module-level for test monkeypatching
from aegis.utils.workspace import cleanup_source_tree, write_source_tree

_EXT_LANG = {".php": "php", ".c": "c", ".cpp": "cpp", ".java": "java",
             ".py": "python", ".js": "javascript", ".ts": "typescript"}


class JoernUnavailable(RuntimeError):
    """Raised when Joern is required but not installed."""


class LLMxCPGTool(ToolPlugin):
    tool_id = "llmxcpg"
    name = "LLMxCPG"
    description = "LLM-generated CPGQL queries + Joern slicing + LLM classification"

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
        classify_model_id = cfg.get("classify_model_id") or llm_model_id
        if not llm_model_id:
            return ParserResult(findings=[], parse_errors=["llmxcpg: no llm_model_id configured"])

        max_code = int(cfg.get("max_code_chars", 8000) or 8000)
        default_cwe = cfg.get("default_cwe", "CWE-000")

        root = cfg.get("project_root")
        owns_root = False
        if not (root and os.path.isdir(root)):
            root = write_source_tree(source_files)
            owns_root = True

        findings: List[FindingCandidate] = []
        errors: List[str] = []
        try:
            for file_path, code in source_files.items():
                language = _EXT_LANG.get(os.path.splitext(file_path)[1].lower(), "code")
                try:
                    qraw = call_llm(
                        llm_model_id,
                        build_query_prompt(code[:max_code], language),
                        system_prompt=QUERY_SYSTEM_PROMPT,
                    )
                except Exception as exc:
                    errors.append(f"llmxcpg: query-gen failed for {file_path}: {exc}")
                    continue
                queries = parse_queries(qraw)
                if not queries:
                    continue

                try:
                    slices = self._flow_slices(root, queries, cfg)
                except JoernUnavailable as exc:
                    errors.append(str(exc))
                    break  # Joern won't become available mid-scan
                except Exception as exc:
                    errors.append(f"llmxcpg: joern failed for {file_path}: {exc}")
                    continue

                for sl in slices:
                    finding = self._classify_and_build(
                        sl, code, language, classify_model_id, default_cwe, errors
                    )
                    if finding:
                        findings.append(finding)
        finally:
            if owns_root:
                cleanup_source_tree(root)

        return ParserResult(findings=findings, parse_errors=errors)

    def _flow_slices(self, root: str, queries: List[str], cfg: Dict[str, Any]) -> List[FlowSlice]:
        """Run CPGQL queries via Joern. Isolated so tests can mock it."""
        joern_path = cfg.get("joern_path")
        if not JoernClient.is_available(joern_path):
            raise JoernUnavailable("llmxcpg: joern is not installed (set AEGIS_JOERN_PATH)")
        client = JoernClient(joern_path, int(cfg.get("timeout", 900) or 900))
        return client.run_flows(root, queries)

    def _classify_and_build(
        self,
        sl: FlowSlice,
        file_code: str,
        language: str,
        classify_model_id: str,
        default_cwe: str,
        errors: List[str],
    ) -> Optional[FindingCandidate]:
        slice_code = sl.snippet or file_code
        try:
            verdict = call_llm(
                classify_model_id,
                build_classify_prompt(slice_code, language),
                system_prompt=CLASSIFY_SYSTEM_PROMPT,
            )
        except Exception as exc:
            errors.append(f"llmxcpg: classify failed for {sl.file}: {exc}")
            return None
        if not parse_verdict(verdict):
            return None  # BENIGN -> drop

        line_start = sl.line_start or 1
        return FindingCandidate(
            file_path=sl.file or "unknown",
            line_start=line_start,
            line_end=sl.line_end or line_start,
            snippet=slice_code[:400],
            title="LLMxCPG source->sink flow",
            category="llmxcpg",
            cwe=default_cwe,
            severity="high",
            description="LLMxCPG classified a source->sink CPG slice as VULNERABLE.",
            confidence=0.7,
            metadata={"detector": "llmxcpg", "sink": sl.sink, "line_end": sl.line_end},
        )
