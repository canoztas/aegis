"""Vul-RAG detector — knowledge-retrieval-augmented LLM vulnerability judgement.

Reimplements Vul-RAG (arXiv 2406.11147) as an Aegis detector lane: for a code
snippet it BM25-retrieves the most similar CVE knowledge items from the KB, then
asks an Aegis LLM lane (via call_llm, constraint a) whether the snippet exhibits
each item's vulnerability cause without its fix. Any YES => a finding.

This is the standalone lane. The same VulRagService also powers the shared
retrieval-augmentation of other lanes (see aegis/retrieval/vulrag_service.py).

Runs per-chunk (function-level, matching Vul-RAG's granularity); the finding is
cited at the chunk's line range. Config (settings / tool_config):
  llm_model_id    : registered LLM lane for the YES/NO judgement (required)
  kb_path         : KB directory/file (defaults to the bundled sample KB)
  retrieval_top_k : BM25 candidates to consider (default 20)
  max_knowledge   : judged items per snippet (default 3)
  retrieve_by_code: query by raw code (default True) vs LLM-extracted semantics
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from aegis.detectors.vulrag.prompts import (
    SYSTEM_PROMPT,
    build_judgement_prompt,
    parse_judgement,
)
from aegis.models.schema import FindingCandidate, ParserResult
from aegis.retrieval.vulrag_service import get_service
from aegis.tools.base import ToolPlugin
from aegis.tools.llm_lane import call_llm  # module-level for test monkeypatching

_EXT_LANG = {
    ".php": "php", ".c": "c", ".cpp": "cpp", ".java": "java",
    ".py": "python", ".js": "javascript", ".ts": "typescript",
}


def _language_of(path: str) -> str:
    import os

    return _EXT_LANG.get(os.path.splitext(path or "")[1].lower(), "code")


class VulRagTool(ToolPlugin):
    """Retrieval-augmented per-snippet vulnerability judgement."""

    tool_id = "vulrag"
    name = "Vul-RAG"
    description = "CVE-knowledge retrieval-augmented LLM vulnerability detection"

    def analyze_snippet(
        self, code: str, context: Dict[str, Any], config: Optional[Dict[str, Any]] = None
    ) -> ParserResult:
        cfg = {**self.config, **(config or {})}
        llm_model_id = cfg.get("llm_model_id") or cfg.get("judge_model_id")
        if not llm_model_id:
            return ParserResult(findings=[], parse_errors=["vulrag: no llm_model_id configured"])

        service = get_service(cfg.get("kb_path"))
        if not service.items:
            return ParserResult(findings=[], parse_errors=["vulrag: knowledge base is empty"])

        top_k = int(cfg.get("retrieval_top_k", 20) or 20)
        max_knowledge = int(cfg.get("max_knowledge", 3) or 3)
        retrieve_by_code = bool(cfg.get("retrieve_by_code", True))

        file_path = context.get("file_path", "unknown")
        language = _language_of(file_path)
        line_start = int(context.get("line_start", 1) or 1)
        line_end = int(context.get("line_end", line_start) or line_start)

        query = code if retrieve_by_code else self._extract_semantics(code, language, llm_model_id, cfg)
        items = service.retrieve(query, top_k=top_k)[:max_knowledge]
        if not items:
            return ParserResult(findings=[])

        errors: List[str] = []
        agreeing = []
        for item in items:
            prompt = build_judgement_prompt(item, code, language)
            try:
                raw = call_llm(llm_model_id, prompt, system_prompt=SYSTEM_PROMPT)
            except Exception as exc:
                errors.append(f"vulrag: judgement failed ({item.cwe}): {exc}")
                continue
            if parse_judgement(raw):
                agreeing.append(item)
                if cfg.get("early_return", True):
                    break

        if not agreeing:
            return ParserResult(findings=[], parse_errors=errors)

        best = agreeing[0]
        confidence = min(0.5 + 0.15 * len(agreeing), 0.95)
        finding = FindingCandidate(
            file_path=file_path,
            line_start=line_start,
            line_end=line_end,
            snippet=code[:400],
            title=f"{best.cwe} (knowledge-matched)",
            category="vulrag",
            cwe=best.cwe,
            severity=best.severity or "high",
            description=(
                f"Vul-RAG matched a known vulnerability pattern: "
                f"{best.vulnerability_cause_description} "
                f"Fix: {best.solution}"
            ).strip(),
            recommendation=best.solution,
            confidence=confidence,
            metadata={
                "detector": "vulrag",
                "matched_source": best.source,
                "agree_count": len(agreeing),
            },
        )
        return ParserResult(findings=[finding], parse_errors=errors)

    def _extract_semantics(
        self, code: str, language: str, llm_model_id: str, cfg: Dict[str, Any]
    ) -> str:
        """Optionally ask the LLM for functional-semantics to use as the query."""
        prompt = (
            "In one or two sentences, describe the functional purpose of this "
            f"{language} code (what it does), for use as a search query.\n\n"
            f"```{language}\n{code[:4000]}\n```"
        )
        try:
            return call_llm(llm_model_id, prompt) or code
        except Exception:
            return code
