"""Vul-RAG knowledge base loader + retrieval service.

Loads structured CVE knowledge items (functional semantics / vulnerability cause /
fixing solution) and serves BM25 retrieval over them. Used by:
  * the standalone Vul-RAG detector lane, and
  * the shared retrieval-augmentation of other LLM lanes.

The released Vul-RAG KB (10 Linux-kernel CWE files) can be dropped into a kb
directory and pointed at via ``kb_path``; a small PHP sample ships under
``aegis/retrieval/kb/`` so the detector works out of the box.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from aegis.retrieval.bm25 import BM25, tokenize

_DEFAULT_KB_DIR = os.path.join(os.path.dirname(__file__), "kb")


@dataclass
class KnowledgeItem:
    cwe: str
    functional_semantics: str
    vulnerability_cause_description: str
    trigger_condition: str = ""
    specific_code_behavior: str = ""
    solution: str = ""
    severity: str = "high"
    source: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)

    def document(self) -> str:
        """Concatenated text used to build the retrieval index for this item."""
        return " ".join(
            p for p in (
                self.functional_semantics,
                self.vulnerability_cause_description,
                self.trigger_condition,
                self.specific_code_behavior,
                self.raw.get("code_before", ""),
            ) if p
        )


def _coerce_item(data: Dict[str, Any]) -> Optional[KnowledgeItem]:
    if not isinstance(data, dict):
        return None
    cause = data.get("vulnerability_cause_description") or data.get("cause") or ""
    fsem = data.get("functional_semantics") or data.get("purpose") or ""
    if not (cause or fsem):
        return None
    return KnowledgeItem(
        cwe=str(data.get("cwe", "CWE-000")),
        functional_semantics=fsem,
        vulnerability_cause_description=cause,
        trigger_condition=data.get("trigger_condition", "") or data.get("trigger", ""),
        specific_code_behavior=data.get("specific_code_behavior", ""),
        solution=data.get("solution", "") or data.get("fix", ""),
        severity=str(data.get("severity", "high")).lower(),
        source=data.get("cve", "") or data.get("source", ""),
        raw=data,
    )


class VulRagService:
    """Holds a KB and answers BM25 retrieval queries."""

    def __init__(self, items: List[KnowledgeItem]):
        self.items = items
        self._bm25 = BM25([tokenize(it.document()) for it in items]) if items else None

    @classmethod
    def from_paths(cls, paths: Optional[List[str]] = None) -> "VulRagService":
        """Load KB items from files/dirs (defaults to the bundled sample KB)."""
        paths = paths or [_DEFAULT_KB_DIR]
        files: List[str] = []
        for p in paths:
            if not p:
                continue
            if os.path.isdir(p):
                files.extend(
                    os.path.join(p, n) for n in sorted(os.listdir(p))
                    if n.endswith(".json")
                )
            elif os.path.isfile(p):
                files.append(p)

        items: List[KnowledgeItem] = []
        for path in files:
            try:
                with open(path, encoding="utf-8") as fh:
                    payload = json.load(fh)
            except Exception:
                continue
            records = payload.get("items", payload) if isinstance(payload, dict) else payload
            if not isinstance(records, list):
                continue
            for rec in records:
                item = _coerce_item(rec)
                if item:
                    items.append(item)
        return cls(items)

    def retrieve(
        self, query: str, top_k: int = 3, cwe: Optional[str] = None
    ) -> List[KnowledgeItem]:
        """Return up to ``top_k`` most similar knowledge items (optionally CWE-filtered)."""
        if not self._bm25 or not self.items:
            return []
        ranked = self._bm25.top_k(tokenize(query), k=max(top_k * 3, top_k))
        results: List[KnowledgeItem] = []
        for idx, _score in ranked:
            item = self.items[idx]
            if cwe and item.cwe != cwe:
                continue
            results.append(item)
            if len(results) >= top_k:
                break
        return results


# Cache services by their resolved KB path key so indices build once.
_SERVICE_CACHE: Dict[str, VulRagService] = {}


def get_service(kb_path: Optional[str] = None) -> VulRagService:
    """Return a cached VulRagService for ``kb_path`` (or the bundled sample KB)."""
    paths = [kb_path] if kb_path else [_DEFAULT_KB_DIR]
    key = "|".join(paths)
    if key not in _SERVICE_CACHE:
        _SERVICE_CACHE[key] = VulRagService.from_paths(paths)
    return _SERVICE_CACHE[key]
