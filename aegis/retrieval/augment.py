"""Vul-RAG shared retrieval augmentation.

Beyond the standalone Vul-RAG lane, the same KB can enrich EVERY LLM lane's
prompt: for each code chunk we retrieve the most similar CVE knowledge and
prepend it to the prompt. Because this happens at the chunk/prompt level (the
common input to all runners), it augments union / majority_vote / weighted_vote /
judge / cascade identically — it changes what the models see, not how consensus
combines them.

Enable per-scan via ``AEGIS_ENABLE_VULRAG_AUGMENT`` (env) or a settings flag.
"""

from __future__ import annotations

from typing import List, Optional

from aegis.retrieval.vulrag_service import KnowledgeItem, VulRagService, get_service


def format_knowledge(items: List[KnowledgeItem], max_items: int = 3) -> str:
    """Render retrieved knowledge items as a compact prompt block."""
    if not items:
        return ""
    lines = ["[Retrieved vulnerability knowledge — consider as context, verify against the code]"]
    for item in items[:max_items]:
        cause = item.vulnerability_cause_description.strip()
        fix = item.solution.strip()
        lines.append(f"- (CWE {item.cwe}) Cause: {cause}" + (f" | Safe when: {fix}" if fix else ""))
    return "\n".join(lines)


class VulRagAugmentor:
    """Retrieves and formats KB knowledge for a code chunk."""

    def __init__(
        self,
        service: Optional[VulRagService] = None,
        kb_path: Optional[str] = None,
        top_k: int = 20,
        max_items: int = 3,
    ):
        self.service = service or get_service(kb_path)
        self.top_k = top_k
        self.max_items = max_items

    def augment(self, code: str) -> str:
        """Return a formatted knowledge block for ``code`` (empty if nothing relevant)."""
        if not code or not self.service.items:
            return ""
        items = self.service.retrieve(code, top_k=self.top_k)
        return format_knowledge(items, max_items=self.max_items)
