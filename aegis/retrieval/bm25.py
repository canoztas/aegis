"""Dependency-free BM25 (Okapi) retriever.

Vul-RAG's released code uses rank_bm25 + spaCy; to keep Aegis's footprint small
and the detector runnable offline (no model download), we ship a self-contained
BM25 with simple alphanumeric tokenization. If rank_bm25/spaCy are later desired
for parity, they can back the same VulRagService interface.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Tuple

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric/underscore tokenization (works for prose + code)."""
    if not text:
        return []
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class BM25:
    """Okapi BM25 over a fixed corpus of pre-tokenized documents."""

    def __init__(self, corpus_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs = corpus_tokens
        self.N = len(corpus_tokens)
        self.doc_len = [len(d) for d in corpus_tokens]
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0
        self.tf = [Counter(d) for d in corpus_tokens]

        df: Counter = Counter()
        for doc in corpus_tokens:
            df.update(set(doc))
        # BM25 idf with +1 to keep it non-negative for common terms.
        self.idf = {
            term: math.log(1 + (self.N - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def _score(self, query_tokens: List[str], idx: int) -> float:
        if not self.avgdl:
            return 0.0
        doc_tf = self.tf[idx]
        dl = self.doc_len[idx]
        score = 0.0
        for term in query_tokens:
            f = doc_tf.get(term)
            if not f:
                continue
            idf = self.idf.get(term, 0.0)
            denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score += idf * (f * (self.k1 + 1)) / denom
        return score

    def top_k(self, query_tokens: List[str], k: int = 3) -> List[Tuple[int, float]]:
        """Return up to ``k`` (doc_index, score) pairs with score > 0, best first."""
        scored = [
            (idx, self._score(query_tokens, idx)) for idx in range(self.N)
        ]
        scored = [(idx, sc) for idx, sc in scored if sc > 0]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]
