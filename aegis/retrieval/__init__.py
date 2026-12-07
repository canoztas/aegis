"""Retrieval substrate for Vul-RAG (CVE knowledge base + BM25 search)."""

from aegis.retrieval.bm25 import BM25, tokenize
from aegis.retrieval.vulrag_service import VulRagService, get_service

__all__ = ["BM25", "tokenize", "VulRagService", "get_service"]
