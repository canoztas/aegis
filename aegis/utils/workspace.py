"""Materialize in-memory source files to a temporary on-disk tree.

The scan pipeline holds source files only in memory (``Dict[path -> content]``)
and deletes the uploaded zip immediately after extraction. Symbolic engines
(Joern, CodeQL, Semgrep) and any project-level detector need real files on disk
to run against, so project-level detectors get a throwaway directory built here
and cleaned up when the scan finishes.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import contextmanager
from typing import Dict, Iterator


def _safe_relpath(rel_path: str) -> str:
    """Sanitize a stored (relative) path into a safe on-disk sub-path.

    Strips drive letters / leading separators and drops ``.``/``..`` segments so
    a malicious or malformed path in the uploaded archive cannot escape the temp
    root (path traversal). Always returns a non-empty relative path.
    """
    normalized = str(rel_path).replace("\\", "/")
    # Drop a Windows drive prefix like "C:" if present.
    if len(normalized) >= 2 and normalized[1] == ":":
        normalized = normalized[2:]
    parts = [seg for seg in normalized.split("/") if seg not in ("", ".", "..")]
    return os.path.join(*parts) if parts else "unnamed_file"


def write_source_tree(source_files: Dict[str, str], prefix: str = "aegis_scan_") -> str:
    """Write ``{rel_path: content}`` into a fresh temp directory; return its root.

    Caller owns cleanup via :func:`cleanup_source_tree` (or use
    :func:`materialized_source_tree` for automatic teardown).
    """
    root = tempfile.mkdtemp(prefix=prefix)
    for rel_path, content in source_files.items():
        abs_path = os.path.join(root, _safe_relpath(rel_path))
        os.makedirs(os.path.dirname(abs_path) or root, exist_ok=True)
        text = content if isinstance(content, str) else str(content)
        with open(abs_path, "w", encoding="utf-8", errors="replace", newline="") as fh:
            fh.write(text)
    return root


def cleanup_source_tree(root: str) -> None:
    """Remove a directory created by :func:`write_source_tree` (best effort)."""
    if root:
        shutil.rmtree(root, ignore_errors=True)


@contextmanager
def materialized_source_tree(
    source_files: Dict[str, str], prefix: str = "aegis_scan_"
) -> Iterator[str]:
    """Context manager wrapping :func:`write_source_tree` with guaranteed cleanup."""
    root = write_source_tree(source_files, prefix=prefix)
    try:
        yield root
    finally:
        cleanup_source_tree(root)


def to_relative(abs_path: str, root: str) -> str:
    """Map a tool-reported absolute path back to the scan's relative path.

    Symbolic tools report absolute paths inside the temp tree; findings must use
    the same relative paths Aegis stored so citations and the source-viewer line
    up. Falls back to the input (normalized) when it is already relative or lies
    outside ``root``.
    """
    if not abs_path:
        return abs_path
    candidate = str(abs_path)
    try:
        if root and os.path.isabs(candidate):
            rel = os.path.relpath(candidate, root)
            if not rel.startswith(".."):
                return rel.replace("\\", "/")
    except (ValueError, OSError):
        pass
    return candidate.replace("\\", "/")
