"""Dataset loaders for the eval harness.

A generic JSONL loader plus adapters for PrimeVul (pairwise), CWE-Bench-Java, and
PairVul. The benchmark datasets are large downloads; the adapters use the
HuggingFace ``datasets`` library when available and otherwise raise an
informative error. Export any dataset to JSONL (fields: id, code, language,
label, file?, vuln_lines?, cwe?, pair_id?) to run fully offline.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from aegis.eval.schema import EvalSample


def _row_to_sample(row: Dict[str, Any], idx: int, default_language: str) -> Optional[EvalSample]:
    code = row.get("code") or row.get("func") or row.get("function") or ""
    if not code:
        return None
    label = row.get("label")
    if label in (0, 1):  # PrimeVul/BigVul convention: 1 = vulnerable
        label = "vuln" if label == 1 else "safe"
    label = label or ("vuln" if row.get("is_vulnerable") else "safe")
    return EvalSample(
        id=str(row.get("id", row.get("idx", idx))),
        code=code,
        language=str(row.get("language", default_language)),
        label="vuln" if str(label).lower() in ("vuln", "vulnerable", "1", "true") else "safe",
        file=str(row.get("file", row.get("file_name", f"sample_{idx}"))),
        vuln_lines=list(row.get("vuln_lines", row.get("flaw_lines", [])) or []),
        cwe=row.get("cwe") or row.get("cwe_id"),
        pair_id=row.get("pair_id") or row.get("commit_id") or row.get("cve"),
    )


def load_jsonl(path: str, default_language: str = "c") -> List[EvalSample]:
    """Load a JSONL file into EvalSamples (skips rows without code)."""
    samples: List[EvalSample] = []
    with open(path, encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            sample = _row_to_sample(row, idx, default_language)
            if sample:
                samples.append(sample)
    return samples


def _load_hf(dataset: str, split: str, default_language: str, **kwargs) -> List[EvalSample]:
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            f"loading '{dataset}' needs the 'datasets' package "
            f"(pip install datasets), or export it to JSONL and use load_jsonl()"
        ) from exc
    ds = load_dataset(dataset, split=split, **kwargs)
    out: List[EvalSample] = []
    for idx, row in enumerate(ds):
        sample = _row_to_sample(dict(row), idx, default_language)
        if sample:
            out.append(sample)
    return out


def load_primevul(split: str = "test") -> List[EvalSample]:
    """PrimeVul (pairwise C/C++). Requires 'datasets' or a JSONL export."""
    return _load_hf("colin/PrimeVul", split, "c")


def load_pairvul(split: str = "test") -> List[EvalSample]:
    """PairVul (paired vulnerable/patched). Requires 'datasets' or a JSONL export."""
    return _load_hf("KnowledgeRAG4LLMVulD/PairVul", split, "c")


def load_cwe_bench_java(split: str = "test") -> List[EvalSample]:
    """CWE-Bench-Java. Requires 'datasets' or a JSONL export."""
    return _load_hf("iris-sast/CWE-Bench-Java", split, "java")


DATASET_LOADERS = {
    "primevul": load_primevul,
    "pairvul": load_pairvul,
    "cwe-bench-java": load_cwe_bench_java,
}
