"""Tests for the demo-target ground truth and scorer."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import score_demo_scan as sds  # noqa: E402

TARGET = ROOT / "test-cases" / "demo-target"
ENTRIES = json.loads((TARGET / "ground_truth.json").read_text(encoding="utf-8"))["entries"]


def _finding(file, start, end, cwe="CWE-89"):
    return {"name": "x", "severity": "high", "cwe": cwe, "file": file, "start_line": start,
            "end_line": end, "message": "m", "confidence": 0.9, "fingerprint": f"{file}:{start}"}


def test_ground_truth_points_at_real_code():
    """Every labelled span must exist and start on its function, so labels can't drift."""
    assert len(ENTRIES) == 15
    for e in ENTRIES:
        lines = (TARGET / e["file"]).read_text(encoding="utf-8").splitlines()
        assert 1 <= e["start_line"] <= e["end_line"] <= len(lines), e["id"]
        span = "\n".join(lines[e["start_line"] - 1: e["end_line"]])
        assert e["function"] in span, e["id"]
        for line in e.get("vuln_lines", []):
            assert e["start_line"] <= line <= e["end_line"], e["id"]
        assert e["label"] in ("vuln", "safe")


def test_score_counts_hits_decoys_and_misses():
    scan = {
        "scan_metadata": {"models": ["sharp", "noisy", "silent"], "consensus_strategy": "union"},
        "per_model_findings": {
            # Zip paths carry a prefix; matching is by path suffix.
            "sharp": [_finding("demo-target/storefront_django/reports/views.py", 15, 20)],
            "noisy": [
                _finding("demo-target/storefront_django/reports/views.py", 17, 17),
                _finding("demo-target/storefront_django/orders/views.py", 15, 15),  # decoy
                _finding("demo-target/portal_flask/app.py", 3, 3),                  # unlabelled
            ],
        },
        "consensus_findings": [_finding("demo-target/storefront_django/reports/views.py", 15, 20)],
    }
    results = sds.score_scan(scan, ENTRIES)
    sharp, noisy, silent = (results[f"model  {m}"] for m in ("sharp", "noisy", "silent"))
    assert sharp["found"] == ["real-sqli"] and sharp["decoys_flagged"] == [] and sharp["precision"] == 1.0
    assert noisy["decoys_flagged"] == ["phantom-sqli"] and noisy["unlabelled_findings"] == 1
    assert noisy["precision"] == 0.5
    assert silent["total_findings"] == 0 and silent["recall"] == 0.0
    # Majority keeps what two models agree on and drops the lone decoy.
    assert results["replay union"]["decoys_flagged"] == ["phantom-sqli"]
    assert results["replay majority_vote"]["found"] == ["real-sqli"]
    assert results["replay majority_vote"]["decoys_flagged"] == []


def test_strict_requires_cwe_family():
    entry = next(e for e in ENTRIES if e["id"] == "real-sqli")
    wrong = [sds.Finding.from_dict(_finding("storefront_django/reports/views.py", 15, 20, cwe="CWE-79"))]
    related = [sds.Finding.from_dict(_finding("storefront_django/reports/views.py", 15, 20, cwe="CWE-564"))]
    assert sds.score(wrong, [entry])["found"] == ["real-sqli"]
    assert sds.score(wrong, [entry], strict=True)["found"] == []
    assert sds.score(related, [entry], strict=True)["found"] == ["real-sqli"]
