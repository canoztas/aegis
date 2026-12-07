#!/usr/bin/env python3
"""Score a scan of the demo target against its ground truth.

Prints, for every model in the panel and for each consensus strategy, how many
of the real vulnerabilities it found and how many decoys (safe code that looks
dangerous) it flagged. The vote-based strategies are replayed from the scan's
raw per-model findings, so one scan is enough to compare them.

    python scripts/score_demo_scan.py <scan_id>                 # running Aegis
    python scripts/score_demo_scan.py <scan_id> --url http://127.0.0.1:5000
    python scripts/score_demo_scan.py --json exported_scan.json # offline
    python scripts/score_demo_scan.py <scan_id> --strict        # CWE must match too

The corpus is small (15 labelled functions), so treat the numbers as an
illustration of how the panel behaves on this target, not as a benchmark.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from aegis.consensus.engine import ConsensusEngine  # noqa: E402
from aegis.data_models import Finding, ModelResponse  # noqa: E402

DEFAULT_TRUTH = REPO_ROOT / "test-cases" / "demo-target" / "ground_truth.json"

# CWEs that describe the same weakness closely enough to count under --strict.
_CWE_FAMILIES = [
    {"89", "564", "943"},
    {"77", "78", "88"},
    {"94", "95", "1336", "74"},
    {"22", "23", "36", "73"},
    {"284", "285", "862", "863", "269", "306", "639"},
    {"798", "259", "321", "547"},
    {"119", "120", "121", "122", "125", "787", "805"},
    {"918"},
    {"79", "80"},
]


def _cwe_num(cwe: Optional[str]) -> str:
    return ConsensusEngine._normalize_cwe(cwe or "")


def _same_family(a: Optional[str], b: Optional[str]) -> bool:
    na, nb = _cwe_num(a), _cwe_num(b)
    if na == nb:
        return True
    return any(na in fam and nb in fam for fam in _CWE_FAMILIES)


def _matches(finding: Finding, entry: Dict[str, Any], strict: bool) -> bool:
    """A finding hits an entry when it is in that file and overlaps its lines."""
    f_file = (finding.file or "").replace("\\", "/")
    if not (f_file.endswith(entry["file"]) or entry["file"].endswith(f_file)):
        return False
    start = finding.start_line or 0
    end = max(finding.end_line or 0, start)
    if end < entry["start_line"] or start > entry["end_line"]:
        return False
    return _same_family(finding.cwe, entry["cwe"]) if strict else True


def score(findings: List[Finding], entries: List[Dict[str, Any]], strict: bool = False) -> Dict[str, Any]:
    """Score one detector's findings against the labelled entries."""
    vuln = [e for e in entries if e["label"] == "vuln"]
    safe = [e for e in entries if e["label"] == "safe"]
    found = [e["id"] for e in vuln if any(_matches(f, e, strict) for f in findings)]
    # A decoy counts as flagged on location alone: any finding there is a false alarm.
    flagged = [e["id"] for e in safe if any(_matches(f, e, False) for f in findings)]
    unlabelled = sum(1 for f in findings if not any(_matches(f, e, False) for e in entries))
    tp, fp = len(found), len(flagged)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / len(vuln) if vuln else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "found": found,
        "missed": [e["id"] for e in vuln if e["id"] not in found],
        "decoys_flagged": flagged,
        "unlabelled_findings": unlabelled,
        "total_findings": len(findings),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def score_scan(scan: Dict[str, Any], entries: List[Dict[str, Any]], strict: bool = False) -> Dict[str, Dict[str, Any]]:
    """Score every model, the replayed vote strategies, and the scan's own consensus."""
    per_model = {
        model_id: [Finding.from_dict(f) for f in findings]
        for model_id, findings in (scan.get("per_model_findings") or {}).items()
    }
    panel = list((scan.get("agreement") or {}).get("panel") or (scan.get("scan_metadata") or {}).get("models") or [])
    for model_id in panel:
        per_model.setdefault(model_id, [])  # ran, reported nothing

    results: Dict[str, Dict[str, Any]] = {}
    for model_id, findings in per_model.items():
        results[f"model  {model_id}"] = score(findings, entries, strict)

    responses = [ModelResponse(model_id=m, findings=f) for m, f in per_model.items()]
    engine = ConsensusEngine()
    for strategy in ("union", "majority_vote", "weighted_vote"):
        results[f"replay {strategy}"] = score(engine.merge(responses, strategy=strategy), entries, strict)

    actual = (scan.get("scan_metadata") or {}).get("consensus_strategy") or (scan.get("agreement") or {}).get("strategy")
    consensus = [Finding.from_dict(f) for f in scan.get("consensus_findings") or []]
    results[f"scan   {actual or 'consensus'} (as run)"] = score(consensus, entries, strict)
    return results


def _load_scan(args: argparse.Namespace) -> Dict[str, Any]:
    if args.json:
        with open(args.json, encoding="utf-8") as fh:
            return json.load(fh)
    url = f"{args.url.rstrip('/')}/api/scan/{args.scan_id}"
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.load(resp)


def print_table(results: Dict[str, Dict[str, Any]], entries: List[Dict[str, Any]],
                details: bool = False, strict: bool = False) -> None:
    """Print one row per detector: real vulnerabilities found, decoys flagged, P/R/F1."""
    n_vuln = sum(1 for e in entries if e["label"] == "vuln")
    n_safe = len(entries) - n_vuln
    width = max(len(name) for name in results) + 2
    print(f"{'detector'.ljust(width)}{'found':>9}{'decoys':>9}{'prec':>7}{'recall':>8}{'F1':>6}{'other':>7}")
    print("-" * (width + 46))
    for name, r in results.items():
        print(
            f"{name.ljust(width)}{len(r['found']):>4}/{n_vuln:<4}{len(r['decoys_flagged']):>4}/{n_safe:<4}"
            f"{r['precision']:>7.2f}{r['recall']:>8.2f}{r['f1']:>6.2f}{r['unlabelled_findings']:>7}"
        )
        if details:
            print(f"    found:  {', '.join(r['found']) or '-'}")
            print(f"    missed: {', '.join(r['missed']) or '-'}")
            print(f"    decoys: {', '.join(r['decoys_flagged']) or '-'}")
    print(f"\nfound = real vulnerabilities hit (of {n_vuln}); decoys = safe look-alikes flagged (of {n_safe});")
    print("other = findings outside every labelled function. Matching is by file + line overlap"
          + (" + CWE family." if strict else "."))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan_id", nargs="?", help="Scan id to fetch from a running Aegis")
    ap.add_argument("--url", default="http://127.0.0.1:5000", help="Aegis base URL")
    ap.add_argument("--json", help="Path to an exported scan JSON (instead of scan_id)")
    ap.add_argument("--truth", default=str(DEFAULT_TRUTH), help="Ground truth JSON")
    ap.add_argument("--strict", action="store_true", help="Require a matching CWE family for a hit")
    ap.add_argument("--details", action="store_true", help="List found / missed / decoy ids per row")
    args = ap.parse_args()
    if not args.scan_id and not args.json:
        ap.error("give a scan_id or --json")

    with open(args.truth, encoding="utf-8") as fh:
        entries = json.load(fh)["entries"]
    scan = _load_scan(args)
    if scan.get("error"):
        print(f"error: {scan['error']}", file=sys.stderr)
        return 1

    print_table(score_scan(scan, entries, strict=args.strict), entries, details=args.details, strict=args.strict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
