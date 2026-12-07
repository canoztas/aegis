#!/usr/bin/env python3
"""Run the demo scan scenarios against a running Aegis and score each one.

Scenarios live in test-cases/demo-scenarios/scenarios.json: a target, a
consensus strategy and a panel. Each run uploads the target, waits for the
scan, then prints how many real vulnerabilities and how many decoys every
model and every strategy reported.

    python scripts/run_demo_scenarios.py --list
    python scripts/run_demo_scenarios.py panel-split patch-review
    python scripts/run_demo_scenarios.py --all --url http://127.0.0.1:5050
    python scripts/run_demo_scenarios.py native --models ollama:qwen3-coder:30b,hf:vulberta

Results are appended to test-cases/demo-scenarios/results.json so the scan ids
are at hand during the demo. The corpora are small: the numbers illustrate how
a panel behaves on these targets, they are not a benchmark.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

TEST_CASES = REPO_ROOT / "test-cases"
SCENARIOS_FILE = TEST_CASES / "demo-scenarios" / "scenarios.json"
RESULTS_FILE = TEST_CASES / "demo-scenarios" / "results.json"
SOURCE_SUFFIXES = {".py", ".c", ".h", ".js", ".html"}
FAILED_STATES = {"failed", "error", "cancelled"}


def _matches(model: Dict[str, Any], selectors: List[str]) -> bool:
    haystack = " ".join(
        str(model.get(k) or "") for k in ("model_id", "display_name", "model_type", "provider")
    ).lower()
    return any(sel == "*" or sel.lower() in haystack for sel in selectors)


def pick_panel(models: List[Dict[str, Any]], scenario: Dict[str, Any]) -> List[str]:
    exclude = scenario.get("exclude") or []
    return [
        m["model_id"] for m in models
        if _matches(m, scenario.get("panel") or ["*"]) and not (exclude and _matches(m, exclude))
    ]


def pick_judge(models: List[Dict[str, Any]], scenario: Dict[str, Any]) -> Optional[str]:
    """First preference in the scenario's 'judge' list that a registered model satisfies."""
    judges = [m for m in models if "judge" in [str(r).lower() for r in m.get("roles") or []]] or models
    for selector in scenario.get("judge") or ["*"]:
        for model in judges:
            if _matches(model, [selector]):
                return model["model_id"]
    return None


def zip_target(target: Path) -> bytes:
    import io
    import zipfile

    files = sorted(
        p for p in target.rglob("*")
        if p.is_file() and p.suffix in SOURCE_SUFFIXES and "__pycache__" not in p.parts and p.stat().st_size > 0
    )
    if not files:
        raise SystemExit(f"no source files under {target}")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            zf.write(path, path.relative_to(target.parent).as_posix())
    return buf.getvalue()


def run_scenario(scenario: Dict[str, Any], args: argparse.Namespace, models: List[Dict[str, Any]]) -> Dict[str, Any]:
    import requests

    from score_demo_scan import print_table, score_scan

    target = TEST_CASES / scenario["target"]
    panel = args.models.split(",") if args.models else pick_panel(models, scenario)
    print(f"\n=== {scenario['id']}: {scenario['title']} ===")
    print(scenario["story"])
    if not panel:
        print("skipped: no registered model matches this scenario's panel")
        return {"scenario": scenario["id"], "status": "skipped"}

    form = {"models": ",".join(panel), "consensus_strategy": scenario["strategy"]}
    if scenario["strategy"] == "judge":
        judge = args.judge or pick_judge(models, scenario)
        if not judge:
            print("skipped: no judge model available")
            return {"scenario": scenario["id"], "status": "skipped"}
        form["judge_model_id"] = judge
        print(f"judge: {judge}")
    if scenario["strategy"] == "cascade":
        # The server only auto-builds a cascade from symbolic detectors
        # (semgrep/joern/codeql); without them it refuses the scan. Split the
        # panel by role: triage models form pass 1, the rest pass 2.
        roles = {m["model_id"]: set(m.get("roles") or []) for m in models}
        pass1 = [m for m in panel if "triage" in roles.get(m, set())]
        pass2 = [m for m in panel if m not in pass1]
        if not pass1 or not pass2:
            print("skipped: cascade needs at least one triage model and one other model")
            return {"scenario": scenario["id"], "status": "skipped"}
        form["pass1_models"] = ",".join(pass1)
        form["pass2_models"] = ",".join(pass2)
        print(f"pass 1: {', '.join(pass1)}   pass 2: {', '.join(pass2)}")
    print(f"target: {scenario['target']}   strategy: {scenario['strategy']}   panel: {', '.join(panel)}")

    base = args.url.rstrip("/")
    started = time.monotonic()
    resp = requests.post(
        f"{base}/api/scan", data=form, timeout=120,
        files={"file": (f"{target.name}.zip", zip_target(target), "application/zip")},
    )
    if resp.status_code >= 400:
        print(f"scan was refused ({resp.status_code}): {resp.text[:300]}")
        return {"scenario": scenario["id"], "status": "refused"}
    scan_id = resp.json()["scan_id"]
    print(f"scan: {base}/scan/{scan_id}")

    status = "pending"
    while time.monotonic() - started < args.timeout:
        status = requests.get(f"{base}/api/scan/{scan_id}/status", timeout=30).json().get("status") or status
        if status == "completed" or status in FAILED_STATES:
            break
        time.sleep(3)
    elapsed = round(time.monotonic() - started, 1)
    record: Dict[str, Any] = {
        "scenario": scenario["id"], "scan_id": scan_id, "status": status,
        "seconds": elapsed, "strategy": scenario["strategy"], "panel": panel,
    }
    if status != "completed":
        print(f"scan ended as '{status}' after {elapsed}s; open the scan page for details")
        return record

    scan = requests.get(f"{base}/api/scan/{scan_id}", timeout=60).json()
    with open(target / "ground_truth.json", encoding="utf-8") as fh:
        entries = json.load(fh)["entries"]
    results = score_scan(scan, entries)
    print(f"completed in {elapsed}s")
    print_table(results, entries, details=args.details)
    record["scores"] = {
        name: {"found": len(r["found"]), "decoys": len(r["decoys_flagged"]),
               "precision": round(r["precision"], 3), "recall": round(r["recall"], 3)}
        for name, r in results.items()
    }
    return record


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenarios", nargs="*", help="Scenario ids to run")
    ap.add_argument("--all", action="store_true", help="Run every scenario in order")
    ap.add_argument("--list", action="store_true", help="List scenarios and exit")
    ap.add_argument("--url", default=os.environ.get("AEGIS_URL", "http://127.0.0.1:5050"), help="Aegis base URL")
    ap.add_argument("--models", help="Comma-separated model ids; overrides the scenario's panel")
    ap.add_argument("--judge", help="Judge model id; overrides the scenario's choice")
    ap.add_argument("--timeout", type=int, default=1800, help="Seconds to wait for one scan")
    ap.add_argument("--details", action="store_true", help="List found / missed / decoy ids per row")
    args = ap.parse_args()

    with open(SCENARIOS_FILE, encoding="utf-8") as fh:
        scenarios = json.load(fh)["scenarios"]
    if args.list or not (args.all or args.scenarios):
        for s in scenarios:
            print(f"{s['id']:<14}{s['strategy']:<15}{s['target']:<30}{s['title']}")
        return 0

    by_id = {s["id"]: s for s in scenarios}
    unknown = [name for name in args.scenarios if name not in by_id]
    if unknown:
        ap.error(f"unknown scenario(s): {', '.join(unknown)}; see --list")
    chosen = scenarios if args.all else [by_id[name] for name in args.scenarios]

    import requests

    try:
        listing = requests.get(f"{args.url.rstrip('/')}/api/models", timeout=30).json()
    except requests.RequestException as exc:
        print(f"cannot reach Aegis at {args.url}: {exc}", file=sys.stderr)
        return 1
    models = [
        m for m in listing.get("models", [])
        if m.get("model_id") and str(m.get("status", "")).lower() != "disabled"
    ]
    if not models and not args.models:
        print("no models are registered in Aegis; add some on the Models page", file=sys.stderr)
        return 1

    records = [run_scenario(s, args, models) for s in chosen]
    history = json.loads(RESULTS_FILE.read_text(encoding="utf-8")) if RESULTS_FILE.exists() else []
    history.extend({**r, "at": time.strftime("%Y-%m-%d %H:%M:%S")} for r in records)
    RESULTS_FILE.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(f"\nresults appended to {RESULTS_FILE}")
    return 0 if all(r.get("status") == "completed" for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
