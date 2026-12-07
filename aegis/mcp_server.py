"""Aegis as an MCP server: consensus SAST as a tool an agent can call.

Run it next to a running Aegis instance (it talks to Aegis over HTTP, so the
models stay loaded in the Aegis process and scans show up in its history):

    python -m aegis.mcp_server                      # stdio transport
    AEGIS_URL=http://127.0.0.1:5000 python -m aegis.mcp_server

Register it with an MCP client, e.g. Claude Code:

    claude mcp add aegis -- python -m aegis.mcp_server

Tools:
    aegis_list_models   which models are registered and usable
    aegis_scan          scan a file or directory with a panel, return the
                        consensus findings plus where the panel disagreed
    aegis_get_scan      fetch the result of an earlier (or still running) scan
"""
from __future__ import annotations

import io
import os
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from mcp.server.fastmcp import FastMCP

AEGIS_URL = os.environ.get("AEGIS_URL", "http://127.0.0.1:5000").rstrip("/")
HTTP_TIMEOUT = 30

# Mirrors the extensions Aegis extracts from an upload (aegis/utils/helpers.py).
SOURCE_EXTENSIONS = {
    "py", "js", "ts", "java", "cpp", "c", "cs", "php", "rb", "go", "rs", "sql",
    "sh", "bash", "ps1", "html", "css", "jsx", "tsx", "vue", "swift", "kt", "scala",
}
SKIP_DIRS = {
    "node_modules", "venv", "env", "__pycache__", "dist", "build", "target",
    "vendor", "site-packages",
}
MAX_FILES = 400
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # Aegis rejects uploads over 16 MiB
STRATEGIES = {"union", "majority_vote", "weighted_vote", "judge"}
TERMINAL_STATES = {"completed", "failed", "cancelled"}

mcp = FastMCP(
    "aegis",
    instructions=(
        "Aegis runs a panel of different AI models over source code and merges "
        "their findings with a consensus strategy. Call aegis_list_models to "
        "see the panel, then aegis_scan on a file or directory. Findings marked "
        "'contested' are ones the models split on: verify those yourself."
    ),
)


class AegisError(RuntimeError):
    """A problem talking to Aegis, phrased for the calling agent."""


def _request(method: str, path: str, **kwargs: Any) -> Dict[str, Any]:
    try:
        resp = requests.request(method, f"{AEGIS_URL}{path}", timeout=HTTP_TIMEOUT, **kwargs)
    except requests.RequestException as exc:
        raise AegisError(
            f"Cannot reach Aegis at {AEGIS_URL} ({exc.__class__.__name__}). "
            "Start it with `python app.py`, or set AEGIS_URL."
        ) from exc
    try:
        data = resp.json()
    except ValueError:
        raise AegisError(f"Aegis returned HTTP {resp.status_code} with a non-JSON body")
    if resp.status_code >= 400:
        raise AegisError(f"Aegis error (HTTP {resp.status_code}): {data.get('error', data)}")
    return data


def _collect_sources(target: Path) -> List[Path]:
    if target.is_file():
        return [target]
    files: List[Path] = []
    for root, dirs, names in os.walk(target):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS)
        for name in sorted(names):
            if name.startswith("."):
                continue
            if name.rsplit(".", 1)[-1].lower() in SOURCE_EXTENSIONS and "." in name:
                files.append(Path(root) / name)
    return files


def _zip_sources(target: Path) -> tuple[bytes, int]:
    """Zip the source files under ``target`` in memory. Returns (bytes, file count)."""
    files = _collect_sources(target)
    if not files:
        raise AegisError(f"No source files found under {target}")
    if len(files) > MAX_FILES:
        raise AegisError(
            f"{len(files)} source files under {target}; the limit is {MAX_FILES}. "
            "Scan a narrower directory."
        )
    # Empty files (package markers) would cost a model call each for nothing.
    files = [p for p in files if p.stat().st_size > 0]
    if not files:
        raise AegisError(f"No non-empty source files found under {target}")
    base = target.parent if target.is_file() else target
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            zf.write(path, path.relative_to(base).as_posix())
    data = buf.getvalue()
    if len(data) > MAX_UPLOAD_BYTES:
        raise AegisError(
            f"Sources under {target} zip to {len(data) // (1024 * 1024)} MiB; "
            "the limit is 15 MiB. Scan a narrower directory."
        )
    return data, len(files)


def _usable_models() -> List[Dict[str, Any]]:
    models = _request("GET", "/api/models").get("models", [])
    return [m for m in models if str(m.get("status", "")).lower() != "disabled"]


def _summarise(scan_id: str, result: Dict[str, Any], max_findings: int) -> Dict[str, Any]:
    """Shape a scan result for an agent: findings first, then where models split."""
    agreement = result.get("agreement") or {}
    findings = []
    for f in (result.get("consensus_findings") or [])[:max_findings]:
        info = f.get("agreement") or {}
        findings.append({
            "title": f.get("name"),
            "severity": f.get("severity"),
            "cwe": f.get("cwe"),
            "file": f.get("file"),
            "lines": [f.get("start_line"), f.get("end_line")],
            "confidence": f.get("confidence"),
            "description": f.get("message"),
            "reported_by": info.get("supporters") or f.get("contributing_models") or [],
            "silent_models": info.get("dissenters", []),
            "agreement": info.get("score"),
            "agreement_status": info.get("status"),
        })

    dropped = [
        {
            "title": c.get("name"), "severity": c.get("severity"), "cwe": c.get("cwe"),
            "file": c.get("file"), "lines": [c.get("start_line"), c.get("end_line")],
            "reported_by": c.get("supporters", []), "agreement": c.get("agreement"),
        }
        for c in agreement.get("clusters", [])
        if not c.get("in_consensus")
    ][:max_findings]

    total = len(result.get("consensus_findings") or [])
    return {
        "scan_id": scan_id,
        "status": "completed",
        "report_url": f"{AEGIS_URL}/scan/{scan_id}",
        "strategy": agreement.get("strategy") or (result.get("scan_metadata") or {}).get("consensus_strategy"),
        "panel": agreement.get("panel", []),
        "summary": {
            "findings": total,
            **{k: v for k, v in (agreement.get("summary") or {}).items() if k != "total"},
        },
        "kept_by_strategy": agreement.get("what_if", {}),
        "findings": findings,
        "findings_truncated": max(0, total - len(findings)),
        "dropped_by_strategy": dropped,
        "note": agreement.get("note"),
    }


@mcp.tool()
def aegis_list_models() -> Dict[str, Any]:
    """List the models registered in Aegis that a scan can use.

    Returns each model's id (pass these to aegis_scan), display name, type and
    roles. Models with the 'judge' role can be used as judge_model.
    """
    try:
        models = _usable_models()
    except AegisError as exc:
        return {"error": str(exc)}
    return {
        "aegis_url": AEGIS_URL,
        "models": [
            {
                "model_id": m.get("model_id"),
                "name": m.get("display_name"),
                "type": m.get("model_type"),
                "roles": m.get("roles", []),
            }
            for m in models
        ],
    }


@mcp.tool()
def aegis_scan(
    path: str,
    models: Optional[List[str]] = None,
    strategy: str = "union",
    judge_model: Optional[str] = None,
    wait_seconds: int = 600,
    max_findings: int = 50,
) -> Dict[str, Any]:
    """Scan a source file or directory with a panel of AI models and return the consensus.

    Args:
        path: Absolute path to a source file or a directory to scan.
        models: Model ids to run (see aegis_list_models). Omit to use every
            registered model; two or more are needed for a meaningful consensus.
        strategy: How findings are merged: 'union' (keep everything),
            'majority_vote' (at least two models agree), 'weighted_vote'
            (over half the panel's weight agrees), or 'judge' (judge_model
            adjudicates every candidate against the code).
        judge_model: Model id of the judge; required for strategy='judge'.
        wait_seconds: How long to wait for the scan. If it is still running
            afterwards, the scan id is returned: poll it with aegis_get_scan.
        max_findings: Cap on findings returned (most severe first).

    Returns the consensus findings, each with the models that reported it and
    the models that stayed silent, plus the findings the strategy dropped.
    """
    try:
        if strategy not in STRATEGIES:
            raise AegisError(f"Unknown strategy '{strategy}'. Use one of: {', '.join(sorted(STRATEGIES))}")
        if strategy == "judge" and not judge_model:
            raise AegisError("strategy='judge' needs judge_model (a model id with the 'judge' role)")

        target = Path(path).expanduser()
        if not target.exists():
            raise AegisError(f"Path does not exist: {target}")

        if not models:
            models = [m["model_id"] for m in _usable_models() if m.get("model_id")]
            if not models:
                raise AegisError("No models are registered in Aegis. Add some on its Models page.")

        payload, file_count = _zip_sources(target)
        form = {"models": ",".join(models), "consensus_strategy": strategy}
        if judge_model:
            form["judge_model_id"] = judge_model
        started = _request(
            "POST", "/api/scan",
            data=form,
            files={"file": (f"{target.name or 'scan'}.zip", payload, "application/zip")},
        )
        scan_id = started["scan_id"]
    except AegisError as exc:
        return {"error": str(exc)}

    result = _wait_for_scan(scan_id, wait_seconds, max_findings)
    result.setdefault("files_scanned", file_count)
    return result


def _wait_for_scan(scan_id: str, wait_seconds: int, max_findings: int) -> Dict[str, Any]:
    deadline = time.monotonic() + max(0, wait_seconds)
    status = "pending"
    while True:
        try:
            status = _request("GET", f"/api/scan/{scan_id}/status").get("status") or status
            if status == "completed":
                return _summarise(scan_id, _request("GET", f"/api/scan/{scan_id}"), max_findings)
        except AegisError as exc:
            return {"scan_id": scan_id, "error": str(exc)}
        if status in TERMINAL_STATES:
            return {"scan_id": scan_id, "status": status, "report_url": f"{AEGIS_URL}/scan/{scan_id}"}
        if time.monotonic() >= deadline:
            return {
                "scan_id": scan_id,
                "status": status,
                "message": "Scan still running. Call aegis_get_scan with this scan_id to collect the result.",
                "progress_url": f"{AEGIS_URL}/scan/{scan_id}/progress",
            }
        time.sleep(2)


@mcp.tool()
def aegis_get_scan(scan_id: str, wait_seconds: int = 0, max_findings: int = 50) -> Dict[str, Any]:
    """Get the result of a scan by id (from aegis_scan or the Aegis history page).

    Args:
        scan_id: The scan to fetch.
        wait_seconds: If the scan is still running, wait up to this long for it.
        max_findings: Cap on findings returned.
    """
    return _wait_for_scan(scan_id, wait_seconds, max_findings)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
