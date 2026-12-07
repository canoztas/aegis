"""HTTP API for provisioning the external symbolic engines (one-click install).

  GET  /api/tools/status   -> per-tool install state (+ running jobs)
  POST /api/tools/install  {tools?: [...], force?: bool}  -> starts a background
                             install and returns immediately (downloads are large)
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List

from flask import Blueprint, jsonify, request

from aegis.provisioning import installer

tools_bp = Blueprint("tools", __name__, url_prefix="/api/tools")

_jobs: Dict[str, Dict[str, Any]] = {}
_jobs_lock = threading.Lock()


@tools_bp.route("/status", methods=["GET"])
def tools_status():
    with _jobs_lock:
        jobs = dict(_jobs)
    return jsonify({"tools": installer.status(), "jobs": jobs})


@tools_bp.route("/install", methods=["POST"])
def tools_install():
    data = request.get_json(silent=True) or {}
    tools: List[str] = data.get("tools") or installer.TOOLS
    force = bool(data.get("force", False))

    unknown = [t for t in tools if t not in installer.TOOLS]
    if unknown:
        return jsonify({"error": f"unknown tools: {unknown}", "known": installer.TOOLS}), 400

    def _run(targets: List[str], force_flag: bool) -> None:
        for tool in targets:
            with _jobs_lock:
                _jobs[tool] = {"state": "running"}
            try:
                path = installer.install(tool, force=force_flag)
                with _jobs_lock:
                    _jobs[tool] = {"state": "done", "path": path}
            except Exception as exc:  # report per-tool, keep going
                with _jobs_lock:
                    _jobs[tool] = {"state": "error", "error": str(exc)}

    threading.Thread(target=_run, args=(list(tools), force), daemon=True).start()
    return jsonify({"started": list(tools)}), 202
