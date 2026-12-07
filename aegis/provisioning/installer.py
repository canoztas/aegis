"""One-command provisioning for the external symbolic engines.

Nobody wants to install Semgrep, Joern, and CodeQL by hand, so Aegis can fetch
them itself into a local tools cache and point the detectors at them:

    python -m aegis.provisioning install --all
    python -m aegis.provisioning status

or programmatically via :func:`install` / :func:`status`, or over HTTP via the
``/api/tools`` routes. Installed binaries are discovered automatically by
:func:`resolve_binary`, which the Semgrep/Joern/CodeQL clients consult before
falling back to ``AEGIS_*_PATH`` env vars and ``PATH``.

Design notes:
  * Semgrep installs via ``pip`` (pure Python package).
  * Joern and CodeQL are downloaded from their GitHub release archives (stdlib
    urllib + zipfile — no extra deps) into the tools cache.
  * Joern requires a JVM; :func:`check_prerequisites` reports it (we don't
    auto-install a JRE).
  * Everything is availability-gated and idempotent (re-running skips installed
    tools unless ``force``).
"""

from __future__ import annotations

import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Per-tool provisioning spec.
TOOLCHAIN: Dict[str, Dict[str, Any]] = {
    "semgrep": {
        "method": "pip",
        "package": "semgrep",
        "env": "AEGIS_SEMGREP_PATH",
        "which": "semgrep",
    },
    "joern": {
        "method": "archive",
        "url": "https://github.com/joernio/joern/releases/latest/download/joern-cli.zip",
        "archive": "zip",
        "binary": {"posix": "joern-cli/joern", "nt": "joern-cli/joern.bat"},
        "env": "AEGIS_JOERN_PATH",
        "which": "joern",
        "requires": ["java"],
    },
    "codeql": {
        "method": "archive",
        # {plat} filled from the running platform.
        "url_template": "https://github.com/github/codeql-cli-binaries/releases/latest/download/codeql-{plat}.zip",
        "plat": {"Linux": "linux64", "Windows": "win64", "Darwin": "osx64"},
        "archive": "zip",
        "binary": {"posix": "codeql/codeql", "nt": "codeql/codeql.exe"},
        "env": "AEGIS_CODEQL_PATH",
        "which": "codeql",
    },
}

TOOLS = list(TOOLCHAIN)


class ProvisioningError(RuntimeError):
    """Raised when a tool cannot be provisioned."""


def tools_dir() -> str:
    """Directory holding provisioned tool installs (override with AEGIS_TOOLS_DIR)."""
    return os.environ.get("AEGIS_TOOLS_DIR") or str(_PROJECT_ROOT / "tools_cache")


def _os_key() -> str:
    return "nt" if os.name == "nt" else "posix"


def _archive_binary_path(tool: str) -> Optional[str]:
    """Relative path of the binary inside an archive tool's install dir."""
    spec = TOOLCHAIN.get(tool, {})
    mapping = spec.get("binary")
    return mapping.get(_os_key()) if mapping else None


def provisioned_binary(tool: str) -> Optional[str]:
    """Path to the binary if this tool was installed into the tools cache."""
    spec = TOOLCHAIN.get(tool)
    if not spec:
        return None
    if spec["method"] == "pip":
        # pip installs onto PATH / the venv scripts dir; not in the cache tree.
        return None
    rel = _archive_binary_path(tool)
    if not rel:
        return None
    candidate = os.path.join(tools_dir(), tool, rel)
    return candidate if os.path.isfile(candidate) else None


def resolve_binary(tool: str) -> Optional[str]:
    """Locate a tool: provisioned cache -> AEGIS_*_PATH env -> PATH. None if absent."""
    spec = TOOLCHAIN.get(tool)
    if not spec:
        return None
    cached = provisioned_binary(tool)
    if cached:
        return cached
    env_var = spec.get("env")
    explicit = os.environ.get(env_var) if env_var else None
    if explicit and (os.path.isfile(explicit) or shutil.which(explicit)):
        return explicit if os.path.isfile(explicit) else shutil.which(explicit)
    which_name = spec.get("which", tool)
    return shutil.which(which_name)


def is_installed(tool: str) -> bool:
    return resolve_binary(tool) is not None


def check_prerequisites(tool: str) -> List[str]:
    """Return the list of missing prerequisites (e.g. ['java'] for Joern)."""
    spec = TOOLCHAIN.get(tool, {})
    missing = []
    for prereq in spec.get("requires", []):
        if shutil.which(prereq) is None:
            missing.append(prereq)
    return missing


def _codeql_url() -> Optional[str]:
    spec = TOOLCHAIN["codeql"]
    plat = spec["plat"].get(platform.system())
    if not plat:
        return None
    return spec["url_template"].format(plat=plat)


def download_url(tool: str) -> Optional[str]:
    """The archive download URL for the running platform (None for pip tools)."""
    spec = TOOLCHAIN.get(tool, {})
    if spec.get("method") != "archive":
        return None
    if "url" in spec:
        return spec["url"]
    if tool == "codeql":
        return _codeql_url()
    return None


def _download(url: str, dest: str, timeout: int = 600) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "aegis-provisioner"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (trusted GitHub URL)
        if getattr(resp, "status", 200) not in (200, None):
            raise ProvisioningError(f"download failed ({resp.status}) for {url}")
        with open(dest, "wb") as fh:
            shutil.copyfileobj(resp, fh)


def _install_archive(tool: str, force: bool) -> str:
    dest_dir = os.path.join(tools_dir(), tool)
    existing = provisioned_binary(tool)
    if existing and not force:
        return existing

    url = download_url(tool)
    if not url:
        raise ProvisioningError(f"no download URL for {tool} on {platform.system()}")

    missing = check_prerequisites(tool)
    if missing:
        raise ProvisioningError(f"{tool} needs {', '.join(missing)} on PATH first")

    if force and os.path.isdir(dest_dir):
        shutil.rmtree(dest_dir, ignore_errors=True)
    os.makedirs(dest_dir, exist_ok=True)

    tmp = tempfile.mkdtemp(prefix=f"aegis_dl_{tool}_")
    archive = os.path.join(tmp, "download.zip")
    try:
        _download(url, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest_dir)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    binary = provisioned_binary(tool)
    if not binary:
        raise ProvisioningError(f"{tool} archive extracted but binary not found in {dest_dir}")
    if os.name != "nt":
        _make_executable(binary)
    return binary


def _make_executable(path: str) -> None:
    try:
        mode = os.stat(path).st_mode
        os.chmod(path, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass


def _install_pip(tool: str, force: bool) -> str:
    spec = TOOLCHAIN[tool]
    if is_installed(tool) and not force:
        return resolve_binary(tool)
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade", spec["package"]]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise ProvisioningError(f"pip install {spec['package']} failed: {proc.stderr[-500:]}")
    resolved = resolve_binary(tool)
    if not resolved:
        raise ProvisioningError(f"{tool} pip-installed but binary not found on PATH")
    return resolved


def install(tool: str, force: bool = False) -> str:
    """Install one tool; return its binary path. Idempotent unless ``force``."""
    spec = TOOLCHAIN.get(tool)
    if not spec:
        raise ProvisioningError(f"unknown tool '{tool}' (known: {', '.join(TOOLS)})")
    if spec["method"] == "pip":
        return _install_pip(tool, force)
    return _install_archive(tool, force)


def install_all(tools: Optional[List[str]] = None, force: bool = False) -> Dict[str, Dict[str, Any]]:
    """Install several tools; return a per-tool result dict (never raises)."""
    results: Dict[str, Dict[str, Any]] = {}
    for tool in (tools or TOOLS):
        try:
            path = install(tool, force=force)
            results[tool] = {"ok": True, "path": path}
        except Exception as exc:
            results[tool] = {"ok": False, "error": str(exc)}
    return results


def status() -> Dict[str, Dict[str, Any]]:
    """Report install state for every known tool (for CLI / API / UI)."""
    report: Dict[str, Dict[str, Any]] = {}
    for tool in TOOLS:
        path = resolve_binary(tool)
        source = None
        if path:
            source = "provisioned" if provisioned_binary(tool) else "path/env"
        report[tool] = {
            "installed": path is not None,
            "path": path,
            "source": source,
            "missing_prerequisites": check_prerequisites(tool),
            "download_url": download_url(tool),
        }
    return report
