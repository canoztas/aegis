"""Joern CPG client for LLMxCPG.

Runs LLM-generated CPGQL queries against a project's Code Property Graph via the
Joern CLI (`joern --script`) and extracts source->sink flow slices with file:line
provenance. Joern is an external CLI (github.com/joernio/joern, needs a JVM);
it is availability-gated so the detector degrades gracefully when absent.

How it works: we generate a Joern Scala script that ``importCode`` the project,
then for each generated query prints its result as JSON (``.toJsonPretty``)
between markers. We recursively harvest ``filename``/``lineNumber`` from that
JSON, so the extraction is robust to whether a query yields nodes or flow paths.
The query-gen prompt asks the model to end in ``reachableByFlows`` so results
carry the path nodes.

Testable without Joern: script construction (:meth:`build_script`) and output
parsing (:meth:`parse_output`). The live CPGQL semantics should still be checked
against a real Joern install.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class FlowSlice:
    """A source->sink flow slice extracted from the CPG."""
    file: str
    line_start: int
    line_end: int
    snippet: str
    sink: str = ""
    nodes: List[Dict[str, Any]] = field(default_factory=list)


def _joern_binary(joern_path: Optional[str] = None) -> Optional[str]:
    if joern_path and (os.path.isfile(joern_path) or shutil.which(joern_path)):
        return joern_path if os.path.isfile(joern_path) else shutil.which(joern_path)
    # Prefer a provisioned/env/PATH install (aegis.provisioning).
    try:
        from aegis.provisioning.installer import resolve_binary as _provisioned

        found = _provisioned("joern")
        if found:
            return found
    except Exception:
        pass
    candidate = os.environ.get("AEGIS_JOERN_PATH") or "joern"
    return candidate if os.path.isfile(candidate) else shutil.which(candidate)


def _scala_str(value: str) -> str:
    """Encode a Python string as a Scala double-quoted string literal."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


class JoernClient:
    BEGIN = "AEGIS_LLMXCPG_BEGIN"
    END = "AEGIS_LLMXCPG_END"
    SEP = "AEGIS_LLMXCPG_SEP"

    def __init__(self, joern_path: Optional[str] = None, timeout: int = 900):
        self.joern_path = joern_path
        self.timeout = timeout

    @staticmethod
    def is_available(joern_path: Optional[str] = None) -> bool:
        return _joern_binary(joern_path) is not None

    def run_flows(self, project_root: str, queries: List[str]) -> List[FlowSlice]:
        """Import the project, run the queries, and return flow slices ([] if Joern absent)."""
        binary = _joern_binary(self.joern_path)
        if binary is None or not queries:
            return []

        script = self.build_script(project_root, queries)
        work = tempfile.mkdtemp(prefix="aegis_joern_")
        script_path = os.path.join(work, "run.sc")
        try:
            with open(script_path, "w", encoding="utf-8") as fh:
                fh.write(script)
            proc = subprocess.run(
                [binary, "--script", script_path],
                capture_output=True, text=True, timeout=self.timeout, check=False,
            )
        except (subprocess.TimeoutExpired, OSError):
            return []
        finally:
            shutil.rmtree(work, ignore_errors=True)

        return self.parse_output(proc.stdout, project_root, queries)

    def build_script(self, project_root: str, queries: List[str]) -> str:
        """Generate the Joern Scala script (embeds the queries; prints JSON between markers)."""
        root_lit = _scala_str(project_root.replace("\\", "/"))
        blocks = []
        for i, query in enumerate(queries):
            if i:
                blocks.append(f'println("{self.SEP}")')
            # Each query is CPGQL (== Scala); print its JSON or "null" on error.
            blocks.append(
                f"try {{ println(({query}).toJsonPretty) }} "
                f'catch {{ case _: Throwable => println("null") }}'
            )
        body = "\n".join(blocks)
        return (
            "import io.shiftleft.semanticcpg.language._\n"
            f"importCode(inputPath = {root_lit})\n"
            f'println("{self.BEGIN}")\n'
            f"{body}\n"
            f'println("{self.END}")\n'
        )

    def parse_output(self, stdout: str, project_root: str, queries: List[str]) -> List[FlowSlice]:
        """Parse Joern stdout: one JSON block per query, harvest file/line into slices."""
        if not stdout or self.BEGIN not in stdout or self.END not in stdout:
            return []
        inner = stdout[stdout.index(self.BEGIN) + len(self.BEGIN): stdout.index(self.END)]
        blocks = inner.split(self.SEP)
        slices: List[FlowSlice] = []
        for idx, block in enumerate(blocks):
            block = block.strip()
            if not block or block == "null":
                continue
            try:
                payload = json.loads(block)
            except json.JSONDecodeError:
                continue
            locs: List[Dict[str, Any]] = []
            _collect_locations(payload, locs)
            slices.extend(self._locations_to_slices(locs, project_root, queries[idx] if idx < len(queries) else ""))
        return slices

    @staticmethod
    def _locations_to_slices(locs: List[Dict[str, Any]], project_root: str, query: str) -> List[FlowSlice]:
        from aegis.utils.workspace import to_relative

        by_file: Dict[str, List[Dict[str, Any]]] = {}
        for loc in locs:
            if loc.get("line", 0) <= 0:
                continue
            by_file.setdefault(loc.get("file") or "", []).append(loc)
        out: List[FlowSlice] = []
        for file, group in by_file.items():
            if not file:
                continue
            lines = [g["line"] for g in group]
            snippet = "\n".join(g.get("code", "") for g in group if g.get("code"))[:400]
            out.append(FlowSlice(
                file=to_relative(file, project_root),
                line_start=min(lines),
                line_end=max(lines),
                snippet=snippet,
                sink=(query.split(".")[-1][:60] if query else ""),
                nodes=group,
            ))
        return out


def _collect_locations(obj: Any, acc: List[Dict[str, Any]]) -> None:
    """Recursively harvest {filename/file, lineNumber/line, code} dicts from Joern JSON."""
    if isinstance(obj, dict):
        line = obj.get("lineNumber", obj.get("line"))
        file = obj.get("filename", obj.get("file"))
        if line is not None:
            try:
                line_val = int(line)
            except (TypeError, ValueError):
                line_val = 0
            acc.append({"file": file or "", "line": line_val, "code": obj.get("code", "")})
        for value in obj.values():
            _collect_locations(value, acc)
    elif isinstance(obj, list):
        for value in obj:
            _collect_locations(value, acc)
