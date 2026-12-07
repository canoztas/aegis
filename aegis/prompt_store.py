"""Editable prompt store: the prompts Aegis sends to LLMs, overridable at runtime.

Every prompt that leaves Aegis for a language model has a built-in default
(defined next to the runner/provider that uses it). This module lets an
operator override any of them without touching code: overrides live in a small
JSON file and are re-read whenever it changes, so an edit made in Settings >
Prompts applies to the very next model call — no restart, no model reload.

A per-model ``prompt_template`` set on a model's own config still wins over
the global override for that model.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


class PromptSpec:
    """Metadata for one editable prompt."""

    def __init__(
        self,
        key: str,
        label: str,
        description: str,
        default: Callable[[], str],
        required: Optional[List[str]] = None,
        optional: Optional[List[str]] = None,
        group: str = "Scan",
    ):
        self.key = key
        self.label = label
        self.description = description
        self._default = default
        self.required = required or []
        self.optional = optional or []
        self.group = group

    @property
    def default(self) -> str:
        return self._default()


# Defaults are imported lazily: the runners import this module, so importing
# them at module load would be circular.
def _deep_scan_system() -> str:
    from aegis.models.runners.deep_scan import DeepScanRunner
    return DeepScanRunner.DEFAULT_SYSTEM_PROMPT


def _deep_scan_user() -> str:
    from aegis.models.runners.deep_scan import DeepScanRunner
    return DeepScanRunner.DEFAULT_PROMPT_TEMPLATE


def _deep_scan_small() -> str:
    from aegis.models.runners.deep_scan import DeepScanRunner
    return DeepScanRunner.SMALL_MODEL_PROMPT_TEMPLATE


def _triage_system() -> str:
    from aegis.models.runners.triage import TriageRunner
    return TriageRunner.DEFAULT_SYSTEM_PROMPT


def _judge_user() -> str:
    from aegis.models.runners.judge import JudgeRunner
    return JudgeRunner.DEFAULT_PROMPT_TEMPLATE


def _agentic_system() -> str:
    from aegis.providers.claude_code_security import SECURITY_SYSTEM_PROMPT
    return SECURITY_SYSTEM_PROMPT


PROMPT_SPECS: Dict[str, PromptSpec] = {
    spec.key: spec
    for spec in [
        PromptSpec(
            "deep_scan.user",
            "Deep scan — analysis prompt",
            "Sent with every code chunk to deep-scan models (cloud LLMs, Ollama, "
            "generative HF models, agentic Claude Code).",
            _deep_scan_user,
            required=["{code}"],
            optional=["{file_path}"],
        ),
        PromptSpec(
            "deep_scan.system",
            "Deep scan — system prompt",
            "System prompt for providers that accept one (cloud LLMs). Sets the "
            "analyst persona and the JSON output contract.",
            _deep_scan_system,
        ),
        PromptSpec(
            "deep_scan.small",
            "Deep scan — small-model prompt",
            "Simplified analysis prompt used instead of the main one for models "
            "under ~1B parameters.",
            _deep_scan_small,
            required=["{code}"],
            optional=["{file_path}"],
        ),
        PromptSpec(
            "triage.system",
            "Triage — system prompt",
            "System prompt for LLMs used in the fast triage role.",
            _triage_system,
        ),
        PromptSpec(
            "judge.user",
            "Judge — adjudication prompt",
            "Sent to the judge model with every candidate finding from the panel. "
            "This is the prompt that decides what the JUDGE strategy keeps.",
            _judge_user,
            required=["{findings_json}"],
            optional=["{file_path}", "{code}"],
            group="Consensus",
        ),
        PromptSpec(
            "agentic.system",
            "Agentic (Claude Code) — system prompt",
            "Replaces Claude Code's default system prompt when it runs as a "
            "scanner. The JSON schema is enforced separately by the CLI.",
            _agentic_system,
            group="Agentic",
        ),
    ]
}

def number_lines(code: str, start: int = 1) -> str:
    """Prefix each line with its real file line number (``  12 | code``).

    Models are unreliable at counting lines, and a chunk from the middle of a
    file would otherwise be numbered from 1. Showing the numbers lets a model
    cite the exact file line.
    """
    lines = (code or "").split("\n")
    start = start if isinstance(start, int) and start > 0 else 1
    width = max(3, len(str(start + len(lines) - 1)))
    return "\n".join(f"{start + i:>{width}} | {line}" for i, line in enumerate(lines))


# Sample values used to render a preview of a template.
_PREVIEW_VALUES = {
    "code": number_lines(
        'def lookup(request):\n    q = request.GET["q"]\n'
        '    return db.execute("SELECT * FROM users WHERE name = \'" + q + "\'")',
        start=41,
    ),
    "file_path": "app/views.py",
    "findings_json": json.dumps(
        [{
            "id": "finding_1", "cwe": "CWE-89", "severity": "high", "confidence": 0.9,
            "title": "SQL injection", "description": "User input concatenated into SQL.",
            "line_start": 3, "line_end": 3, "source_model": "example:model",
        }],
        indent=2,
    ),
}


def render_template(template: str, **variables: Any) -> str:
    """Fill ``{placeholders}`` in a prompt template.

    Tries ``str.format`` first (built-in templates escape literal braces as
    ``{{ }}``). A hand-edited template often contains raw JSON braces, which
    ``format`` rejects; in that case fall back to plain placeholder
    substitution, un-doubling any ``{{ }}`` left over from the default first so
    the model never sees doubled braces. Substituted values are never
    re-parsed, so code containing braces passes through untouched.
    """
    if not isinstance(template, str):
        return str(template)
    try:
        return template.format(**variables)
    except Exception:
        safe = template.replace("{{", "{").replace("}}", "}")
        for key, value in variables.items():
            safe = safe.replace("{" + key + "}", "" if value is None else str(value))
        return safe


class PromptStore:
    """Reads/writes prompt overrides from a JSON file, cached by mtime."""

    def __init__(self, path: Optional[str] = None):
        if path is None:
            path = os.environ.get("AEGIS_PROMPTS_FILE")
        if path is None:
            path = str(Path(__file__).parent.parent / "data" / "prompt_overrides.json")
        self.path = Path(path)
        self._lock = threading.Lock()
        self._cache: Dict[str, str] = {}
        self._cache_mtime: Optional[float] = None

    # -- storage ---------------------------------------------------------

    def _load(self) -> Dict[str, str]:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            self._cache, self._cache_mtime = {}, None
            return self._cache
        if mtime != self._cache_mtime:
            try:
                with open(self.path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                self._cache = {
                    k: v for k, v in data.items()
                    if k in PROMPT_SPECS and isinstance(v, str) and v.strip()
                } if isinstance(data, dict) else {}
            except (OSError, ValueError):
                # A corrupt overrides file must not take scanning down.
                self._cache = {}
            self._cache_mtime = mtime
        return self._cache

    def _save(self, overrides: Dict[str, str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(overrides, fh, indent=2, ensure_ascii=False)
        os.replace(tmp, self.path)
        self._cache = dict(overrides)
        try:
            self._cache_mtime = self.path.stat().st_mtime
        except OSError:
            self._cache_mtime = None

    # -- public API ------------------------------------------------------

    def get(self, key: str) -> str:
        """Effective prompt text for ``key`` (override if set, else default)."""
        spec = PROMPT_SPECS[key]
        with self._lock:
            override = self._load().get(key)
        return override if override else spec.default

    def is_modified(self, key: str) -> bool:
        with self._lock:
            return key in self._load()

    def list(self) -> List[Dict[str, Any]]:
        with self._lock:
            overrides = dict(self._load())
        out = []
        for spec in PROMPT_SPECS.values():
            out.append({
                "key": spec.key,
                "label": spec.label,
                "group": spec.group,
                "description": spec.description,
                "required_placeholders": spec.required,
                "optional_placeholders": spec.optional,
                "default": spec.default,
                "value": overrides.get(spec.key, spec.default),
                "modified": spec.key in overrides,
            })
        return out

    def validate(self, key: str, text: str) -> None:
        if key not in PROMPT_SPECS:
            raise KeyError(key)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Prompt cannot be empty")
        missing = [p for p in PROMPT_SPECS[key].required if p not in text]
        if missing:
            raise ValueError(
                "Prompt must contain the placeholder(s): " + ", ".join(missing)
            )

    def set(self, key: str, text: str) -> None:
        """Override a prompt. Saving the default text clears the override."""
        self.validate(key, text)
        with self._lock:
            overrides = dict(self._load())
            if text == PROMPT_SPECS[key].default:
                overrides.pop(key, None)
            else:
                overrides[key] = text
            self._save(overrides)

    def reset(self, key: str) -> None:
        if key not in PROMPT_SPECS:
            raise KeyError(key)
        with self._lock:
            overrides = dict(self._load())
            if overrides.pop(key, None) is not None:
                self._save(overrides)

    def preview(self, key: str, text: Optional[str] = None) -> str:
        """Render a prompt with sample values, as a model would receive it."""
        if key not in PROMPT_SPECS:
            raise KeyError(key)
        template = text if text is not None else self.get(key)
        spec = PROMPT_SPECS[key]
        if not (spec.required or spec.optional):
            return template  # system prompts are sent verbatim
        values = dict(_PREVIEW_VALUES)
        if key == "judge.user":  # the judge receives the file as a fenced block
            values["code"] = "```\n" + values["code"] + "\n```"
        return render_template(template, **values)


_default_store: Optional[PromptStore] = None
_default_store_lock = threading.Lock()


def get_prompt_store() -> PromptStore:
    global _default_store
    with _default_store_lock:
        if _default_store is None:
            _default_store = PromptStore()
        return _default_store


def get_prompt(key: str) -> str:
    """Effective text of an editable prompt (module-level convenience)."""
    return get_prompt_store().get(key)
