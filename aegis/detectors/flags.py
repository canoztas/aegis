"""Per-detector enablement flags (constraint c: "add each detector behind a config flag").

Aegis has no native feature-flag system, and explicit ``model_ids`` selection
historically bypassed ``ModelStatus``. New detectors and symbolic engines are
therefore gated here: a detector's ``ModelRecord.settings`` may declare

    settings = {
        "config_flag": "AEGIS_ENABLE_GPTSCAN",  # env var that gates it
        "enabled": False,                         # default when the env var is unset
        ...
    }

and the scan pipeline calls :func:`is_detector_enabled` before running it.

Resolution order:
  1. No ``config_flag`` and no explicit ``enabled`` key  -> enabled (ordinary
     models are unaffected; only opt-in detectors gate themselves).
  2. ``config_flag`` declared and its env var is set      -> parse the env value
     (falling back to the declared default on an unparseable value).
  3. Otherwise                                            -> the ``enabled``
     default (``False`` when a ``config_flag`` is declared, i.e. default OFF).
"""

from __future__ import annotations

import os
from typing import Any

_TRUTHY = {"1", "true", "yes", "on", "enable", "enabled"}
_FALSY = {"0", "false", "no", "off", "disable", "disabled"}


def parse_bool(value: Any, default: bool = False) -> bool:
    """Parse a loosely-typed boolean (env var / setting)."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    token = str(value).strip().lower()
    if token in _TRUTHY:
        return True
    if token in _FALSY:
        return False
    return default


def is_detector_enabled(model_or_settings: Any) -> bool:
    """Return whether a detector (ModelRecord or its settings dict) is enabled.

    Ordinary models with no ``config_flag``/``enabled`` keys are always enabled,
    so this is safe to call for every model in the scan loop.
    """
    settings = getattr(model_or_settings, "settings", model_or_settings) or {}
    if not isinstance(settings, dict):
        return True

    flag = settings.get("config_flag")
    has_enabled = "enabled" in settings

    # Ordinary (non-gated) model — leave untouched.
    if not flag and not has_enabled:
        return True

    # Default OFF for flag-gated detectors, else honor an explicit 'enabled'.
    default_enabled = bool(settings.get("enabled", False))

    if flag:
        env_val = os.environ.get(flag)
        if env_val is not None:
            return parse_bool(env_val, default=default_enabled)

    return default_enabled
