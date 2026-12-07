"""Neurosymbolic SAST detectors (LLMxCPG, GPTScan, IRIS, Vul-RAG) and their
shared enablement flags. Each detector ships behind a config flag (constraint c)
so it never runs unless explicitly enabled."""

from aegis.detectors.flags import is_detector_enabled

__all__ = ["is_detector_enabled"]
