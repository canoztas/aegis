"""Route a detector's internal LLM calls through Aegis's existing model lanes.

Constraint (a) of the detector-integration effort forbids bespoke model clients:
detectors like LLMxCPG (query-gen / classify), GPTScan (scenario / property Q&A),
IRIS (spec-mining / FP-filter), and Vul-RAG (judgement) must reach an LLM only
through registered Aegis providers. This module is the sanctioned seam.

A ``ToolPlugin`` receives only a ``config`` dict and has no model handle, so it
passes an LLM ``model_id`` in its ``tool_config`` and calls :func:`call_llm`
here. The helper resolves that id via the registry and invokes the provider's
duck-typed contract (sync ``generate`` for cloud/Ollama/agentic lanes, async
``analyze`` for HF), returning plain text.

Event-loop safety: project-level detectors run synchronously in the scan
worker thread, but a detector may also be invoked from inside a running event
loop. :func:`call_llm` is synchronous and, for async-only providers, runs the
coroutine on a dedicated loop in a separate thread so it never raises
"event loop is already running".
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
from typing import Any, Optional


class LLMLaneError(RuntimeError):
    """Raised when a detector's requested LLM lane cannot be resolved or called."""


def _run_coro_blocking(coro) -> Any:
    """Run a coroutine to completion regardless of the current loop state."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        # No running loop in this thread -> safe to drive one directly.
        return asyncio.run(coro)
    # A loop is already running in this thread; execute the coroutine on its own
    # loop inside a worker thread to avoid nested-loop errors.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro)).result()


def call_llm(
    model_id: str,
    prompt: str,
    *,
    system_prompt: Optional[str] = None,
    registry: Any = None,
    runtime_manager: Any = None,
) -> str:
    """Call a registered model by id and return its raw text output.

    Args:
        model_id: A registered Aegis model id (e.g. ``"ollama:qwen2.5-coder"``).
        prompt: The user prompt.
        system_prompt: Optional system prompt; applied only when the provider's
            ``generate`` accepts one (cloud lanes).
        registry: Optional ModelRegistry (defaults to a fresh ``ModelRegistryV2``).
        runtime_manager: Optional runtime manager (defaults to the shared one).

    Returns:
        The provider's text output (already stringified).

    Raises:
        LLMLaneError: If the model id is unknown or exposes no callable lane.
    """
    # Imported lazily to avoid a circular import (engine/runtime import tools).
    from aegis.models.registry import ModelRegistryV2
    from aegis.models.runtime_manager import DEFAULT_RUNTIME_MANAGER

    registry = registry or ModelRegistryV2()
    runtime_manager = runtime_manager or DEFAULT_RUNTIME_MANAGER

    model = registry.get_model(model_id)
    if model is None:
        raise LLMLaneError(f"LLM lane model_id '{model_id}' is not registered")

    try:
        runtime = runtime_manager.get_runtime(model)
        provider = runtime.provider
    except Exception as exc:  # provider creation failure
        raise LLMLaneError(f"Could not build provider for '{model_id}': {exc}") from exc

    if hasattr(provider, "generate"):
        sig = inspect.signature(provider.generate)
        if system_prompt is not None and "system_prompt" in sig.parameters:
            out = provider.generate(prompt, system_prompt=system_prompt)
        else:
            out = provider.generate(prompt)
    elif hasattr(provider, "analyze"):
        out = _run_coro_blocking(provider.analyze(prompt, None))
    else:
        raise LLMLaneError(
            f"Provider for '{model_id}' exposes neither generate() nor analyze()"
        )

    return out if isinstance(out, str) else str(out)
