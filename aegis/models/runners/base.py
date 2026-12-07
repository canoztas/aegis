"""Base runner interface for role-based model execution."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from aegis.models.schema import ModelRole, ParserResult


class BaseRunner(ABC):
    """
    Abstract base class for role-based runners.

    Runners orchestrate:
    1. Model execution via provider
    2. Output parsing via parser
    3. Result structuring
    """

    def __init__(
        self,
        provider: Any,
        parser: Any,
        role: ModelRole,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize runner.

        Args:
            provider: Model provider instance
            parser: Output parser instance
            role: Role this runner fulfills
            config: Optional configuration
        """
        self.provider = provider
        self.parser = parser
        self.role = role
        self.config = config or {}

    @abstractmethod
    async def run(
        self,
        prompt: str,
        context: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> ParserResult:
        """
        Execute model and parse output.

        Args:
            prompt: Input prompt
            context: Execution context (file_path, snippet, etc.)
            **kwargs: Additional arguments for model

        Returns:
            ParserResult with findings and/or triage signals
        """
        pass

    def _build_prompt(self, template: str, **variables) -> str:
        """
        Build prompt from template and variables.

        Args:
            template: Prompt template with {placeholders}
            **variables: Variables to substitute

        Returns:
            Formatted prompt
        """
        # Shared with the prompt editor's preview so both render identically
        # (including the fallback for hand-edited templates with raw braces).
        from aegis.prompt_store import render_template

        return render_template(template, **variables)

    def build_prompt(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> str:
        """
        Build a prompt for execution.

        Default behavior is passthrough. Runners can override to apply templates.
        """
        return prompt

    async def _call_provider(
        self,
        prompt: str,
        context: Optional[Dict[str, Any]] = None,
        system_prompt: Optional[str] = None,
        **kwargs,
    ) -> Any:
        """
        Invoke the underlying provider via its duck-typed contract.

        Providers expose EITHER async ``analyze(prompt, context)`` (HF / tool
        lanes) OR sync ``generate(prompt[, system_prompt])`` (cloud / Ollama /
        agentic lanes). This mirrors the dispatch inlined by TriageRunner and
        DeepScanRunner so every runner shares one provider-call path.

        Args:
            prompt: Fully-formatted prompt to send to the provider.
            context: Execution context (passed to async analyze providers).
            system_prompt: Optional system prompt; only applied when the
                provider's ``generate`` actually accepts one.
            **kwargs: Extra provider arguments (forwarded to analyze providers).

        Returns:
            Raw provider output (str for LLM lanes, ParserResult for tool lanes).
        """
        if hasattr(self.provider, "analyze"):
            return await self.provider.analyze(prompt, context, **kwargs)
        if hasattr(self.provider, "generate"):
            import inspect

            sig = inspect.signature(self.provider.generate)
            if system_prompt is not None and "system_prompt" in sig.parameters:
                return self.provider.generate(prompt, system_prompt=system_prompt)
            return self.provider.generate(prompt)
        raise ValueError(
            f"Provider {self.provider!r} has no analyze() or generate() method"
        )
