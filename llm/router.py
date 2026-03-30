"""LLM Router - Unified interface for multiple LLM providers.

Routes LLM requests to the configured provider, supports switching
providers at runtime, and handles provider-specific configuration.
"""

import logging
from typing import Optional

from rich.console import Console

console = Console()
logger = logging.getLogger(__name__)

# Import providers lazily to avoid hard dependency failures
_PROVIDER_MAP = {
    "gemini": ("llm.gemini_provider", "GeminiProvider"),
    "openrouter": ("llm.openrouter_provider", "OpenRouterProvider"),
    "nim": ("llm.nim_provider", "NIMProvider"),
    "groq": ("llm.nim_provider", "GroqProvider"),
    "together": ("llm.nim_provider", "TogetherProvider"),
}


def _load_provider_class(provider_name: str):
    """Dynamically load a provider class by name.

    Args:
        provider_name: Provider identifier string.

    Returns:
        Provider class.

    Raises:
        ValueError: If provider name is unknown.
        ImportError: If provider module cannot be imported.
    """
    if provider_name not in _PROVIDER_MAP:
        raise ValueError(
            f"Unknown provider: '{provider_name}'. "
            f"Available: {', '.join(_PROVIDER_MAP.keys())}"
        )
    module_path, class_name = _PROVIDER_MAP[provider_name]
    import importlib
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


class LLMRouter:
    """Routes LLM generation requests to the configured provider.

    Reads provider configuration from the config dict, instantiates
    the appropriate provider, and exposes a unified async generate() API.

    Supports runtime provider switching via switch_provider().
    """

    def __init__(self, config: dict):
        """Initialize the LLM router with configuration.

        Args:
            config: Application configuration dict. Must have 'provider' key
                    and a 'providers' section with provider-specific settings.
        """
        self.config = config
        self._current_provider_name: str = config.get("provider", "openrouter")
        self._provider = None
        self._initialize_provider()

    def _initialize_provider(self) -> None:
        """Instantiate the current provider from configuration."""
        provider_name = self._current_provider_name
        providers_config = self.config.get("providers", {})
        provider_config = providers_config.get(provider_name, {})

        # Fallback: use top-level config keys
        api_key = provider_config.get("api_key") or self.config.get("api_key", "")
        model = provider_config.get("model") or self.config.get("model", "")
        base_url = provider_config.get("base_url")

        try:
            ProviderClass = _load_provider_class(provider_name)
        except (ValueError, ImportError) as e:
            logger.error(f"LLMRouter: Failed to load provider '{provider_name}': {e}")
            raise

        # Build kwargs depending on what the provider accepts
        kwargs = {"api_key": api_key, "model": model}
        if base_url:
            kwargs["base_url"] = base_url

        self._provider = ProviderClass(**kwargs)
        logger.info(f"LLMRouter: Using provider '{provider_name}' with model '{model}'")
        console.print(f"[dim]LLM: {provider_name} / {model}[/dim]")

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 4096,
    ) -> str:
        """Generate a completion from the active LLM provider.

        Args:
            prompt: The user prompt / task description.
            system_prompt: Optional system prompt for instruction tuning.
            max_tokens: Maximum number of tokens to generate.

        Returns:
            Generated text string.

        Raises:
            RuntimeError: If no provider is initialized.
            Exception: Provider-specific API errors propagate upward.
        """
        if self._provider is None:
            raise RuntimeError("LLMRouter: No provider initialized.")

        logger.debug(f"LLMRouter: Generating with {self._current_provider_name}, max_tokens={max_tokens}")

        return await self._provider.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
        )

    def get_provider(self):
        """Return the currently active provider instance.

        Returns:
            Active provider instance.
        """
        return self._provider

    def get_provider_name(self) -> str:
        """Return the name of the currently active provider.

        Returns:
            Provider name string.
        """
        return self._current_provider_name

    def switch_provider(self, provider_name: str) -> None:
        """Switch to a different LLM provider.

        Args:
            provider_name: Name of the provider to switch to.
                           Must be one of: gemini, openrouter, nim, groq, together.

        Raises:
            ValueError: If provider name is unknown.
        """
        if provider_name == self._current_provider_name:
            logger.info(f"LLMRouter: Already using provider '{provider_name}'")
            return

        old_provider = self._current_provider_name
        self._current_provider_name = provider_name
        self._initialize_provider()
        logger.info(f"LLMRouter: Switched from '{old_provider}' to '{provider_name}'")

    def list_providers(self) -> list:
        """Return list of configured provider names.

        Returns:
            List of available provider name strings.
        """
        return list(self.config.get("providers", {}).keys())
