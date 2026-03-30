"""OpenRouter Provider - OpenAI-compatible API via OpenRouter.ai.

OpenRouter provides a unified gateway to many LLMs including DeepSeek,
Claude, GPT-4, Llama, Mistral, and more.
"""

import logging
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_SITE_URL = "https://github.com/ai-company-framework"
_SITE_NAME = "AI Company Framework"


class OpenRouterProvider:
    """LLM provider using the OpenRouter API (OpenAI-compatible).

    Sends requests to OpenRouter's chat completions endpoint with
    proper headers for attribution. Supports all models available
    on OpenRouter including DeepSeek, Claude, GPT, and Llama variants.

    Attributes:
        api_key: OpenRouter API key.
        model: Model identifier (e.g. 'deepseek/deepseek-chat').
        base_url: OpenRouter API base URL.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "deepseek/deepseek-chat",
        base_url: str = _DEFAULT_BASE_URL,
        **kwargs,
    ):
        """Initialize the OpenRouter provider.

        Args:
            api_key: OpenRouter API key (starts with sk-or-).
            model: Model identifier string.
            base_url: API base URL (override for custom deployments).
            **kwargs: Ignored extra kwargs for interface compatibility.
        """
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        logger.info(f"OpenRouterProvider: Initialized with model '{self.model}'")

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 4096,
    ) -> str:
        """Generate a response via the OpenRouter chat completions API.

        Args:
            prompt: The user prompt.
            system_prompt: Optional system message prepended to conversation.
            max_tokens: Maximum tokens to generate.

        Returns:
            Generated text string.

        Raises:
            httpx.HTTPStatusError: On non-2xx API responses.
            httpx.RequestError: On network errors.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.7,
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": _SITE_URL,
            "X-Title": _SITE_NAME,
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            try:
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                )
                response.raise_for_status()
                data = response.json()

                choices = data.get("choices", [])
                if not choices:
                    logger.error(f"OpenRouterProvider: No choices in response: {data}")
                    return ""

                content = choices[0].get("message", {}).get("content", "")
                logger.debug(f"OpenRouterProvider: Generated {len(content)} chars")
                return content

            except httpx.HTTPStatusError as e:
                body = ""
                try:
                    body = e.response.text[:500]
                except Exception:
                    pass
                logger.error(f"OpenRouterProvider: HTTP {e.response.status_code}: {body}")
                raise
            except httpx.RequestError as e:
                logger.error(f"OpenRouterProvider: Network error: {e}")
                raise

    def __repr__(self) -> str:
        return f"OpenRouterProvider(model={self.model}, base_url={self.base_url})"
