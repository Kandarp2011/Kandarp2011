"""NIM, Groq, and Together AI Providers - OpenAI-compatible API providers.

All three providers use the same OpenAI-compatible chat completions API,
differing only in base URL, headers, and available models.
"""

import logging
from typing import Optional

import httpx

logger = logging.getLogger(__name__)


class _OpenAICompatibleProvider:
    """Base class for OpenAI-compatible API providers.

    Subclasses only need to provide a different base_url and optional
    additional headers. Used by NIM, Groq, and Together AI.

    Attributes:
        api_key: Provider API key.
        model: Model identifier string.
        base_url: API base URL.
        extra_headers: Additional headers to include in requests.
    """

    DEFAULT_BASE_URL: str = ""
    DEFAULT_MODEL: str = ""

    def __init__(
        self,
        api_key: str,
        model: str = "",
        base_url: str = "",
        extra_headers: Optional[dict] = None,
        **kwargs,
    ):
        """Initialize the provider.

        Args:
            api_key: API key for authentication.
            model: Model identifier. Falls back to DEFAULT_MODEL.
            base_url: API base URL. Falls back to DEFAULT_BASE_URL.
            extra_headers: Additional HTTP headers.
            **kwargs: Ignored extra kwargs for interface compatibility.
        """
        self.api_key = api_key
        self.model = model or self.DEFAULT_MODEL
        self.base_url = (base_url or self.DEFAULT_BASE_URL).rstrip("/")
        self.extra_headers = extra_headers or {}

        logger.info(f"{self.__class__.__name__}: Initialized with model '{self.model}'")

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 4096,
    ) -> str:
        """Generate a response via OpenAI-compatible chat completions.

        Args:
            prompt: User prompt.
            system_prompt: Optional system message.
            max_tokens: Maximum tokens to generate.

        Returns:
            Generated text string.

        Raises:
            httpx.HTTPStatusError: On non-2xx responses.
            httpx.RequestError: On network/connection errors.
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
            **self.extra_headers,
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
                    logger.error(f"{self.__class__.__name__}: Empty choices in response: {data}")
                    return ""

                content = choices[0].get("message", {}).get("content", "")
                logger.debug(f"{self.__class__.__name__}: Generated {len(content)} chars")
                return content

            except httpx.HTTPStatusError as e:
                body = ""
                try:
                    body = e.response.text[:500]
                except Exception:
                    pass
                logger.error(f"{self.__class__.__name__}: HTTP {e.response.status_code}: {body}")
                raise
            except httpx.RequestError as e:
                logger.error(f"{self.__class__.__name__}: Network error: {e}")
                raise

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model})"


class NIMProvider(_OpenAICompatibleProvider):
    """LLM provider for NVIDIA NIM (API catalog.ngc.nvidia.com).

    Provides access to NVIDIA-optimized models via their OpenAI-compatible API.
    Popular models: meta/llama3-70b-instruct, mistralai/mistral-7b-instruct-v0.3
    """

    DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
    DEFAULT_MODEL = "meta/llama3-70b-instruct"


class GroqProvider(_OpenAICompatibleProvider):
    """LLM provider for Groq's ultra-fast inference API.

    Groq provides extremely fast inference for open-source models.
    Popular models: llama3-70b-8192, llama3-8b-8192, mixtral-8x7b-32768
    """

    DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
    DEFAULT_MODEL = "llama3-70b-8192"


class TogetherProvider(_OpenAICompatibleProvider):
    """LLM provider for Together AI's inference platform.

    Together AI offers a wide selection of open-source models.
    Popular models: meta-llama/Llama-3-70b-chat-hf, mistralai/Mixtral-8x7B-Instruct-v0.1
    """

    DEFAULT_BASE_URL = "https://api.together.xyz/v1"
    DEFAULT_MODEL = "meta-llama/Llama-3-70b-chat-hf"
