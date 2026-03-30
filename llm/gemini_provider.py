"""Gemini Provider - Google Gemini API integration.

Uses the google-generativeai SDK to call Gemini models.
"""

import asyncio
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class GeminiProvider:
    """LLM provider for Google Gemini models.

    Uses the google-generativeai Python SDK. Wraps the synchronous
    SDK calls in asyncio.to_thread for non-blocking operation.

    Attributes:
        api_key: Google AI API key.
        model: Gemini model name (e.g. 'gemini-1.5-pro').
    """

    def __init__(self, api_key: str, model: str = "gemini-1.5-pro", **kwargs):
        """Initialize the Gemini provider.

        Args:
            api_key: Google AI Studio API key.
            model: Gemini model identifier.
            **kwargs: Ignored extra kwargs for interface compatibility.
        """
        self.api_key = api_key
        self.model = model
        self._client = None
        self._initialize_client()

    def _initialize_client(self) -> None:
        """Initialize the google-generativeai client."""
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self._genai = genai
            logger.info(f"GeminiProvider: Initialized with model '{self.model}'")
        except ImportError:
            logger.error("GeminiProvider: google-generativeai not installed. Run: pip install google-generativeai")
            raise

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 4096,
    ) -> str:
        """Generate a response from the Gemini API.

        Args:
            prompt: The user prompt.
            system_prompt: Optional system instruction.
            max_tokens: Maximum output tokens.

        Returns:
            Generated text response.

        Raises:
            Exception: On API errors (rate limit, auth, quota, etc.)
        """
        def _sync_call() -> str:
            generation_config = self._genai.types.GenerationConfig(
                max_output_tokens=max_tokens,
                temperature=0.7,
            )

            # Build model with optional system instruction
            model_kwargs = {
                "model_name": self.model,
                "generation_config": generation_config,
            }
            if system_prompt:
                model_kwargs["system_instruction"] = system_prompt

            model = self._genai.GenerativeModel(**model_kwargs)

            try:
                response = model.generate_content(prompt)
                if response.text:
                    return response.text
                # Handle blocked responses
                if response.prompt_feedback:
                    logger.warning(f"GeminiProvider: Prompt feedback: {response.prompt_feedback}")
                return ""
            except Exception as e:
                logger.error(f"GeminiProvider: API call failed: {e}")
                raise

        return await asyncio.to_thread(_sync_call)

    def __repr__(self) -> str:
        return f"GeminiProvider(model={self.model})"
