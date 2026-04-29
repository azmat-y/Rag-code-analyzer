"""
LLM client — powered by LiteLLM for unified multi-provider support.

LiteLLM uses a single model string to encode both the provider and model:

  Provider       Model string examples
  ──────────     ─────────────────────────────────────────────
  Gemini         gemini/gemini-2.0-flash
  Ollama (local) ollama/llama3  · ollama/mistral  · ollama/codellama
  OpenAI         gpt-4o  · gpt-4o-mini
  Anthropic      anthropic/claude-3-haiku-20240307
  Groq           groq/llama3-70b-8192
  Together AI    together_ai/meta-llama/Llama-3-8b-chat-hf
  LM Studio      openai/local-model  (set --base-url http://localhost:1234/v1)

Required env vars per provider:
  Gemini      → GOOGLE_API_KEY
  OpenAI      → OPENAI_API_KEY
  Anthropic   → ANTHROPIC_API_KEY
  Groq        → GROQ_API_KEY
  Together    → TOGETHERAI_API_KEY
  Ollama      → none (just needs ollama serve)
"""
from __future__ import annotations

import os
from rag_analyzer.config import get_config


class LLMClient:
    """
    Thin wrapper around litellm.completion().
    Handles config, graceful fallback, and clear error messages.
    """

    def __init__(self) -> None:
        self._cfg = get_config()
        self._available = False
        self._reason = ""
        self._setup()

    def _setup(self) -> None:
        try:
            import litellm  # noqa: F401 — just verify it's importable
            self._available = True

            # Silence litellm's verbose success logging
            import logging
            logging.getLogger("litellm").setLevel(logging.WARNING)
            logging.getLogger("LiteLLM").setLevel(logging.WARNING)

        except ImportError:
            self._reason = "litellm not installed. Run: pip install litellm"

    def is_configured(self) -> bool:
        """True if litellm is importable (model availability checked at call time)."""
        return self._available

    @property
    def model(self) -> str:
        return self._cfg.llm_model

    def generate(self, prompt: str) -> str:
        if not self._available:
            return f"⚠️  LLM unavailable: {self._reason}"

        model = self._cfg.llm_model
        api_base = self._cfg.llm_api_base  # optional override (e.g. LM Studio)

        # Propagate API keys from config into env if they're set there
        # (litellm reads them from env automatically)
        if self._cfg.google_api_key:
            os.environ.setdefault("GOOGLE_API_KEY", self._cfg.google_api_key)

        try:
            import litellm

            kwargs: dict = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            }
            if api_base:
                kwargs["api_base"] = api_base

            response = litellm.completion(**kwargs)
            return response.choices[0].message.content or ""

        except Exception as e:
            err = str(e)
            # Surface helpful hints for common errors
            if "api key" in err.lower() or "apikey" in err.lower() or "401" in err:
                return (
                    f"⚠️  Authentication error for **{model}**.\n\n"
                    f"Make sure the relevant API key env var is set.\n"
                    f"Details: {err}"
                )
            if "connection" in err.lower() or "refused" in err.lower():
                return (
                    f"⚠️  Could not connect for **{model}**.\n\n"
                    f"If using Ollama, make sure it's running: `ollama serve`\n"
                    f"Details: {err}"
                )
            return f"⚠️  LLM error ({model}): {err}"
