"""Transport layer: talking to inference servers.

A provider knows *how to reach* a server; it knows nothing about reasoning tags,
tool formats or agents. Everything speaks the OpenAI chat-completions shape,
which llama.cpp, the lmh runner, Ollama, LM Studio, vLLM, SGLang, TGI and most
hosted APIs all support. New backends implement :class:`Provider`.
"""

from lmh.providers.base import Provider, ProviderError, RawDelta
from lmh.providers.openai_compat import OpenAICompatProvider

__all__ = ["OpenAICompatProvider", "Provider", "ProviderError", "RawDelta"]
