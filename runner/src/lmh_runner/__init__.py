"""lmh-runner: an OpenAI-compatible inference API for a GPU machine.

It manages llama.cpp ``llama-server`` processes (one per loaded model), loads
models on demand, swaps them when VRAM is limited, and proxies the standard
``/v1`` endpoints. Management endpoints live under ``/runner``.
"""

__version__ = "0.1.0"
