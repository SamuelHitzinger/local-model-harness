"""Local Model Harness.

A lightweight, model-agnostic harness that gives local open models reasoning,
tool calling, web access and an agent loop, on top of any OpenAI-compatible
inference endpoint.
"""

import warnings

# urllib3 (pulled in by trafilatura) warns about optional SOCKS support on import.
warnings.filterwarnings("ignore", message="SOCKS support in urllib3")

__version__ = "0.1.0"
