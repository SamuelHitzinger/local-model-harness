"""HTTP API for the harness (OpenAI-compatible + native event stream)."""

from lmh.server.app import create_app

__all__ = ["create_app"]
