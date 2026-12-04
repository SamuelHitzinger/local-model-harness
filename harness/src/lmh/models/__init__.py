"""Model profiles: everything model-specific lives here.

A profile describes how to talk to one model: which provider serves it, how it
does tool calls (natively through the server or via prompting), how it marks
reasoning, and its preferred sampling settings. Presets supply good defaults for
known model families; config can override any field.
"""

from lmh.models.client import ModelClient
from lmh.models.presets import PRESETS, detect_preset
from lmh.models.profile import ModelProfile, Sampling

__all__ = ["PRESETS", "ModelClient", "ModelProfile", "Sampling", "detect_preset"]
