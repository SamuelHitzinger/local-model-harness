"""Tool routing: ask the model up front whether a request needs its tools at all.

Measured on Apertus v1.5 (Dec 2026, Keera): offering tools changes how the model
answers even when it doesn't need them. With tools in the prompt it calls python
for word problems it would otherwise solve step by step (GSM8K -31 points vs the
plain model before other fixes), and it calls *some* function for requests none of
the offered functions fits (BFCL irrelevance). A one-word routing question, asked
without tools, separates the two cases well: requests that need tools keep them,
the rest are answered exactly like the plain model would (no tools in the prompt).

The check costs one short request (prompt prefill plus a few output tokens). It
fails open: any error or unclear reply keeps the tools.
"""

from __future__ import annotations

import logging
import re

from lmh.models.client import ModelClient
from lmh.models.profile import Sampling
from lmh.protocol.events import Done, Usage
from lmh.protocol.messages import Message, ToolSpec
from lmh.providers.base import ProviderError

log = logging.getLogger(__name__)

ROUTE_PROMPT = """\
You decide whether an assistant should use tools for a user's request.

Tools the assistant can call:
{tools}

Answer "yes" when:
- the user asks to use a tool, or asks for exactly what one of the tools does;
- the request refers to files, folders, web pages or URLs, or the workspace;
- it needs current, recent or outside information (news, prices, today's date, facts \
the assistant may not know);
- it asks to remember something, or about the user's own details or earlier conversations;
- the user asks for code to be run, or for data processing too long to do by hand.
Answer "no" when the assistant can answer well on its own: general knowledge, \
explanations, writing, translation, and math or logic problems it can work out step by \
step in its reply (it is better at those than at writing code for them), or when none \
of the tools fits the request.

<request>
{request}
</request>

Should the assistant use a tool? Reply with one word: yes or no."""

MAX_REQUEST_CHARS = 6000
MAX_DESCRIPTION_CHARS = 200
_ANSWER = re.compile(r"\W*(yes|no|ja|nein|oui|non|si|sì)\b\W*$", re.IGNORECASE)


def tool_lines(specs: list[ToolSpec]) -> str:
    lines = []
    for s in specs:
        desc = _first_sentence(s.description or "")[:MAX_DESCRIPTION_CHARS]
        lines.append(f"- {s.name}: {desc}" if desc else f"- {s.name}")
    return "\n".join(lines)


def _first_sentence(text: str) -> str:
    """What the tool does, without the usage advice that often follows ("Use it for
    anything beyond ..."): that advice pushed the router to tools for plain math."""
    text = " ".join(text.split())
    m = re.search(r"(?<=[.!?])\s+(?=[A-Z])", text)
    return text[: m.start()] if m else text


def route_prompt(request: str, specs: list[ToolSpec]) -> str:
    if len(request) > MAX_REQUEST_CHARS:
        half = MAX_REQUEST_CHARS // 2
        request = request[:half] + "\n[...]\n" + request[-half:]
    return ROUTE_PROMPT.format(tools=tool_lines(specs), request=request.strip())


def parse_answer(text: str) -> bool | None:
    """True = use tools, False = answer without them, None = unclear (the reply must be
    the one word, e.g. "No." but not "No idea")."""
    m = _ANSWER.match(text or "")
    if m is None:
        return None
    return m.group(1).lower() in ("yes", "ja", "oui", "si", "sì")


async def needs_tools(
    client: ModelClient, request: str, specs: list[ToolSpec], seed: int | None = None
) -> tuple[bool, Usage]:
    """Whether to offer the tools for this request (errors and unclear replies: yes)."""
    sampling = Sampling(temperature=0.0, max_tokens=4, seed=seed)
    done = None
    try:
        async for ev in client.stream(
            [Message.user(route_prompt(request, specs))], sampling=sampling, thinking=False
        ):
            if isinstance(ev, Done):
                done = ev
    except Exception as e:  # routing must never cost the user the tools
        if not isinstance(e, ProviderError):
            log.exception("tool routing failed, keeping tools")
        else:
            log.warning("tool routing failed, keeping tools: %s", e)
        return True, Usage()
    if done is None:
        return True, Usage()
    verdict = parse_answer(done.message.content)
    log.info("tool routing: %r -> %s", done.message.content[:20], verdict)
    return verdict is not False, done.usage
