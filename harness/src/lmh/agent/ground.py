"""Grounding check: answers to questions about a given text must come from that text.

When a user gives a text and asks a question about it, Apertus v1.5 answers from
similar wording even when the text does not say (SQuAD 2.0 unanswerable questions,
Keera Dec 2026: 8B and 70B invented an answer for ~58%). Asked to check its own
answer, it nearly always approved it (a verifier saw 1-16% of invented answers).
Asked instead, without its answer in view, whether the question can be answered
from the given information (stated or worked out from it), the 70B said "no" for
43% of unanswerable questions, 4% of answerable ones and 0.3% of math word
problems and instruction tasks (asked whether the text "contains" the answer, it
also flagged 2.6% of math problems, which need working out).

So after a tool-free answer, two one-word requests (in parallel, no reasoning):
does the user ask a question about a text they gave, and can the question be
answered from it? Only when the first says yes and the second no is the answer written
again, from the request with a note that a check doubts the text states the
answer (the first answer is not shown: the model defends what it sees). Any error
or unclear reply keeps the answer.
"""

from __future__ import annotations

import asyncio
import logging

from lmh.agent.route import parse_answer
from lmh.models.client import ModelClient
from lmh.models.formatting import HARNESS
from lmh.models.profile import Sampling
from lmh.protocol.events import Done, Usage
from lmh.protocol.messages import Message

log = logging.getLogger(__name__)

GROUNDED_PROMPT = """\
<request>
{request}
</request>

Does the user give a text, document or passage and ask a question to be answered from \
it? Reply with yes or no only."""

CONTAINS_PROMPT = """\
<request>
{request}
</request>

Can the question be answered from the information given in the request, either \
because it states the answer or because the answer can be worked out from it? Reply \
with yes or no only."""

NOTE = (
    "[harness] A check found that the information given above may not contain the answer "
    "to this question. Answer only from what it actually states. If it does not state the "
    "answer, say so, in the form the user asked for. (This note is from the harness, "
    "not the user: do not repeat it.)"
)

MAX_CHARS = 12000  # longer requests are not checked (the check must see all of it)
TIMEOUT = 60.0  # seconds; a slow check keeps the answer


async def _yes(client: ModelClient, prompt: str, seed: int | None) -> tuple[bool | None, Usage]:
    done = None
    sampling = Sampling(temperature=0.0, max_tokens=4, seed=seed)
    async for ev in client.stream([Message.user(prompt)], sampling=sampling, thinking=False):
        if isinstance(ev, Done):
            done = ev
    if done is None:
        return None, Usage()
    return parse_answer(done.message.content), done.usage


async def answer_not_in_text(
    client: ModelClient, request: str, seed: int | None = None
) -> tuple[bool, Usage]:
    """True when the request asks about a given text that does not contain the answer."""
    usage = Usage()
    if len(request) > MAX_CHARS:
        return False, usage
    try:
        results = await asyncio.wait_for(
            asyncio.gather(
                _yes(client, GROUNDED_PROMPT.format(request=request), seed),
                _yes(client, CONTAINS_PROMPT.format(request=request), seed),
                return_exceptions=True,
            ),
            TIMEOUT,
        )
    except TimeoutError:
        log.warning("grounding check timed out, keeping the answer")
        return False, usage
    for r in results:
        if isinstance(r, BaseException) and not isinstance(r, Exception):
            raise r  # cancellation
    failed = [r for r in results if isinstance(r, BaseException)]
    for r in results:
        if not isinstance(r, BaseException):
            usage = usage + r[1]
    if failed:
        log.warning("grounding check failed, keeping the answer: %s", failed[0])
        return False, usage
    (grounded, _), (contains, _) = results
    return grounded is True and contains is False, usage


def with_note(messages: list[Message]) -> list[Message]:
    """The messages with NOTE appended to the last user message."""
    idx = max(
        (i for i, m in enumerate(messages) if m.role == "user" and m.name != HARNESS),
        default=None,
    )
    if idx is None:
        return messages
    m = messages[idx]
    return [
        *messages[:idx],
        m.model_copy(update={"content": f"{m.content}\n\n{NOTE}"}),
        *messages[idx + 1 :],
    ]
