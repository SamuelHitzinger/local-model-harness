"""Check a draft answer against the request and the evidence before returning it."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from lmh.agent.context import render_transcript
from lmh.models.client import ModelClient
from lmh.models.profile import Sampling
from lmh.parsing.jsonrepair import loads_lenient
from lmh.protocol.events import Usage
from lmh.protocol.messages import Message
from lmh.providers.base import ProviderError

VERIFY_SYSTEM = """\
You review answers written by an AI assistant before the user sees them.
Compare the DRAFT ANSWER with the USER REQUEST and the EVIDENCE (tool results).
Report only real problems:
- a claim that contradicts the evidence, or a specific fact/number that the evidence \
should support but doesn't
- wrong arithmetic or logic
- the draft doesn't answer what was asked, or ignores a required format, language or length
Do not complain about style, missing extras, or well-known facts.
Reply with JSON only. List the problems first, then the verdict:
{"problems": [], "ok": true} or {"problems": ["..."], "ok": false}"""

REVISE_PROMPT = """\
[harness review] Your draft answer has problems:
{problems}
Fix them (use tools again if you need more information), then write the complete \
corrected answer for the user. Do not mention this review."""

VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    # Problems before the verdict: the model works through the draft before it commits
    # to ok/not ok (with a grammar the key order is enforced).
    "properties": {
        "problems": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        "ok": {"type": "boolean"},
    },
    "required": ["problems", "ok"],
}


@dataclass
class Verdict:
    ok: bool
    problems: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


class Verifier:
    def __init__(self, client: ModelClient, *, evidence_chars: int = 12000) -> None:
        self.client = client
        self.evidence_chars = evidence_chars

    async def check(self, request: str, turn: list[Message], draft: str) -> Verdict:
        steps = [m for m in turn if m.role in ("assistant", "tool")][:-1]
        evidence = render_transcript(steps, tool_chars=self.evidence_chars // 3)
        if len(evidence) > self.evidence_chars:  # keep the latest evidence
            evidence = "[... earlier evidence omitted ...]\n" + evidence[-self.evidence_chars :]
        prompt = (
            f"USER REQUEST:\n{request}\n\nEVIDENCE:\n{evidence or '(no tools were used)'}"
            f"\n\nDRAFT ANSWER:\n{draft}"
        )
        p = self.client.profile
        extra: dict[str, Any] = {
            "chat_template_kwargs": {**p.chat_template_kwargs, "enable_thinking": False}
        }
        sampling = Sampling(temperature=0.1, max_tokens=400)
        while True:
            req = {**extra, **self.client.json_output("verdict", VERDICT_SCHEMA)}
            try:
                msg, usage = await self._complete(prompt, sampling, req)
                break
            except ProviderError:
                # A server that can't do this kind of structured output (or whose
                # parser trips over it): fall back to the next, ending at plain text.
                if not self.client.downgrade_json_mode():
                    raise
        return _parse(msg.content, usage)

    async def _complete(self, prompt: str, sampling: Sampling, extra: dict[str, Any]):
        done = None
        async for ev in self.client.stream(
            [Message.user(prompt)], system=VERIFY_SYSTEM, sampling=sampling, extra=extra
        ):
            if ev.type == "done":
                done = ev
        assert done is not None
        return done.message, done.usage


def _parse(text: str, usage: Usage) -> Verdict:
    try:
        data = loads_lenient(text)
    except (ValueError, json.JSONDecodeError):
        return Verdict(True, usage=usage)  # unreadable review never blocks an answer
    if not isinstance(data, dict):
        return Verdict(True, usage=usage)
    problems = [str(p).strip() for p in data.get("problems") or [] if str(p).strip()]
    raw_ok = data.get("ok", not problems)
    if isinstance(raw_ok, str):  # unconstrained output may quote it: "false"
        raw_ok = raw_ok.strip().lower() not in ("false", "no", "0", "")
    ok = bool(raw_ok) or not problems
    return Verdict(ok, [] if ok else problems[:4], usage)
