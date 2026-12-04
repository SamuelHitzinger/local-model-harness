"""Keep a reasoned answer in the user's language.

Apertus v1.5 deliberates in English, and with deliberation on its answer often
follows the reasoning into English even when the question was German or French
(Keera, Dec 2026: MGSM answers in the wrong language went from ~0 to 31 of 100).
After a deliberated answer the model is asked, without reasoning and in two
separate one-word requests, which language the user expects and which language
the answer is in. If they differ, it translates its answer into the expected
language (named explicitly: "the user's language" alone was ignored). Any error,
unclear reply or cut-off translation keeps the answer as it is.
"""

from __future__ import annotations

import asyncio
import logging
import re

from lmh.models.client import ModelClient
from lmh.models.profile import Sampling
from lmh.protocol.events import Done, Usage
from lmh.protocol.messages import Message

log = logging.getLogger(__name__)

# Two separate questions: asked together, the model reads the answer's language
# off the request instead of the answer itself.
EXPECTED_PROMPT = """\
<request>
{request}
</request>

In which language does the user want the reply to the current message? If neither it \
nor an earlier message says, it is the language the current message is written in. Reply \
with the English name of the language only."""

WRITTEN_PROMPT = """\
<text>
{answer}
</text>

Which language are the words of this text written in (ignore numbers and formulas)? \
Reply with the English name of the language only."""

TRANSLATE_PROMPT = """\
Translate the following text into {language}. Keep the numbers, formatting and \
formulas exactly as they are, and code blocks unchanged; translate only the words. \
Output only the translation.

<text>
{answer}
</text>"""

MAX_CHECK_CHARS = 1500  # the checks see this much of the request and of the answer
MIN_PROSE_CHARS = 40  # an answer that is (almost) all code: nothing to judge

# Replies must name one of these; anything else (an echo of the prompt) is ignored.
LANGUAGES = frozenset(
    [
        "afrikaans",
        "albanian",
        "amharic",
        "arabic",
        "armenian",
        "azerbaijani",
        "basque",
        "belarusian",
        "bengali",
        "bosnian",
        "bulgarian",
        "burmese",
        "catalan",
        "chinese",
        "croatian",
        "czech",
        "danish",
        "dutch",
        "english",
        "estonian",
        "filipino",
        "finnish",
        "french",
        "galician",
        "georgian",
        "german",
        "greek",
        "gujarati",
        "hausa",
        "hebrew",
        "hindi",
        "hungarian",
        "icelandic",
        "indonesian",
        "irish",
        "italian",
        "japanese",
        "javanese",
        "kannada",
        "kazakh",
        "khmer",
        "korean",
        "kurdish",
        "lao",
        "latin",
        "latvian",
        "lithuanian",
        "luxembourgish",
        "macedonian",
        "malay",
        "malayalam",
        "maltese",
        "marathi",
        "mongolian",
        "nepali",
        "norwegian",
        "pashto",
        "persian",
        "polish",
        "portuguese",
        "punjabi",
        "romanian",
        "romansh",
        "russian",
        "serbian",
        "sinhala",
        "slovak",
        "slovenian",
        "somali",
        "spanish",
        "swahili",
        "swedish",
        "tamil",
        "telugu",
        "thai",
        "turkish",
        "ukrainian",
        "urdu",
        "uzbek",
        "vietnamese",
        "welsh",
        "xhosa",
        "yoruba",
        "zulu",
    ]
)
ALIASES = {"farsi": "persian", "tagalog": "filipino"}

_WORD = re.compile(r"[^\W\d_]+")
_CODE = re.compile(r"```.*?(?:```|$)", re.DOTALL)


def _language(reply: str) -> str | None:
    m = _WORD.search(reply or "")
    if m is None:
        return None
    name = m.group(0).casefold()
    name = ALIASES.get(name, name)
    return name if name in LANGUAGES else None


def _ends(text: str, n: int = MAX_CHECK_CHARS) -> str:
    """Start and end of a long text (an instruction is often at either end)."""
    return text if len(text) <= n else text[: n // 2] + "\n[...]\n" + text[-(n // 2) :]


async def _ask(client: ModelClient, prompt: str, max_tokens: int, seed: int | None):
    done = None
    sampling = Sampling(temperature=0.0, max_tokens=max_tokens, seed=seed)
    async for ev in client.stream([Message.user(prompt)], sampling=sampling, thinking=False):
        if isinstance(ev, Done):
            done = ev
    return done


async def match_language(
    client: ModelClient, request: str, answer: str, seed: int | None = None
) -> tuple[str, Usage]:
    """The answer, translated when the model judges it to be in the wrong language."""
    usage = Usage()
    prose = _CODE.sub("", answer).strip()
    if len(prose) < MIN_PROSE_CHARS:
        return answer, usage
    try:
        expected, written = await asyncio.gather(
            _ask(client, EXPECTED_PROMPT.format(request=_ends(request)), 8, seed),
            _ask(client, WRITTEN_PROMPT.format(answer=_ends(prose)), 8, seed),
            return_exceptions=True,
        )
        for d in (expected, written):
            if isinstance(d, Done):
                usage = usage + d.usage
        if not isinstance(expected, Done) or not isinstance(written, Done):
            return answer, usage
        want, got = _language(expected.message.content), _language(written.message.content)
        if want is None or got is None or want == got:
            return answer, usage
        log.info("answer is in %s, user expects %s: translating", got, want)
        cap = client.profile.max_output_tokens or 8192
        fixed = await _ask(
            client,
            TRANSLATE_PROMPT.format(language=want.capitalize(), answer=answer),
            min(max(256, len(answer)), cap),  # ~chars/3 tokens in; room for longer languages
            seed,
        )
    except Exception as e:  # a failed check never costs the user the answer
        log.warning("language check failed, keeping the answer: %s", e)
        return answer, usage
    if fixed is None:
        return answer, usage
    usage = usage + fixed.usage
    if fixed.finish_reason not in (None, "stop") or not fixed.message.content.strip():
        return answer, usage  # cut off (length, repetition): the original is complete
    return fixed.message.content.strip(), usage
