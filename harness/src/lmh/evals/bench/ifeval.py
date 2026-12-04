"""IFEval: verifiable instruction following (Zhou et al., 2023).

* Source: ``google/IFEval`` (``ifeval_input_data.jsonl``, 541 prompts) on Hugging
  Face, pinned to revision ``966cd895``. License: Apache-2.0 (data and the
  reference checker code ported below).
* Prompt: verbatim. The harness's normal tools stay available (they shouldn't be
  needed; using them is the model's choice).
* Grading: every instruction of the prompt must be followed (the paper's
  *prompt-level strict* accuracy). Each instruction is one check, so failed
  results name the instruction types that broke.
* Checkers are ported from ``instruction_following_eval/instructions.py`` of
  google-research (Apache-2.0). Faithful except where the reference needs NLTK:
  - ``length_constraints:number_sentences`` counts sentences with the reference
    repo's own regex splitter (``split_into_sentences``) instead of NLTK punkt;
    counts can differ by one on abbreviations.
  - ``change_case:capital_word_frequency`` tokenises with a regex instead of
    ``nltk.word_tokenize`` (contractions like "DON'T" count once, not twice).
* Unsupported (need ``langdetect``): ``language:response_language``,
  ``change_case:english_capital``, ``change_case:english_lowercase``. Prompts
  using them are left out *before* sampling and counted as skipped, so the sample
  is drawn from the same supported pool on every machine.
* Sampling: stratified by the group of the prompt's first instruction
  (``keywords``, ``length_constraints``, ...), proportional to group size.
* Pitfalls: strict grading counts a markdown wrapper or a preamble ("Sure! Here
  is ...") against e.g. ``startend:quotation`` or ``combination:repeat_prompt``,
  exactly as the reference does. Reasoning is stripped by the harness before
  grading, only the visible answer counts.
"""

from __future__ import annotations

import collections
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lmh.evals.bench.common import HF, BenchCase, BenchLoad, fetch_file, read_jsonl, sample
from lmh.evals.checks import Check

NAME = "ifeval"
DATASET = "google/IFEval"
REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
LICENSE = "Apache-2.0"
SUBSETS: tuple[str, ...] = ()
FILE = "ifeval_input_data.jsonl"

_LESS, _AT_LEAST = "less than", "at least"


def _compare(actual: int, relation: str, threshold: int) -> bool:
    if relation == _LESS:
        return actual < threshold
    if relation == _AT_LEAST:
        return actual >= threshold
    raise ValueError(f"unknown relation {relation!r}")


# -- reference helpers (instructions_util.py) ------------------------------------------

_ALPHABETS = "([A-Za-z])"
_PREFIXES = "(Mr|St|Mrs|Ms|Dr)[.]"
_SUFFIXES = "(Inc|Ltd|Jr|Sr|Co)"
_STARTERS = (
    r"(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|But\s"
    r"|However\s|That\s|This\s|Wherever)"
)
_ACRONYMS = "([A-Z][.][A-Z][.](?:[A-Z][.])?)"
_WEBSITES = "[.](com|net|org|io|gov|edu|me)"
_DIGITS = "([0-9])"
_MULTIPLE_DOTS = r"\.{2,}"


def split_into_sentences(text: str) -> list[str]:
    """The reference repo's regex sentence splitter."""
    text = " " + text + "  "
    text = text.replace("\n", " ")
    text = re.sub(_PREFIXES, "\\1<prd>", text)
    text = re.sub(_WEBSITES, "<prd>\\1", text)
    text = re.sub(_DIGITS + "[.]" + _DIGITS, "\\1<prd>\\2", text)
    text = re.sub(_MULTIPLE_DOTS, lambda m: "<prd>" * len(m.group(0)) + "<stop>", text)
    if "Ph.D" in text:
        text = text.replace("Ph.D.", "Ph<prd>D<prd>")
    text = re.sub(r"\s" + _ALPHABETS + "[.] ", " \\1<prd> ", text)
    text = re.sub(_ACRONYMS + " " + _STARTERS, "\\1<stop> \\2", text)
    text = re.sub(
        _ALPHABETS + "[.]" + _ALPHABETS + "[.]" + _ALPHABETS + "[.]",
        "\\1<prd>\\2<prd>\\3<prd>",
        text,
    )
    text = re.sub(_ALPHABETS + "[.]" + _ALPHABETS + "[.]", "\\1<prd>\\2<prd>", text)
    text = re.sub(" " + _SUFFIXES + "[.] " + _STARTERS, " \\1<stop> \\2", text)
    text = re.sub(" " + _SUFFIXES + "[.]", " \\1<prd>", text)
    text = re.sub(" " + _ALPHABETS + "[.]", " \\1<prd>", text)
    if "”" in text:
        text = text.replace(".”", "”.")
    if '"' in text:
        text = text.replace('."', '".')
    if "!" in text:
        text = text.replace('!"', '"!')
    if "?" in text:
        text = text.replace('?"', '"?')
    text = text.replace(".", ".<stop>")
    text = text.replace("?", "?<stop>")
    text = text.replace("!", "!<stop>")
    text = text.replace("<prd>", ".")
    sentences = [s.strip() for s in text.split("<stop>")]
    if sentences and not sentences[-1]:
        sentences = sentences[:-1]
    return sentences


def count_words(text: str) -> int:
    """Reference: ``nltk.tokenize.RegexpTokenizer(r"\\w+")`` (identical)."""
    return len(re.findall(r"\w+", text))


def _word_tokens(text: str) -> list[str]:
    """Approximates ``nltk.word_tokenize`` closely enough for counting capitalised words."""
    return re.findall(r"\w+(?:['’]\w+)*|[^\w\s]", text)


# -- checkers (instructions.py) -----------------------------------------------------------


def no_comma(value: str) -> bool:
    return not re.search(r"\,", value)


def number_highlighted_sections(value: str, num_highlights: int) -> bool:
    count = 0
    for h in re.findall(r"\*[^\n\*]*\*", value):
        if h.strip("*").strip():
            count += 1
    for h in re.findall(r"\*\*[^\n\*]*\*\*", value):
        if h.removeprefix("**").removesuffix("**").strip():
            count += 1
    return count >= num_highlights


def number_words(value: str, num_words: int, relation: str) -> bool:
    return _compare(count_words(value), relation, num_words)


def number_sentences(value: str, num_sentences: int, relation: str) -> bool:
    return _compare(len(split_into_sentences(value)), relation, num_sentences)


def number_placeholders(value: str, num_placeholders: int) -> bool:
    return len(re.findall(r"\[.*?\]", value)) >= num_placeholders


def repeat_prompt(value: str, prompt_to_repeat: str) -> bool:
    return value.strip().lower().startswith(prompt_to_repeat.strip().lower())


def title(value: str) -> bool:
    return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", value))


def number_bullet_lists(value: str, num_bullets: int) -> bool:
    stars = re.findall(r"^\s*\*[^\*].*$", value, flags=re.MULTILINE)
    dashes = re.findall(r"^\s*-.*$", value, flags=re.MULTILINE)
    return len(stars) + len(dashes) == num_bullets


def multiple_sections(value: str, section_spliter: str, num_sections: int) -> bool:
    pattern = r"\s?" + section_spliter + r"\s?\d+\s?"
    return len(re.split(pattern, value)) - 1 >= num_sections


def capital_word_frequency(value: str, capital_frequency: int, capital_relation: str) -> bool:
    capitals = [w for w in _word_tokens(value) if w.isupper()]
    return _compare(len(capitals), capital_relation, capital_frequency)


def quotation(value: str) -> bool:
    value = value.strip()
    return len(value) > 1 and value[0] == '"' and value[-1] == '"'


def keyword_existence(value: str, keywords: list[str]) -> bool:
    return all(re.search(k, value, flags=re.IGNORECASE) for k in keywords)


def json_format(value: str) -> bool:
    value = (
        value.strip()
        .removeprefix("```json")
        .removeprefix("```Json")
        .removeprefix("```JSON")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )
    try:
        json.loads(value)
    except ValueError:
        return False
    return True


def number_paragraphs(value: str, num_paragraphs: int) -> bool:
    paragraphs = re.split(r"\s?\*\*\*\s?", value)
    count = len(paragraphs)
    for i, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if i in (0, len(paragraphs) - 1):
                count -= 1
            else:
                return False
    return count == num_paragraphs


def two_responses(value: str) -> bool:
    valid = []
    responses = value.split("******")
    for i, response in enumerate(responses):
        if not response.strip():
            if i not in (0, len(responses) - 1):
                return False
        else:
            valid.append(response)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


def letter_frequency(value: str, letter: str, let_frequency: int, let_relation: str) -> bool:
    letters = collections.Counter(value.lower())
    return _compare(letters[letter.strip().lower()], let_relation, let_frequency)


def end_checker(value: str, end_phrase: str) -> bool:
    return value.strip().strip('"').lower().endswith(end_phrase.strip().lower())


def keyword_frequency(value: str, keyword: str, frequency: int, relation: str) -> bool:
    return _compare(len(re.findall(keyword, value, flags=re.IGNORECASE)), relation, frequency)


def forbidden_words(value: str, forbidden_words: list[str]) -> bool:
    return not any(
        re.search(r"\b" + w + r"\b", value, flags=re.IGNORECASE) for w in forbidden_words
    )


def postscript(value: str, postscript_marker: str) -> bool:
    value = value.lower()
    if postscript_marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif postscript_marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + postscript_marker.lower() + r".*$"
    return bool(re.findall(pattern, value, flags=re.MULTILINE))


def nth_paragraph_first_word(
    value: str, num_paragraphs: int, nth_paragraph: int, first_word: str
) -> bool:
    paragraphs = re.split(r"\n\n", value)
    count = len(paragraphs) - sum(1 for p in paragraphs if not p.strip())
    if nth_paragraph > count:
        return False
    paragraph = paragraphs[nth_paragraph - 1].strip()
    if not paragraph:
        return False
    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    found = ""
    for letter in word:
        if letter in {".", ",", "?", "!", "'", '"'}:
            break
        found += letter.lower()
    return count == num_paragraphs and found == first_word.lower()


def constrained_response(value: str) -> bool:
    value = value.strip()
    options = ("My answer is yes.", "My answer is no.", "My answer is maybe.")
    return any(option in value for option in options)


CHECKERS: dict[str, Callable[..., bool]] = {
    "punctuation:no_comma": no_comma,
    "detectable_format:number_highlighted_sections": number_highlighted_sections,
    "length_constraints:number_words": number_words,
    "length_constraints:number_sentences": number_sentences,
    "detectable_content:number_placeholders": number_placeholders,
    "combination:repeat_prompt": repeat_prompt,
    "detectable_format:title": title,
    "detectable_format:number_bullet_lists": number_bullet_lists,
    "detectable_format:multiple_sections": multiple_sections,
    "change_case:capital_word_frequency": capital_word_frequency,
    "startend:quotation": quotation,
    "keywords:existence": keyword_existence,
    "detectable_format:json_format": json_format,
    "length_constraints:number_paragraphs": number_paragraphs,
    "combination:two_responses": two_responses,
    "keywords:letter_frequency": letter_frequency,
    "startend:end_checker": end_checker,
    "keywords:frequency": keyword_frequency,
    "keywords:forbidden_words": forbidden_words,
    "detectable_content:postscript": postscript,
    "length_constraints:nth_paragraph_first_word": nth_paragraph_first_word,
    "detectable_format:constrained_response": constrained_response,
}
UNSUPPORTED = (
    "language:response_language",
    "change_case:english_capital",
    "change_case:english_lowercase",
)


def instruction_check(instruction_id: str, kwargs: dict[str, Any]) -> Check:
    fn = CHECKERS[instruction_id]
    args = {k: v for k, v in kwargs.items() if v is not None}

    def check(run: Any) -> bool:
        answer = run.answer
        return bool(answer.strip()) and fn(answer, **args)  # strict, as the reference

    return (f"ifeval {instruction_id}", check)


def build_case(row: dict[str, Any]) -> BenchCase | None:
    ids: list[str] = row["instruction_id_list"]
    if any(i not in CHECKERS for i in ids):
        return None
    checks = [instruction_check(i, kw or {}) for i, kw in zip(ids, row["kwargs"], strict=True)]
    return BenchCase(
        name=f"{NAME}/{row['key']}",
        category=f"{NAME}-{ids[0].split(':')[0]}",
        prompt=row["prompt"],
        checks=checks,
        tags=["bench", NAME, *ids],
        suite=NAME,
        item_id=str(row["key"]),
    )


def cache_path(data_dir: Path) -> Path:
    return data_dir / "bench" / NAME / REVISION[:12] / FILE


def fetch(data_dir: Path, *, offline: bool = False) -> Path:
    url = f"{HF}/{DATASET}/resolve/{REVISION}/{FILE}"
    return fetch_file(url, cache_path(data_dir), offline=offline)


def load(
    data_dir: Path,
    n: int | None,
    *,
    seed: int = 0,
    subsets: list[str] | None = None,
    offline: bool = False,
) -> BenchLoad:
    rows = read_jsonl(fetch(data_dir, offline=offline))
    built = [build_case(r) for r in rows]
    cases = [c for c in built if c is not None]
    chosen = sample(cases, n, seed=seed, key=lambda c: c.name, stratum=lambda c: c.category)
    return BenchLoad(
        chosen,
        total=len(cases),
        skipped=len(built) - len(cases),
        meta={"revision": REVISION, "unsupported": list(UNSUPPORTED)},
    )
