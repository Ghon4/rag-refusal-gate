"""The app's question splitting and its prompt, copied so the probe measures the same thing.

Copied unchanged from document-chat-rag at commit 5457675: split_question and
build_prompt from src/python_ai/ask.py, and the Hit shape from
src/python_ai/search.py. If the app's prompt changes, copy it again, otherwise
the numbers here no longer describe what the app does.
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Hit:
    source: str
    chunk_index: int
    content: str
    distance: float


REFUSAL = "I do not have that in the ingested documents."

# A question that asks two things ("how do I X, and how do I Y") has one
# embedding that sits between both topics, so the top chunks tend to cover only
# one of them and the model, seeing half the answer, refuses. Such a question is
# also searched once per part, and the closest chunks of each part are added.
# The distance limit above still decides what counts as close.
PART_K = 3  # chunks kept from each part's own search
MAX_PARTS = 3
# Both sides of a joint need this many words, so "before and after validators"
# or "path and query parameters" are not cut in two.
MIN_PART_WORDS = 6

# A joint that clearly separates two requests: a semicolon, ", and", or "and
# also" / "and then". A bare "and" is weaker ("before and after", "model and add").
_STRONG_JOINT = re.compile(r"\s*;\s+|,\s+and\s+(?:also\s+|then\s+)?|\s+and\s+(?:also|then)\s+", re.IGNORECASE)
_BARE_JOINT = re.compile(r"\s+and\s+", re.IGNORECASE)


def _long_enough(text: str) -> bool:
    return len(text.split()) >= MIN_PART_WORDS


def _cut(text: str, joint: re.Pattern[str]) -> list[str]:
    parts: list[str] = []
    start = 0
    for found in joint.finditer(text):
        if len(parts) == MAX_PARTS - 1:
            break
        if _long_enough(text[start : found.start()]) and _long_enough(text[found.end() :]):
            parts.append(text[start : found.start()])
            start = found.end()
    parts.append(text[start:])
    return parts


def split_question(question: str) -> list[str]:
    """The parts of a question that asks several things, or the question itself.

    The text is cut where two requests are joined, when both sides are long
    enough to be a question of their own, into at most MAX_PARTS parts. A
    semicolon, ", and" and "and also" are tried first; a bare "and" only when
    none of those splits the question. The question mark is dropped. A question
    without such a joint comes back as its only part.
    """
    text = " ".join(question.split()).rstrip("?").strip()
    parts = _cut(text, _STRONG_JOINT)
    if len(parts) == 1:
        parts = _cut(text, _BARE_JOINT)
    return parts




def build_prompt(question: str, hits: list[Hit]) -> str:
    """The one message sent to the model: the rules, the excerpts, then the question."""
    excerpts = "\n\n".join(
        f"[{number}] {hit.source}, chunk {hit.chunk_index}\n{hit.content}"
        for number, hit in enumerate(hits, start=1)
    )
    return (
        "Answer using only the excerpts below. Do not use outside knowledge. "
        "Write the answer in plain language.\n"
        "A question can have several parts, and the facts for them can be in different excerpts. "
        "Combine facts from different excerpts in one answer, and give the "
        "file name of each excerpt you used in parentheses next to the fact it supports.\n"
        "If the excerpts, taken together, do not contain what is needed to answer "
        "every part of the question, reply with exactly this sentence "
        f"and nothing else: {REFUSAL}\n"
        "\n"
        f"Excerpts:\n\n{excerpts}\n"
        "\n"
        f"Question: {question}"
    )
