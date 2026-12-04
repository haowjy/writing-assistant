"""The held/questions.json contract and exact evidence checks for rebuild_kb."""

from collections.abc import Mapping
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints, TypeAdapter

from writing_assistant.episode import Episode

QUESTIONS_PATH = "held/questions.json"
KB_EXEMPT = "kb/about.md"  # Interpretation and the organization note.
Nonblank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class KeyedQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: Nonblank
    question: Nonblank
    answer: Nonblank
    evidence_quote: str = ""


class ReaderAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    answer: str
    path: str
    quote: str


QUESTION_LIST = TypeAdapter(list[KeyedQuestion])
READER_ANSWERS = TypeAdapter(dict[str, ReaderAnswer])


def story_texts(ep: Episode) -> dict[str, str]:
    return {path: text for path, text in ep.files.items()
            if path.startswith("manuscript/") and ep.file_readers(path) is None}


def verified_questions(questions: list[KeyedQuestion], story: Mapping[str, str]) -> list[KeyedQuestion]:
    """Keep only questions with a real quote in one visible source file."""
    ids = {q.id for q in questions}
    if len(ids) != len(questions):
        raise ValueError("held/questions.json contains duplicate question IDs")
    return [q for q in questions if q.evidence_quote.strip() and any(q.evidence_quote in v for v in story.values())]


def attach_questions(ep: Episode, questions: list[KeyedQuestion]) -> list[KeyedQuestion]:
    verified = verified_questions(questions, story_texts(ep))
    ep.write_file("scorer", QUESTIONS_PATH, QUESTION_LIST.dump_json(verified).decode())
    return verified


def verified_answer(answer: ReaderAnswer, kb: Mapping[str, str]) -> bool:
    return bool(answer.answer.strip() and answer.quote.strip() and answer.path.startswith("kb/")
                and answer.quote in kb.get(answer.path, ""))


def kb_budget(kb: Mapping[str, str], story: Mapping[str, str], *, max_ratio: float) -> tuple[int, int]:
    if not 0 < max_ratio < 1:
        raise ValueError("KB word ratio must be strictly between 0 and 1")
    words = sum(len(v.split()) for p, v in kb.items() if p.startswith("kb/") and p != KB_EXEMPT)
    return words, int(sum(len(v.split()) for v in story.values()) * max_ratio)
