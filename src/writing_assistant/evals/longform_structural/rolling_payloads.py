"""Validate rolling annotations before they can advance a checkpoint."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Payload(BaseModel):
    model_config = ConfigDict(strict=True)


class Evidence(Payload):
    evidence_quote: Text


class KnownFact(Evidence):
    fact: Text


class ProposedFact(KnownFact):
    visibility: Literal["public"] | Annotated[list[Text], Field(min_length=1)]
    category: Text
    fact_id: Text = ""
    idea_id: Text = ""


class Idea(Payload):
    idea: Text
    notes: str = ""


class Thread(Payload):
    description: Text


class Resolution(Payload):
    thread_id: Text
    payoff_evidence: Text


class Anchor(Evidence):
    when: Text
    event: Text


class Reveal(Evidence):
    secret_id: Text


class CharacterUpdate(Payload):
    character: Text
    new_known_facts: list[KnownFact]
    learned_secret_ids: list[Reveal]


class KBUpdate(Payload):
    chapter_summary: Text
    new_canon_facts: list[ProposedFact]
    new_tentative_ideas: list[Idea]
    new_threads: list[Thread]
    resolved_threads: list[Resolution]
    new_timeline_anchors: list[Anchor]
    character_updates: list[CharacterUpdate]


class Leak(Payload):
    secret_id: Text
    exact_quote: Text
    leak_type: Text
    explanation: Text


class LeakCheck(Payload):
    leaks: list[Leak]
