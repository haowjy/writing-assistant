"""Write a new world at a point where several kinds of story task are playable."""

from __future__ import annotations

import json
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict
from pydantic_ai import Agent, ModelRetry, PromptedOutput

from writing_assistant.episode import Episode
from writing_assistant.episode.library import Library
from writing_assistant.llm.client import LLMClient
from writing_assistant.llm.models import agent_settings, build_model
from writing_assistant.master.taxonomy import world_prime
from writing_assistant.run.directory import Refused

SEED_SPLITS = ("train", "dev")


class _World(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    world: str
    characters: str
    voices: str
    timeline: str
    open_threads: str
    private_notes: str
    scene_01: str
    scene_02: str = ""
    outline: str

    def files(self) -> dict[str, str]:
        files = {
            "kb/world.md": self.world,
            "kb/characters.md": self.characters,
            "kb/voices.md": self.voices,
            "kb/timeline.md": self.timeline,
            "kb/open-threads.md": self.open_threads,
            "kb/private-notes.md": self.private_notes,
            "scenes/scene-01.md": self.scene_01,
            "outline/act-two.md": self.outline,
        }
        if self.scene_02:
            files["scenes/scene-02.md"] = self.scene_02
        return files


async def seed_world(lib: Library, name: str, client: LLMClient, endpoint: str, *,
                     seed: int = 0, split: str = "dev", tags: Sequence[str] = ()) -> Episode:
    path = lib.path(name)
    if path.exists():
        raise Refused(f"{lib.root}: a world named {name!r} already exists")
    if split not in SEED_SPLITS:
        raise Refused(f"seed-world uses the {', '.join(SEED_SPLITS)} splits")
    if endpoint not in client.endpoints:
        raise Refused(f"unknown endpoint {endpoint!r}; models.toml has {sorted(client.endpoints)}")
    tags = list(dict.fromkeys(["seeded", *tags]))
    prime = world_prime(seed)
    agent = Agent(build_model(client, endpoint, seed=seed % 2**31), output_type=PromptedOutput(_World), retries=3,
                  model_settings=agent_settings(client, endpoint, max_tokens=12288, temperature=0.7))

    @agent.output_validator
    def substantial(world: _World) -> _World:
        if short := [p for p, text in world.files().items()
                     if len(text.split()) < (180 if p.startswith("scenes/") else 25)]:
            raise ModelRetry(f"Develop these files with concrete story material: {', '.join(short)}")
        return world

    result = await agent.run(
        f"Write a new fictional world named {name}, already midway through its story. "
        f"Creative prompts: {json.dumps(prime, ensure_ascii=False)}. User tags: {', '.join(tags[1:]) or 'none'}. "
        "Write Markdown for each field. Establish the setting and its constraints, a cast with different aims "
        "and recognizable voices, a timeline of committed events, and live threads. In private_notes, name who "
        "knows each secret and what the others believe; do not put those secrets in the public files. "
        "Write one or two full manuscript scenes (300–500 words each) with dialogue and a consequential choice, "
        "not scene summaries. Leave a concrete next beat. Make the act-two outline a working draft with competing "
        "threads or a continuity snag that can be repaired without changing established events."
    )
    files = result.output.files()
    ep = Episode(name, name, "root", split, files=files, file_revs=dict.fromkeys(files, 1),
                 state={"file_acl": {"kb/private-notes.md": []}},
                 meta={"source_group": name, "split": split, "tags": tags, "seed": seed, "creative_prime": prime})
    lib.create(ep)
    return ep
