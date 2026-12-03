"""Write a new world at a point where several kinds of story task are playable."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict
from pydantic_ai import Agent, ModelRetry, PromptedOutput

from writing_assistant.episode import Episode
from writing_assistant.episode.library import Library
from writing_assistant.llm.client import LLMClient
from writing_assistant.llm.models import agent_settings, build_model
from writing_assistant.master.taxonomy import Work, world_prime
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


def brief(name: str, prime: dict, tags: Sequence[str] = ()) -> str:
    """The seeder's prompt for a prime from `world_prime`."""
    facets = "; ".join(f"{facet}: {f['term']}" + (f" ({f['path'][-2].replace('_', ' ')})" if len(f["path"]) > 1 else "")
                       for facet, f in prime["facets"].items())
    names = ", ".join(n["name"] for n in prime["names"])
    if premise := prime["premise"]:
        opening = (f"Write a story set inside the existing fictional world {premise['title']}"
                   + (f": {premise['synopsis']}" if premise["synopsis"] else "")
                   + (f" (tags: {', '.join(premise['tags'])})" if premise["tags"] else "")
                   + f". Name this project {name}; it is already midway through its story. Keep the setting's "
                   f"established rules and work in this conflict and twist: {facets}. Tone: {prime['tone']}. "
                   f"Names you may use where they fit the setting: {names}.")
    else:
        opening = (f"Write a new fictional world named {name}, already midway through its story. "
                   f"Creative prompts: {facets}. Tone: {prime['tone']}. Name the cast from these: {names}.")
        if prime["mode"] == "real-world":
            opening += " Set it in the real world, historically grounded: no magic, no invented technology."
    if works := prime["inspirations"]:
        listed = " and ".join(w["title"] + (f" ({w['synopsis']})" if w["synopsis"] else "")
                           + (f" [tags: {', '.join(w['tags'])}]" if w["tags"] else "") for w in works)
        opening += (f" Take inspiration from {listed}: detail, structure or atmosphere, blended with the prompts; "
                    "do not reuse their characters, names or plots. End kb/world.md with an Inspirations section "
                    "saying what each one contributed.")
    return (
        f"{opening} User tags: {', '.join(tags) or 'none'}. "
        "Write Markdown for each field. Establish the setting and its constraints, a cast with different aims "
        "and recognizable voices, a timeline of committed events, and live threads. In private_notes, name who "
        "knows each secret and what the others believe; do not put those secrets in the public files. "
        "Write one or two full manuscript scenes (300–500 words each) with dialogue and a consequential choice, "
        "not scene summaries. Leave a concrete next beat. Make the act-two outline a working draft with competing "
        "threads or a continuity snag that can be repaired without changing established events."
    )


async def seed_world(lib: Library, name: str, client: LLMClient, endpoint: str, *,
                     seed: int = 0, split: str = "dev", tags: Sequence[str] = (), mode: str = "original",
                     inspirations: Sequence[Work] = (), pre_existing: Work | None = None) -> Episode:
    path = lib.path(name)
    if path.exists():
        raise Refused(f"{lib.root}: a world named {name!r} already exists")
    if split not in SEED_SPLITS:
        raise Refused(f"seed-world uses the {', '.join(SEED_SPLITS)} splits")
    if endpoint not in client.endpoints:
        raise Refused(f"unknown endpoint {endpoint!r}; models.toml has {sorted(client.endpoints)}")
    prime = world_prime(seed, mode, inspirations, pre_existing)
    provenance = ["existing-world" if pre_existing else f"mode:{mode}", *(["inspired"] if prime["inspirations"] else [])]
    agent = Agent(build_model(client, endpoint, seed=seed % 2**31), output_type=PromptedOutput(_World), retries=3,
                  model_settings=agent_settings(client, endpoint, max_tokens=12288, temperature=0.7))

    @agent.output_validator
    def substantial(world: _World) -> _World:
        if short := [p for p, text in world.files().items()
                     if len(text.split()) < (180 if p.startswith("scenes/") else 25)]:
            raise ModelRetry(f"Develop these files with concrete story material: {', '.join(short)}")
        return world

    result = await agent.run(brief(name, prime, tags))
    files = result.output.files()
    ep = Episode(name, name, "root", split, files=files, file_revs=dict.fromkeys(files, 1),
                 state={"file_acl": {"kb/private-notes.md": []}},
                 meta={"source_group": name, "split": split, "tags": list(dict.fromkeys(["seeded", *provenance, *tags])),
                       "seed": seed, "prime": prime})
    lib.create(ep)
    return ep
