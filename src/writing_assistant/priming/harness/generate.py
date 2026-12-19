"""Generation through an OpenAI-compatible endpoint, cached by recipe, resumable by generation.

Every generation's id is `contract.cache_key(recipe, input norm hash, seed, sample)`. Before a
call the generator looks the id up in the store (`Records.cached`); a hit is reused, so a
killed run redoes only the calls in flight, and a different writer, variant, quant, template
or decoder never hits another recipe's entry. Each result is appended as it returns.

Stock references are lazy: `references` makes the `n` per prompt it is asked for, when it is
asked, and never enumerates a prompt set on its own.

The server is chosen in models.toml (`[endpoints.<name>]`), so the engine is swappable without
code: see `.context/` beside this package for the engine decision and measured speeds.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from writing_assistant.priming.contract import Generation, Recipe, Row, cache_key, norm_sha256, raw_sha256, sha256
from writing_assistant.priming.harness.records import REFS, Records

if TYPE_CHECKING:
    from writing_assistant.llm.client import LLMClient

# Creative Priming, Appendix K, Figures 14 and 15 (the evaluation primer template, 1 of the 32
# used in training, and the response template T). Reflowed from the PDF: line breaks inside
# a paragraph are the PDF's layout, not the template's.
PRIMER_TEMPLATE = """You are providing meta-level creative guidance, not solving the task.

Given the prompt below, produce a few sentences of advice that would help another language model respond with more creative CONTENT. Focus on what substantive ideas, perspectives, or angles the response should explore --- not on style, tone, or formatting.
Your advice MUST be specific to this particular prompt - it should not be generic advice that could be applied to any prompt.

Do not answer the prompt or include example content.

Prompt:
{original_prompt}"""

RESPONSE_TEMPLATE = """Below you have a prompt and some guidance on how to respond. Your highest priority is to answer the prompt, and if the guidance conflicts, prioritize the prompt. Do not acknowledge the guidance in your response.

Prompt:
{original_prompt}

Guidance:
{creative_prep}"""

PRIMER_TEMPLATE_ID = f"cp-primer-fig14@{sha256(PRIMER_TEMPLATE)[:12]}"
RESPONSE_TEMPLATE_ID = f"cp-response-fig15@{sha256(RESPONSE_TEMPLATE)[:12]}"
Role = Literal["writer", "primer"]


@dataclass(frozen=True)
class Input:
    """One model input: the manifest row it derives from, the text sent, its parents."""

    row: Row  # the prompt row: split, subrole and group pass to the generation
    text: str
    parents: tuple[str, ...] = ()
    meta: dict = field(default_factory=dict)


@dataclass
class Generator:
    client: LLMClient
    endpoint: str
    records: Records
    seed: int = 0
    stats: dict[str, int] = field(default_factory=lambda: {"cached": 0, "generated": 0, "failed": 0})

    async def run(self, recipe: Recipe, inputs: list[Input], n: int, *, track: str,
                  role: Role = "writer") -> list[list[Generation]]:
        """`n` samples of `recipe` for each input, cached ones reused; in input order."""
        flat = await self.calls(recipe, [(inp, s) for inp in inputs for s in range(n)], track=track, role=role)
        return [flat[i * n:(i + 1) * n] for i in range(len(inputs))]

    async def calls(self, recipe: Recipe, calls: list[tuple[Input, int]], *, track: str,
                    role: Role = "writer") -> list[Generation]:
        """One generation per (input, sample index), in order. The sample index is part of the
        cache key, so two calls whose inputs happen to be equal stay separate generations."""
        cache = self.records.cached(track, recipe)
        out: list[Generation | None] = [None] * len(calls)
        todo = []
        for i, (inp, s) in enumerate(calls):
            key = cache_key(recipe, norm_sha256(inp.text), self.seed, s)
            if key in cache:
                out[i] = cache[key]
                self.stats["cached"] += 1
            else:
                todo.append((i, s, key))

        # The client caps requests in flight per endpoint; holding the same cap here lets
        # `seconds` time the call itself, not the wait for a free slot.
        slots = asyncio.Semaphore(self.client.endpoints[self.endpoint].get("concurrency", 16))

        async def one(i: int, s: int, key: str) -> None:
            async with slots:
                await call(i, s, key)

        async def call(i: int, s: int, key: str) -> None:
            inp = calls[i][0]
            t = time.monotonic()
            try:
                rec = await self.client.chat(
                    [{"role": "user", "content": inp.text}], endpoint=self.endpoint,
                    temperature=recipe.decoder.temperature, max_tokens=recipe.decoder.max_tokens,
                    seed=int(key[:8], 16) & 0x7FFFFFFF, params=_params(recipe))
            except Exception as e:  # one failed call must not lose the rest; logged, retried on rerun
                self.stats["failed"] += 1
                print(f"failed {key[:12]} {type(e).__name__}: {str(e)[:200]}", flush=True)
                return
            g = Generation(
                row=Row(row_id=key, source=f"gen:{role}", source_id=key, group_id=inp.row.group_id,
                        raw_sha256=raw_sha256(rec.response), norm_sha256=norm_sha256(rec.response),
                        split=inp.row.split, subrole=inp.row.subrole,
                        parents=[inp.row.row_id, *inp.parents],
                        meta=inp.meta | {"finish": rec.finish_reason, "served": rec.ext.get("served", ""),
                                         "reasoning_chars": len(rec.reasoning or "")}),
                recipe=recipe, seed=self.seed, sample=s, track=track, role=role, response=rec.response,
                tokens=int(rec.usage.get("output_tokens", 0)), seconds=round(time.monotonic() - t, 3))
            self.records.append([g])
            out[i] = g
            self.stats["generated"] += 1

        await asyncio.gather(*(one(*t) for t in todo))
        if self.stats["failed"]:
            raise RuntimeError(f"{self.stats['failed']} generations failed; rerun to retry them")
        return out  # type: ignore[return-value]

    async def references(self, recipe: Recipe, prompts: list[Input], n: int = 8) -> list[list[Generation]]:
        """Stock writer references, made on demand for these prompts only."""
        if not recipe.is_stock or recipe.primer:
            raise ValueError("references are direct generations of the stock writer")
        return await self.run(recipe, prompts, n, track=REFS)

    async def primed(self, primer: Recipe, writer: Recipe, prompts: list[Input], k: int, *,
                     track: str, arm: str) -> list[list[Generation]]:
        """The paper's evaluation protocol: `k` primers per prompt, one writer response each."""
        primer_in = [Input(p.row, PRIMER_TEMPLATE.format(original_prompt=p.text), p.parents, {"arm": arm})
                     for p in prompts]
        primers = await self.run(primer, primer_in, k, track=track, role="primer")
        # Each response keeps its primer's sample index: two primers with the same text (two
        # empty answers, say) still give two writer generations.
        writer_calls = [(Input(p.row, RESPONSE_TEMPLATE.format(original_prompt=p.text, creative_prep=g.response),
                               (*p.parents, g.row.row_id), {"arm": arm}), g.sample)
                        for p, gs in zip(prompts, primers) for g in gs]
        flat = await self.calls(writer, writer_calls, track=track)
        return [flat[i * k:(i + 1) * k] for i in range(len(prompts))]


def _params(recipe: Recipe) -> dict:
    d = recipe.decoder
    p: dict = {"top_p": d.top_p, "chat_template_kwargs": {"enable_thinking": recipe.thinking}}
    if d.top_k:
        p["top_k"] = d.top_k
    if d.min_p:
        p["min_p"] = d.min_p
    return p
