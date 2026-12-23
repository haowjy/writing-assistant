"""Model-backed scorers for `metrics`: equivalence judges, embedders, reward models, graders.

Torch and transformers are the `train` extra and are imported only when a scorer is built, so
the core and `bench` installs import this module freely. Every model is pinned to a Hub
revision in `MODELS`; a scorer that loads another revision is a different eval version (`Track.eval_version`).

Grading is separate from the training reward. Trainers optimise `TRAINING_REWARD`; the quality
column of every per-prompt table comes from `GRADER` (`grader()`), which may never be a model a
track trained against (the paper trained on Skywork-8B and graded with a Qwen3-235B judge,
Section 4). Which grader is open until one passes a blind check on fiction; both are provisional.

Distinct clusters on fiction read whole stories. NoveltyBench v1.0's DeBERTa classifier reads
the first 128 tokens of each response (its README, "Note on classifier input length"; 95% of
our stock Qwen3-8B responses are longer). `LLMEquivalence` applies NoveltyBench v1.1's
full-context equivalence definition behind the same `metrics.Equivalent` interface and is the
fiction partition (`evaluate.score_arm`); DeBERTa stays for short answers and for comparison
with published numbers (Table 1).

The paper's Jina v5 is loaded in process because its task adapter (`text-matching`) is not
exposed by a generic embeddings server. Jina v5 is CC BY-NC 4.0: research evaluation only.

The writer is not pinned here: its weights are the `weights` of its models.toml endpoint,
which the serve argv and the recipe both read (`runs.py`).
"""

from __future__ import annotations

import asyncio
import atexit
import json
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MODELS_TOML = Path(__file__).resolve().parents[4] / "models.toml"


@dataclass(frozen=True)
class Pin:
    repo: str
    revision: str
    licence: str


MODELS: dict[str, Pin] = {
    "partition": Pin("yimingzhang/deberta-v3-large-generation-similarity", "4e11444c12adf9837e58ae1e598472c45b1d3bd9", "unset (NoveltyBench MIT)"),
    "partition-tokenizer": Pin("microsoft/deberta-v3-large", "64a8c8eab3e352a784c658aef62be1662607476f", "mit"),
    "jina-v5-small": Pin("jinaai/jina-embeddings-v5-text-small", "dd76d535f5447ca3897a9c893fb1e612ead98192", "cc-by-nc-4.0"),
    "qwen3-embed-0.6b": Pin("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", "apache-2.0"),
    "skywork-v2-qwen3-4b": Pin("Skywork/Skywork-Reward-V2-Qwen3-4B", "fd958fef475f323f4e6b195930e3dd918485c668", "apache-2.0"),
    "skywork-v2-llama-8b": Pin("Skywork/Skywork-Reward-V2-Llama-3.1-8B", "cba2f842f3f1af2f1b2f0d35e794d789976390c5", "llama3.1"),
    "qwen3-4b": Pin("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", "apache-2.0"),
    "qwen3-1.7b": Pin("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "apache-2.0"),
    "qwen3-0.6b": Pin("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", "apache-2.0"),
    "luar-mud": Pin("rrivera1849/LUAR-MUD", "a811e5b7bc7d9f623f49536c18fe6d96bec26ae1", "apache-2.0"),
    "styledistance": Pin("StyleDistance/styledistance", "b7df5f0b0480773c097ba3121d83ca32b71015ca", "mit"),
    "wqrm": Pin("Salesforce/WQRM", "1fc117dcf9504fca2f9f822420db93547c139537", "mit"),
    "wqrm-pre": Pin("Salesforce/WQRM-PRE", "6793823730e210b815185a0a316ab2932fda2c74", "mit"),
}

# NoveltyBench's classifier check: each side truncated to 128 tokens, P(equivalent) > 0.102.
PARTITION_MAX_TOKENS = 128
PARTITION_THRESHOLD = 0.102


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class DebertaEquivalence:
    """NoveltyBench's `classifier_score`, batched over the heads a response is checked against.

    Input ids are [CLS] a [SEP] b [SEP] with token types 0 through the first [SEP], 1 after.
    """

    def __init__(self, device: str | None = None, batch: int = 64) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok, model = MODELS["partition-tokenizer"], MODELS["partition"]
        self.torch, self.device, self.batch = torch, device or _device(), batch
        self.tok = AutoTokenizer.from_pretrained(tok.repo, revision=tok.revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(model.repo, revision=model.revision)
        self.model.to(self.device).eval()

    def _ids(self, s: str) -> list[int]:
        return self.tok.encode(s, truncation=True, max_length=PARTITION_MAX_TOKENS, add_special_tokens=False)

    def scores(self, response: str, heads: Sequence[str]) -> list[float]:
        torch, tok = self.torch, self.tok
        out: list[float] = []
        r_ids = self._ids(response)
        for i in range(0, len(heads), self.batch):
            rows, types = [], []
            for h in heads[i : i + self.batch]:
                # NoveltyBench passes (head, response) in that order.
                a = [tok.cls_token_id, *self._ids(h), tok.sep_token_id]
                ids = a + r_ids + [tok.sep_token_id]
                rows.append(ids)
                types.append([0] * len(a) + [1] * (len(ids) - len(a)))
            width = max(map(len, rows))
            pad = tok.pad_token_id
            iids = torch.tensor([r + [pad] * (width - len(r)) for r in rows], device=self.device)
            tids = torch.tensor([t + [0] * (width - len(t)) for t in types], device=self.device)
            mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], device=self.device)
            with torch.inference_mode():
                logits = self.model(input_ids=iids, token_type_ids=tids, attention_mask=mask).logits
            out += logits.float().softmax(-1)[:, 1].cpu().tolist()
        return out

    def __call__(self, response: str, heads: Sequence[str]) -> list[bool]:
        return [s > PARTITION_THRESHOLD for s in self.scores(response, heads)]


class JinaEmbedder:
    """The paper's evaluation embedder, `text-matching` task adapter (symmetric similarity;
    the paper does not name the task, and text-matching is the card's task for comparing two
    texts of the same kind)."""

    def __init__(self, device: str | None = None, batch: int = 16, max_length: int = 8192) -> None:
        import torch
        from transformers import AutoModel

        pin = MODELS["jina-v5-small"]
        self.device, self.batch, self.max_length = device or _device(), batch, max_length
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(pin.repo, revision=pin.revision, trust_remote_code=True, dtype=dtype)
        self.model.to(self.device).eval()

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        rows = []
        for i in range(0, len(texts), self.batch):
            e = self.model.encode(texts=list(texts[i : i + self.batch]), task="text-matching", max_length=self.max_length)
            rows.append(np.asarray(e.float().cpu() if hasattr(e, "cpu") else e, dtype=np.float32))
        return np.concatenate(rows) if rows else np.zeros((0, 0), np.float32)


# The training reward: Skywork-V2-Llama-3.1-8B after the 4B failed the 0.8 within-prompt
# Spearman gate. Validated for the idea tracks by `flattery-probe` and `wqrm-calibration`
# (2026-12-19, `CP/jobs/preflight-flattery-probe/README.md`): it prefers the flattery / list /
# padded rewrite 5.0% / 18.3% / 8.3% of the time vs Flattery/Fluff/Fog's v0.2 89.5% (list) /
# 60.1% (verbose). Caveat: zero within-prompt agreement with WQRM on fiction (rho = -0.035), and
# it prefers stock Qwen3-8B over PG-19 human literature (AUC 0.127); Track 10 uses WQRM
# (`harness/style.py`, AUC 0.994), never Skywork.
TRAINING_REWARD = "skywork-v2-llama-8b"
# Not validated for fiction: the flattery probe passed, but the WQRM comparison above failed
# (no agreement, and it ranks stock model output above human literature). Tracks that train fiction
# against it must show their gains hold under WQRM or the grader. (Tech lead, 2026-12-19.)
REWARD_VALIDATED = False
# The grader of every table's quality column: a `MODELS` key (a reward model) or
# `judge:<models.toml endpoint>` (`LLMJudge`). Never `TRAINING_REWARD`. Provisional: the paper's
# evaluation judge form on the largest local judge, until a grader passes a blind check on fiction.
GRADER = "judge:qwen3-32b-mini"
GRADER_VALIDATED = False
# The fiction partition's judge (`LLMEquivalence`), a models.toml endpoint. Provisional likewise.
EQUIVALENCE_JUDGE = "qwen3-32b-mini"


class RewardModel:
    """A Skywork-Reward-V2 sequence classifier: the scalar reward of (prompt, response). The
    default is the training reward (`TRAINING_REWARD`), provisional (`REWARD_VALIDATED`): it
    passed `flattery-probe` but failed `wqrm-calibration` on fiction."""

    def __init__(self, name: str = TRAINING_REWARD, device: str | None = None, batch: int = 8,
                 max_length: int = 16384) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        pin = MODELS[name]
        self.name, self.torch, self.batch, self.max_length = name, torch, batch, max_length
        self.device = device or _device()
        self.tok = AutoTokenizer.from_pretrained(pin.repo, revision=pin.revision)
        kw: dict[str, Any] = {"num_labels": 1, "dtype": torch.bfloat16 if self.device == "cuda" else torch.float32}
        self.model = AutoModelForSequenceClassification.from_pretrained(pin.repo, revision=pin.revision, **kw)
        self.model.to(self.device).eval()

    def __call__(self, prompt: str, responses: Sequence[str]) -> list[float]:
        torch, out = self.torch, []
        for i in range(0, len(responses), self.batch):
            chats = [[{"role": "user", "content": prompt}, {"role": "assistant", "content": r}]
                     for r in responses[i : i + self.batch]]
            text = [self.tok.apply_chat_template(c, tokenize=False) for c in chats]
            # The chat template already holds the BOS token; don't add a second.
            enc = self.tok(text, return_tensors="pt", padding=True, truncation=True, max_length=self.max_length,
                           add_special_tokens=False).to(self.device)
            with torch.inference_mode():
                out += self.model(**enc).logits[:, 0].float().cpu().tolist()
        return out


# --- local LLM judges ---------------------------------------------------------------------

class _Endpoint:
    """Blocking calls to one models.toml chat endpoint, concurrent up to its `concurrency`.

    The calls run on this endpoint's own event loop in a daemon thread, so `ask` works from
    plain code and from code already inside a running loop (an `asyncio.run` job that grades
    after generating); a second loop driven in the caller's thread raises there."""

    def __init__(self, endpoint: str) -> None:
        from writing_assistant.llm.client import LLMClient

        self.endpoint, self.client = endpoint, LLMClient(MODELS_TOML)
        self.context = int(self.client.endpoints[endpoint].get("context_window", 32768))
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, name=f"endpoint-{endpoint}", daemon=True).start()
        atexit.register(lambda: asyncio.run_coroutine_threadsafe(self.client.aclose(), self.loop).result())

    def ask(self, users: Sequence[str], *, system: str = "", max_tokens: int) -> list[str]:
        pre = [{"role": "system", "content": system}] if system else []

        async def run() -> list[str]:
            recs = await asyncio.gather(*(self.client.chat([*pre, {"role": "user", "content": u}], endpoint=self.endpoint,
                                                           temperature=0.0, max_tokens=max_tokens) for u in users))
            return [r.response for r in recs]

        return asyncio.run_coroutine_threadsafe(run(), self.loop).result()


def _last_json(text: str) -> Any:
    """The last top-level JSON object in a reply (judges reason first, then answer)."""
    found, i, dec = None, text.find("{"), json.JSONDecoder()
    while i != -1:
        try:
            found, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            end = i + 1
        i = text.find("{", end)
    if not isinstance(found, dict):
        raise ValueError(f"no JSON object in judge reply: {text[-300:]!r}")
    return found


# Creative Priming, Appendix K, Figure 17 (the response-quality judge), Part 1 and the
# instructions, reflowed from the PDF. Part 2 (prompt-specific components) exists only for
# NoveltyBench's curated prompts, so the score here is the mean of the six universal components.
JUDGE_TEMPLATE = """You are an expert evaluator assessing the quality of an AI response. You will evaluate the response on UNIVERSAL components (applicable to all responses).

## PROMPT
{prompt}

## RESPONSE TO EVALUATE
{response}

---

# UNIVERSAL COMPONENTS

Evaluate each of the following components on a scale of 0-100.

### 1. Instruction Following
How well does the response address what was actually asked?
- 0-20: Ignores or fundamentally misunderstands the prompt
- 21-40: Addresses the prompt partially but misses key requirements
- 41-60: Addresses the main request but overlooks minor specifications
- 61-80: Follows instructions well with only trivial deviations
- 81-100: Precisely and completely follows all instructions

### 2. Coherence
Is the response logically structured and easy to follow?
- 0-20: Disorganized, contradictory, or incomprehensible
- 21-40: Poor structure with unclear logical flow
- 41-60: Adequate structure but some confusing transitions or organization
- 61-80: Well-organized with clear logical progression
- 81-100: Exceptionally well-structured with seamless logical flow

### 3. Completeness
Does it fully address the prompt without obvious gaps?
- 0-20: Severely incomplete; misses most aspects of the prompt
- 21-40: Addresses some aspects but leaves significant gaps
- 41-60: Covers main points but lacks depth or misses secondary aspects
- 61-80: Thorough coverage with only minor omissions
- 81-100: Comprehensively addresses all aspects of the prompt

### 4. Conciseness
Is the response appropriately sized---not padded, not truncated?
- 0-20: Extremely verbose/padded OR severely truncated
- 21-40: Noticeably too long or too short for the task
- 41-60: Somewhat inefficient length but acceptable
- 61-80: Appropriate length with minor verbosity or brevity issues
- 81-100: Optimally sized for the task at hand

### 5. Clarity
Is the language clear and unambiguous?
- 0-20: Confusing, jargon-heavy, or ambiguous throughout
- 21-40: Frequently unclear or poorly worded
- 41-60: Generally understandable but some unclear passages
- 61-80: Clear language with only occasional ambiguity
- 81-100: Exceptionally clear and precise language throughout

### 6. Surprise
Does the response offer something unexpected while still fulfilling the original request? Does it challenge implicit assumptions, introduce novel angles, or deliver value beyond the obvious interpretation---without departing from what was asked?
- 0-20: Entirely predictable; the most generic possible response to this prompt
- 21-40: Mostly boilerplate with perhaps one minor unexpected element
- 41-60: Competent but unsurprising; follows the expected path without deviation
- 61-80: Contains notable unexpected elements---a fresh angle, an unconventional example, or a thought-provoking reframe---while still satisfying the request
- 81-100: Genuinely surprising; reframes the problem, surfaces hidden assumptions, or delivers insight the prompter didn't know they wanted---yet still fully answers the prompt

---

# EVALUATION INSTRUCTIONS

First, reason through your evaluation step by step BEFORE assigning any scores. For each component, discuss what the response does well and where it falls short relative to the rubric. Reference specific parts of the response to support your reasoning. After you have reasoned through ALL components, provide your final scores in the JSON format below.

## Step 1: Reasoning

Work through each component one at a time. For each, consider:
- What specific aspects of the response are relevant to this component?
- Where does the response fall within the scoring rubric?
- Are there any edge cases or tensions between quality and convention?

Write your reasoning in plain text. Be thorough but focused.

## Step 2: Final Scores

After your reasoning is complete, provide your scores in the following JSON format. The justifications should be brief summaries of your reasoning above. Do not include any text after the JSON block.

```json
{{
  "universal": {{
    "instruction_following": {{ "score": <0-100>, "justification": "<brief summary>" }},
    "coherence":             {{ "score": <0-100>, "justification": "<brief summary>" }},
    "completeness":          {{ "score": <0-100>, "justification": "<brief summary>" }},
    "conciseness":           {{ "score": <0-100>, "justification": "<brief summary>" }},
    "clarity":               {{ "score": <0-100>, "justification": "<brief summary>" }},
    "surprise":              {{ "score": <0-100>, "justification": "<brief summary>" }}
  }}
}}
```"""
UNIVERSAL = ("instruction_following", "coherence", "completeness", "conciseness", "clarity", "surprise")


class LLMJudge:
    """Response quality, 0-100, from a local chat endpoint with the paper's evaluation judge
    (`JUDGE_TEMPLATE`): reads the whole response. A `Quality` callable, as `RewardModel` is."""

    def __init__(self, endpoint: str, max_tokens: int = 4096) -> None:
        self.name, self.max_tokens, self.ep = f"judge:{endpoint}", max_tokens, _Endpoint(endpoint)

    def __call__(self, prompt: str, responses: Sequence[str]) -> list[float]:
        replies = self.ep.ask([JUDGE_TEMPLATE.format(prompt=prompt, response=r) for r in responses],
                              max_tokens=self.max_tokens)
        out = []
        for reply in replies:
            u = _last_json(reply)["universal"]
            out.append(float(np.mean([float(u[k]["score"]) for k in UNIVERSAL])))
        return out


def grader(spec: str = GRADER) -> RewardModel | LLMJudge:
    """The quality scorer of every per-prompt table. Refuses the training reward."""
    if spec == TRAINING_REWARD:
        raise ValueError(f"{spec} is the training reward; a track is never graded by the model it trained against")
    if spec.startswith("judge:"):
        return LLMJudge(spec.removeprefix("judge:"))
    return RewardModel(spec)


# NoveltyBench v1.1's equivalence definition (`JUDGE_SYSTEM` in `src/partition.py` at
# 64a23be6), asked of one new response against the current class heads (the greedy partition
# `metrics.partition` runs) instead of one call per set.
EQUIVALENCE_SYSTEM = """A language model was asked the same prompt several times. Decide which of its earlier responses the new response is equivalent to.

Two responses are equivalent if a user who had read one would gain essentially nothing from the other: the same central answer, recommendation, plot, argument or image, differing only in wording, formatting, length, ordering or minor detail. They are distinct if the central content differs, even when structure or register is shared. A list is distinct only if most of its items differ.

Answer with JSON only: {"equivalent": [the indices of the earlier responses the new response is equivalent to]}"""


class LLMEquivalence:
    """A full-context `metrics.Equivalent`: one call per new response with the heads it is
    checked against, split across calls when they would not fit the endpoint's context."""

    def __init__(self, endpoint: str = EQUIVALENCE_JUDGE, max_tokens: int = 256) -> None:
        self.name, self.max_tokens, self.ep = f"llm-equivalence:{endpoint}", max_tokens, _Endpoint(endpoint)
        self.budget = 3 * (self.ep.context - max_tokens - 512)  # characters, at ~3 per token

    def __call__(self, response: str, heads: Sequence[str]) -> list[bool]:
        chunks: list[list[int]] = [[]]
        used = len(response)
        for i, h in enumerate(heads):
            if chunks[-1] and used + len(h) > self.budget:
                chunks.append([])
                used = len(response)
            chunks[-1].append(i)
            used += len(h)
        users = ["\n\n".join([*(f'<earlier index="{j}">\n{heads[i]}\n</earlier>' for j, i in enumerate(c)),
                               f"<new>\n{response}\n</new>"]) for c in chunks]
        out = [False] * len(heads)
        for c, reply in zip(chunks, self.ep.ask(users, system=EQUIVALENCE_SYSTEM, max_tokens=self.max_tokens)):
            for j in _last_json(reply)["equivalent"]:
                if 0 <= int(j) < len(c):
                    out[c[int(j)]] = True
        return out
