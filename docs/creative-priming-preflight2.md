# Creative priming: reference size, whole-story distinctness, and style drift

These are checks on the loop metrics, not new keep-rules. No audit or test data was read and the
Table 1 reproduction stayed paused. Paths below are relative to
`CP=/data/jimyao/research/writing-assistant/creative-priming/v0`. Model scores, raw stories, and
book passages remain outside Git.

## Deviation: freeze eight stock references per prompt

The old gate asks whether the candidate is farther than 0.20 cosine distance from **every**
stock sample. Adding another sample can only make this harder. We took the existing thinking-on
Jina v5-small `text-matching` arrays in `jobs/preflight-spread-and-sizing/emb/`. We joined responses
to the ordered m5 loop prompt selection by parent and sample, then reproduced the minimum-distance
means and valid-reference counts in the original run's `shards/table.on.*.json` before resampling.
For every candidate with (g) references farther than 0.20 out of (N) valid references, the exact
pass rate over all size-(n) subsets is `comb(g,n) / comb(N,n)`. This computes the effect of changing
reference count without changing the candidate, stock recipe, or prompt. We average within prompt
first, then across prompts. This is the deviation gate on its own, before any quality filtering.

| Fiction arm | Candidates on the same 44 prompts | Nearest of 4 | Nearest of 8 | Nearest of 16 | Mean of 4 / 8 / 16 |
|---|---:|---:|---:|---:|---:|
| Verbalized Sampling | 700 | 29.4% | 25.4% | 21.8% | 41.0 / 41.0 / 41.0% |
| Repaired taxonomy | 704 | 25.6% | 22.4% | 20.0% | 34.6 / 34.6 / 34.2% |
| Untrained creative primer | 703 | 5.0% | 3.8% | 3.1% | 9.1 / 8.6 / 8.0% |

Source: `jobs/preflight2-deviation/shards/deviation.json` (includes nonfiction and the mean's
512 random subsets per prompt). We held the prompt panel fixed by using only prompts with all
16 references nonempty; the original run had 45 fiction prompts. **No prompt had 32 or 64
references in these arrays; neither point was measured.** Across all 45 fiction prompts, excluding
every non-stop candidate and reference still gives the same result at a fixed eight: **4.3%**
untrained creative primer, **24.9%** Verbalized Sampling, **22.7%** taxonomy. The untrained primer
has 2 empty and 4 cap-hit responses out of 720, vs 5 empty and 5 cap hits out of 720 stock
references; they are not the cause of the gap. This is evidence about the Jina gate, not evidence
that the untrained primer never changes the plot. For example, the untrained Marvel-wormhole
response and its closest stock response both wake in a superhero city (0.061 distance, only
1 of 16 references beyond 0.20); compare the taxonomy pilot-in-a-mecha response to the
shadows-on-the-wall prompt (nearest 0.178, mean 0.214, 12 of 16 beyond 0.20). The latter passes a
mean-distance gate even though it still has nearby stock responses.

**Superseded (merge into `cp-int`, 2026-12-19):** the harness adopted the expected distance to the
nearest of 4 references, computed exactly from all valid ones (`metrics.deviation`; reasons in
`src/writing_assistant/priming/harness/.context/CONTEXT.md`), not a frozen bank of eight. The
measurements here stand as evidence for the drift.

**Recommendation (not adopted):** Freeze the IDs of eight valid stock samples per prompt for comparisons; mark
prompts with fewer as insufficient for that comparison. This preserves the meaning of the
closest-reference gate and makes extra generated references irrelevant. The table's nearest-of-eight
column is the average over choices, not what any one frozen bank is guaranteed to produce. The
mean-distance pass rate changes less with reference count here, but switches the question from
“is there a nearby stock answer?” to “are stock answers far away on average?” Reusing 0.20 for it
would confound the switch with a looser gate. Keep the paper's fixed-64 result separate, not
numerically comparable to a fixed-eight result. Threshold validity against human plot judgments,
agreement across frozen banks, and the effect on the joint quality-plus-deviation gate remain open.

The spread job used the same **stock Qwen3-8B for primer and writer**, thinking on, no primer
training. Its fixed [primer template](../src/writing_assistant/priming/harness/generate.py)
asks for a few sentences of prompt-specific guidance on substantive ideas, not style or an
example answer; the writer sees the original prompt and this guidance, with the original
prompt taking priority. On the 45 fiction prompts, local raw distinct **fell from 4.67 to 3.89
clusters out of 16** while mean within-arm Jina distance ×100 nudged **10.20 → 10.98**. Over all
60 prompts, clusters were **4.53 → 4.45** and distance **9.65 → 10.79**. These are the earlier
`jobs/preflight-spread-and-sizing/summary.json` distinct and diversity fields; set them beside
the **4.3%** clean-candidate fixed-eight deviation pass above. Here the untrained primer shows
slightly wider embedding spread, no increase in DeBERTa distinctness, and few responses far
from stock. Neither embedding spread nor the DeBERTa count establishes plot diversity.

[Creative Priming, Table 1](https://arxiv.org/html/2611.11740#S5.T1) reports **12.3 → 20.6**
for mean embedding **diversity**, not distinct count. Its raw **distinct clusters** were
**18.1 → 20.0** out of 64. Our mean distance changes in the same direction but much less;
the local distinct count doesn't rise. This is not a failed Table 1 reproduction: prompt mix,
sample count, and local serving differ, and the held-out run was not made.

[Creative Priming, §4.1](https://arxiv.org/html/2611.11740) fixes 64 stock draws for precisely the
statistic we vary here; its training reward uses the mean instead. The direction agrees with the
standard minimum-order-statistic derivation in [Slaney et al., §VII](https://engineering.purdue.edu/~malcolm/yahoo/Slaney2008%28NearestNeighborsTASLP%29.pdf);
our finite-pool calculation does not assume independent draws from a fitted distribution.

## Style: compare drift to a within-book, register-matched band

We used Jane Austen's PG-19 train edition of *Emma* (158), cut at chapter headings and then into
non-overlapping 250-word windows. Quote share means the fraction of words between double quotes,
a proxy for dialogue, not a separation of all narrated and spoken passages. Of 603 windows,
the first five windows from each of 53 sufficiently long chapters form the 5v5 chapter episodes.
The lowest quote-share quartile is at or below 21.8%; the highest begins at 57.4%. The comparison
uses the same LUAR-MUD and StyleDistance model pins, episode construction, and cosine as
`jobs/preflight-av-ceiling-floor/summary.json`; the original floor samples across books rather
than chapter starts.

| Encoder, 5v5 | All Emma chapter pairs | Same register | Opposite register | Earlier cross-author mean | Opposite-register pairs below that mean |
|---|---:|---:|---:|---:|---:|
| LUAR-MUD | 0.950 | 0.956 | 0.934 | 0.880 | 4.6% |
| StyleDistance | 0.982 | 0.983 | 0.976 | 0.942 | 0.5% |

Source: `jobs/preflight2-within-book/shards/{chapters,summary}.json`. Same register pools
low/low and high/high chapter pairs (182); opposite register compares low to high (196).
The **0.022 LUAR register drop is about three quarters of the entire earlier 0.029 author gap**;
the **0.0065 StyleDistance drop is about one fifth of its 0.033 gap**. Using only comparisons
involving Austen as the floor raises the shares below it to 6.1% and 1.0%, respectively. The
StyleDistance floor is skewed: 83.2% of opposite-register 5v5 pairs fall *inside its preceding
cross-author interquartile range*, despite almost all clearing its mean. Do not read the floor
mean as a safe dividing line. At 1v1, 4.0% LUAR and 13.9% StyleDistance opposite-register pairs
fall below the pooled floor. These pair counts reuse the same passages; they are not independent
observations.

For a concrete check, the chapter introducing Mr. Weston's history (book-wide chapter 2,
4.0% quoted in its episode) and the chapter where Harriet shows Emma keepsakes from Mr. Elton
(chapter 40, 83.2%) score 0.811 LUAR, below the cross-author mean. Chapter 20 introduces Jane
Fairfax (0% quoted); against chapter 40 it scores 0.9405 StyleDistance, just below the pooled
floor. Both comparisons are still Austen against Austen.

[When Writing Style Drifts](https://arxiv.org/abs/2608.17979) controls for length and finds that
register/genre-like changes can affect authorship verification. This is a smaller, within-book
version of that warning, not a direct replication of its cross-genre benchmark. [StyleDistance](https://aclanthology.org/2025.naacl-long.436/)
deliberately learns to distinguish changes of expression even when content is held fixed;
a nonzero register effect is compatible with its design, not proof of topic leakage.

### Replication across four more train books

The direction held in all four: mixing a dialogue-heavy chapter with a narration-heavy
chapter lowers cosine relative to pairing two chapters in the same quote-share quartile.
The size and which encoder is affected more vary with the book.

| Book (eligible 5-window chapters) | LUAR same → opposite | LUAR below pooled floor | StyleDistance same → opposite | StyleDistance below pooled floor |
|---|---:|---:|---:|---:|
| Austen, *Northanger Abbey* (30) | .9463 → .9325 | 4.7% | .9862 → .9718 | 3.1% |
| Dickens, *Oliver Twist* (50) | .9154 → .9025 | 24.9% | .9807 → .9730 | 4.1% |
| Hardy, *Far from the Madding Crowd* (50) | .9409 → .9209 | 4.7% | .9798 → .9656 | 10.7% |
| Twain, *Pudd'nhead Wilson* (19) | .9370 → .9032 | 24.0% | .9544 → .9357 | 48.0% |

Source: `jobs/preflight2-within-book-{121,46675,107,102}/shards/{chapters,summary}.json`,
respectively. “Below” is the share of opposite-register pairs below the **earlier pooled
cross-author mean**, not a style failure rate. The Twain StyleDistance result is 12/25
pairs below the pooled mean, but 4/25 below the Twain-only cross-author mean. The opposite
register pair introducing Dawson's Landing vs Roxy's switch of the babies scores 0.841
StyleDistance. In *Oliver Twist*, the first 1,250 words of chapter 32 (Oliver's recovery)
are 31.1% quoted and chapter 52 (Fagin's trial and last night) 0%; their LUAR cosine is
0.778. This edition uses single quotes for speech: the original double-quote rule yielded
both chapter quartiles at zero. Checking the text, then using a separate speech-quote
heuristic for this edition, resolved the degenerate comparison; the embedded words did
not change. The quote fraction is still a proxy (e.g., embedded quotations and dialect
apostrophes).

**Decision:** Keep the coarse 5v5 view and both encoders, with a same-book human band
stratified by quote share next to the cross-author distribution. Plot raw 1v1 only as
diagnostics. A single low score cannot identify voice loss, especially when the scene
changes register; the results have not isolated dialogue's causal effect from topic,
character or scene function. These five train books do not establish a universal threshold
or show what happens on model text, new authors, or long-form generated drift curves.

## Whole-story distinctness: do not replace DeBERTa with this judge yet

The [NoveltyBench README](https://github.com/novelty-bench/novelty-bench/#metric-versions)
says its v1.0 classifier reads the first 128 tokens on each side, whereas v1.1 groups all
complete answers together with an LLM. On our sample 173 of 180 responses exceeded that
cap, and the median visible fraction was 17.7% (`jobs/preflight2-distinctness/shards/integrity.json`).
The question is whether a local *pairwise* judge using full text behaves better, not whether
we replicated NoveltyBench v1.1.

We used stock Qwen3-8B thinking-on generations with a nonempty answer and a normal stop.
The existing cache had 45 fiction-tagged loop-dev prompts with ≥2 available completions
(30 WritingPrompts, 15 NoveltyBench WildChat), so we took all 45, choosing two random
disjoint pairs apiece before looking at model scores. Pairs include scenes, outlines, and
answers that did not turn into fiction; fiction-tagged prompts do not guarantee stories.
Both scorers independently saw both orderings. The full-text scorer was Qwen3-32B Q4_K_M
with thinking off, temperature zero and 8,192 context tokens per slot with context shift
disabled. A live check showed the llama-server using 21,030 MiB on the 3090 (`gpu.log`);
we did not benchmark other quantizations. It calls each pair equivalent (E), distinct (D),
or outside the story rubric (X). DeBERTa uses the original 0.102 probability threshold.

**Calibration before comparison:** The full-text judge passed all 12 constructed, manually
labelled plot controls in each order: 6/6 equivalents and 6/6 distinct for balanced
accuracy 100%. The set includes plots told in reverse order and shared long openings
that lead to different endings. These are deliberately clear controls, not in-domain
accuracy. A separate **post hoc** manual spot-check of authentic generations, chosen to
examine failure modes, found **4/6 and 5/6 correct on narrative pairs** (equivalence
3/3 in both orders, distinctness 1/3 and 2/3: story balanced accuracy **66.7% / 83.3%**)
and **5/9 and 4/9 correct on non-story pairs** (should abstain). For example, Qwen called
two essays ranking actors' fictional armies equivalent instead of X in both orders
(`p003`). See `shards/validation.json` and `shards/spot-check.json` in the distinctness job.
These small, selected samples are diagnostics, not blind human agreement estimates.

| Order | Qwen says E, DeBERTa says D | Qwen says D, DeBERTa says E | Agree E / agree D | Qwen abstains | Disagree among binary comparisons |
|---|---:|---:|---:|---:|---:|
| A then B | 24 | 5 | 41 / 8 | 12 | 29/78 (37.2%) |
| B then A | 26 | 4 | 42 / 7 | 11 | 30/79 (38.0%) |

Source: `jobs/preflight2-distinctness/shards/comparison.json`. Among the 59 pairs where
**both** scorers give a stable binary answer across both orders, **20/59 (33.9%)** disagree:
19 extra merge calls from Qwen and 1 extra split. Stability is not a correction to overall
disagreement; it selects a subset. DeBERTa changed its call on 6/90 pairs; Qwen changed on
19/90 including switches to or from X. The direction is not what a missed-ending-only
theory predicts: full-context Qwen was usually the more aggressive merger.

- **Qwen merges, DeBERTa splits** (`p000`): Catherine and Li Hui restore a wrongly remembered
  ghost's reputation through historical investigation, even though one story centers on
  a community gathering at a well and the other on restoring Mei Lin's lantern. Both Qwen
  calls are E; DeBERTa's probabilities are 0.070/0.071. This is a reasonable merge at the
  plot-engine level, although readers could distinguish the specific actions.
- **Qwen splits, DeBERTa merges** (`p070`): both open on a crying Emily, but one is about
  never reconciling with a dead adoptive father and the other ends with a search for a
  living birth mother. DeBERTa scored both orders at 0.107 (just above threshold); Qwen
  and the spot-check call them distinct.
- **Qwen also overmerges** (`p038`): one Sans drinks all the town's ketchup and leaves
  on a quest for more; the other finishes one bottle and reveals his backup essence.
  Both scorers merge them; the spot-check treats the consequences as different.

**Decision:** DeBERTa is a legacy opening-based diagnostic, not a whole-plot metric. This
Qwen rubric adds useful counterexamples but has not earned use as a keep-rule. First
screen story eligibility separately, and calibrate an explicit plot-granularity rubric
with independent blind labels on stock and primed prose. Use an order-stable or joint
set comparison; these pair results do not measure the net change in greedy cluster counts.

## Running the probes

Use the bench + train environment. The two CPU preparation runs and the style summaries can run
directly; redirect stdout and stderr into their job directories. Submit DeBERTa/Qwen and style
embedding commands to the harness queue as owner `base`, with `{dir}` as the output argument.
Do not launch another GPU process alongside the queue.

- Size: `python scripts/priming/preflight2.py deviation CP/jobs/preflight2-deviation`.
- Style: `python scripts/priming/preflight2.py style {dir} --book 158`; run
  `python scripts/priming/preflight2.py style-summary DIR` after the job. Replication PG IDs
  are 121 (Austen), 46675 (Dickens), 107 (Hardy) and 102 (Twain), each in a separate directory.
- Plot: `python scripts/priming/preflight2.py pairs CP/jobs/preflight2-distinctness` builds the
  input to `python scripts/priming/preflight2_judge.py {dir} PATH_TO_QWEN3_GGUF` (23 GiB free
  queue requirement). Use [Qwen's Qwen3-32B Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen3-32B-GGUF),
  and wait for the download to complete before queueing. The job has saved controls,
  probabilities and pair shards; requeue to resume. Use a separate output directory if changing
  the rubric, sample, decode settings or checkpoint.
