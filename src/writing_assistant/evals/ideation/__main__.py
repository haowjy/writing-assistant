"""CLI for the 2-Phase Ideation & Pruning Eval (`writing_assistant.evals.ideation`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from writing_assistant.evals.ideation.benchmarks import (
    load_phase1_prompts,
    load_phase2_batches,
    validate_benchmarks,
)
from writing_assistant.evals.ideation.bridge import (
    DEFAULT_CRAFT_JUDGE_BASE_URL,
    DEFAULT_CRAFT_JUDGE_MODEL,
    DEFAULT_CRAFT_JUDGE_TEMPERATURE,
    STAGE_A_ARMS,
    run_stage_a_bridge,
)
from writing_assistant.evals.ideation.client import IdeationLLMClient, same_origin
from writing_assistant.evals.ideation.phase1 import VALID_PHASE1_ARMS, run_phase1_eval
from writing_assistant.evals.ideation.phase2 import run_phase2_eval
from writing_assistant.evals.ideation.priors import (
    DEFAULT_REGISTRY_PATH,
    DEFAULT_TVTROPES_DESC_PATH,
    PRIOR_FORMS,
    load_eval_priors,
    run_prior_ablation,
)
from writing_assistant.evals.ideation.race import (
    BASE_MODEL_ARMS,
    DEFAULT_RACE_ARMS,
    RACE_ARMS,
    BundleError,
    run_ideation_race,
)
from writing_assistant.evals.ideation.report import (
    write_phase1_report,
    write_phase2_report,
    write_prior_ablation_report,
    write_race_report,
    write_stage_a_report,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m writing_assistant.evals.ideation",
        description="2-Phase Ideation & Pruning Eval (Phase 1 divergence + Phase 2 pruning).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # validate-benchmarks
    p_val = sub.add_parser(
        "validate-benchmarks",
        help="Validate bundled Phase 1 prompts and Phase 2 batches.",
    )
    p_val.add_argument("--phase1-path", type=Path, default=None)
    p_val.add_argument("--phase2-path", type=Path, default=None)

    # phase1
    p1 = sub.add_parser("phase1", help="Run Phase 1 divergent ideation eval.")
    p1.add_argument("--base-url", default="http://minibox:8400/v1")
    p1.add_argument("--model", default="qwen3-14b")
    p1.add_argument("--annotator-base-url", default=None)
    p1.add_argument("--annotator-model", default=None)
    p1.add_argument("--embedding-base-url", default=None)
    p1.add_argument("--embedding-model", default="qwen3-embed-0.6b")
    p1.add_argument("--thinking", action="store_true", help="Enable Qwen3 thinking mode.")
    p1.add_argument(
        "--annotator-thinking",
        action="store_true",
        help="Enable Qwen3 thinking mode for the annotator.",
    )
    p1.add_argument(
        "--arms",
        nargs="+",
        default=["direct", "verbalized_sampling"],
        choices=list(VALID_PHASE1_ARMS),
    )
    p1.add_argument("--samples-per-prompt", type=int, default=8)
    p1.add_argument("--limit-prompts", type=int, default=None)
    p1.add_argument("--prompts-path", type=Path, default=None)
    p1.add_argument("--use-tfidf-fallback", action="store_true")
    p1.add_argument("--skip-sui-generis", action="store_true")
    p1.add_argument("--skip-guardrails", action="store_true")
    p1.add_argument("--max-tokens", type=int, default=2048)
    p1.add_argument("--out-dir", type=Path, required=True)

    # phase2
    p2 = sub.add_parser("phase2", help="Run Phase 2 fresh-context pruning & reject-all eval.")
    p2.add_argument("--base-url", default="http://minibox:8400/v1")
    p2.add_argument("--model", default="qwen3-14b")
    p2.add_argument("--normalizer-base-url", default=None)
    p2.add_argument("--normalizer-model", default=None)
    p2.add_argument("--thinking", action="store_true", help="Enable Qwen3 thinking mode.")
    p2.add_argument("--normalize-substance", action="store_true")
    p2.add_argument("--order-swap", action="store_true")
    p2.add_argument("--arm", default=None)
    p2.add_argument("--limit-batches", type=int, default=None)
    p2.add_argument("--batches-path", type=Path, default=None)
    p2.add_argument("--max-tokens", type=int, default=2048)
    p2.add_argument("--out-dir", type=Path, required=True)

    # prior-ablation
    pa = sub.add_parser(
        "prior-ablation",
        help="Run 4-form prior representation ablation with blind plot-enactment scoring.",
    )
    pa.add_argument("--base-url", default="http://minibox:8400/v1")
    pa.add_argument("--model", default="qwen3-14b")
    pa.add_argument("--annotator-base-url", default=None)
    pa.add_argument("--annotator-model", default=None)
    pa.add_argument("--embedding-base-url", default=None)
    pa.add_argument("--embedding-model", default="qwen3-embed-0.6b")
    pa.add_argument("--thinking", action="store_true")
    pa.add_argument("--annotator-thinking", action="store_true")
    pa.add_argument(
        "--forms",
        nargs="+",
        default=list(PRIOR_FORMS),
        choices=list(PRIOR_FORMS),
    )
    pa.add_argument("--samples-per-prompt", type=int, default=4)
    pa.add_argument("--priors-per-sample", type=int, default=2)
    pa.add_argument("--seed", type=int, default=42)
    pa.add_argument("--limit-prompts", type=int, default=None)
    pa.add_argument("--prompts-path", type=Path, default=None)
    pa.add_argument("--registry-path", type=Path, default=DEFAULT_REGISTRY_PATH)
    pa.add_argument("--tvtropes-desc-path", type=Path, default=DEFAULT_TVTROPES_DESC_PATH)
    pa.add_argument("--sources", nargs="+", default=None)
    pa.add_argument("--require-gloss", action="store_true")
    pa.add_argument("--use-tfidf-fallback", action="store_true")
    pa.add_argument("--skip-sui-generis", action="store_true")
    pa.add_argument("--skip-guardrails", action="store_true")
    pa.add_argument("--skip-enactment", action="store_true")
    pa.add_argument("--max-tokens", type=int, default=2048)
    pa.add_argument("--out-dir", type=Path, required=True)

    # stage-a
    sa = sub.add_parser(
        "stage-a",
        help="Run Goal 3 Stage A 2-model text bridge benchmark across 3 arms.",
    )
    sa.add_argument("--base-url", default="http://minibox:8400/v1")
    sa.add_argument("--model", default="qwen3-14b")
    sa.add_argument("--primer-base-url", default=None)
    sa.add_argument("--primer-model", default=None)
    sa.add_argument("--pruner-base-url", default=None)
    sa.add_argument("--pruner-model", default=None)
    sa.add_argument("--writer-base-url", default=None)
    sa.add_argument("--writer-model", default=None)
    sa.add_argument("--embedding-base-url", default=None)
    sa.add_argument("--embedding-model", default="qwen3-embed-0.6b")
    sa.add_argument(
        "--arms",
        nargs="+",
        default=list(STAGE_A_ARMS),
        choices=list(STAGE_A_ARMS),
    )
    sa.add_argument(
        "--prior-form",
        default="mechanism_gloss",
        choices=list(PRIOR_FORMS),
    )
    sa.add_argument("--k-candidates", type=int, default=4)
    sa.add_argument("--priors-per-candidate", type=int, default=2)
    sa.add_argument("--samples-per-prompt", type=int, default=2)
    sa.add_argument("--seed", type=int, default=42)
    sa.add_argument("--limit-prompts", type=int, default=None)
    sa.add_argument("--prompts-path", type=Path, default=None)
    sa.add_argument("--registry-path", type=Path, default=DEFAULT_REGISTRY_PATH)
    sa.add_argument("--tvtropes-desc-path", type=Path, default=DEFAULT_TVTROPES_DESC_PATH)
    sa.add_argument("--sources", nargs="+", default=None)
    sa.add_argument("--require-gloss", action="store_true")
    sa.add_argument("--use-tfidf-fallback", action="store_true")
    sa.add_argument("--craft-judge-base-url", default=DEFAULT_CRAFT_JUDGE_BASE_URL)
    sa.add_argument("--craft-judge-model", default=DEFAULT_CRAFT_JUDGE_MODEL)
    sa.add_argument("--craft-judge-temperature", type=float, default=DEFAULT_CRAFT_JUDGE_TEMPERATURE)
    sa.add_argument("--skip-craft-judge", action="store_true")
    sa.add_argument("--max-tokens", type=int, default=2048)
    sa.add_argument("--thinking-max-tokens", type=int, default=4096)
    sa.add_argument("--out-dir", type=Path, required=True)

    # race
    rc = sub.add_parser(
        "race",
        help="Run Matched-Token Ideation Race (VS-CoT, LLM Card Shake, JEPA Bundle Evo, base-model few-shot, JEPA base few-shot).",
    )
    rc.add_argument("--base-url", default="http://minibox:8400/v1")
    rc.add_argument("--model", default="qwen3-14b")
    rc.add_argument("--embedding-base-url", default=None)
    rc.add_argument("--embedding-model", default="qwen3-embed-0.6b")
    rc.add_argument("--pruner-base-url", default=None)
    rc.add_argument("--pruner-model", default=None)
    rc.add_argument("--annotator-base-url", default=None)
    rc.add_argument("--annotator-model", default=None)
    rc.add_argument("--thinking", action="store_true", help="Enable Qwen3 thinking mode for generator.")
    rc.add_argument(
        "--base-model",
        default=None,
        help="Pre-RLHF base model for base-model arms (base_model_fewshot, jepa_base_fewshot).",
    )
    rc.add_argument(
        "--base-model-url",
        default=None,
        help="OpenAI-compatible URL serving /completions for --base-model (default: --base-url).",
    )
    rc.add_argument(
        "--base-model-api-key-env",
        default="IDEATION_BASE_MODEL_API_KEY",
        help="Environment variable with the base-model API key; if it is unset, the generator's "
        "key is used only when both URLs share an origin.",
    )
    rc.add_argument("--base-model-temperature", type=float, default=0.9)
    rc.add_argument("--base-model-top-p", type=float, default=0.95)
    rc.add_argument("--base-model-top-k", type=int, default=40)
    rc.add_argument("--base-model-min-p", type=float, default=0.05)
    rc.add_argument(
        "--arms",
        nargs="+",
        default=list(DEFAULT_RACE_ARMS),
        choices=list(RACE_ARMS),
    )
    rc.add_argument(
        "--normalize-substance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Strip prose polish into substance cards before pruning (default: True).",
    )
    rc.add_argument("--limit-prompts", type=int, default=None)
    rc.add_argument("--prompts-path", type=Path, default=None)
    rc.add_argument("--samples-per-prompt", type=int, default=8)
    rc.add_argument(
        "--token-budget-per-prompt",
        type=int,
        default=None,
        help="Optional per-prompt generation token budget cap (enables matched_token_budget mode).",
    )
    rc.add_argument("--shake-rounds", type=int, default=2)
    rc.add_argument("--pruner-batch-size", type=int, default=4)
    rc.add_argument("--jepa-bundles", type=Path, default=None)
    rc.add_argument("--use-tfidf-fallback", action="store_true")
    rc.add_argument("--skip-sui-generis", action="store_true")
    rc.add_argument("--skip-guardrails", action="store_true")
    rc.add_argument("--max-tokens", type=int, default=2048)
    rc.add_argument("--out-dir", type=Path, required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate-benchmarks":
        prompts = load_phase1_prompts(args.phase1_path)
        batches = load_phase2_batches(args.phase2_path)
        summary = validate_benchmarks(prompts, batches)
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "phase1":
        prompts = load_phase1_prompts(args.prompts_path)
        if args.limit_prompts is not None:
            prompts = prompts[: args.limit_prompts]

        emb_model = None if args.use_tfidf_fallback else args.embedding_model
        gen_client = IdeationLLMClient(
            base_url=args.base_url,
            model=args.model,
            embedding_base_url=args.embedding_base_url or args.base_url,
            embedding_model=emb_model,
            thinking=args.thinking,
            max_tokens=args.max_tokens,
        )
        ann_client = gen_client
        if args.annotator_base_url or args.annotator_model or args.annotator_thinking != args.thinking:
            ann_client = IdeationLLMClient(
                base_url=args.annotator_base_url or args.base_url,
                model=args.annotator_model or args.model,
                thinking=args.annotator_thinking,
                max_tokens=args.max_tokens,
            )

        report = run_phase1_eval(
            prompts,
            generator_client=gen_client,
            annotator_client=ann_client,
            arms=args.arms,
            samples_per_prompt=args.samples_per_prompt,
            out_dir=args.out_dir,
            use_tfidf_fallback=args.use_tfidf_fallback,
            skip_sui_generis=args.skip_sui_generis,
            skip_guardrails=args.skip_guardrails,
        )
        json_path, md_path = write_phase1_report(report, args.out_dir)
        print(f"Wrote Phase 1 report: {json_path} and {md_path}")
        return 0

    if args.command == "phase2":
        batches = load_phase2_batches(args.batches_path)
        if args.limit_batches is not None:
            batches = batches[: args.limit_batches]

        pruner_client = IdeationLLMClient(
            base_url=args.base_url,
            model=args.model,
            thinking=args.thinking,
            max_tokens=args.max_tokens,
        )
        norm_client = pruner_client
        if args.normalizer_base_url or args.normalizer_model:
            norm_client = IdeationLLMClient(
                base_url=args.normalizer_base_url or args.base_url,
                model=args.normalizer_model or args.model,
                thinking=False,
                max_tokens=args.max_tokens,
            )

        report = run_phase2_eval(
            batches,
            pruner_client=pruner_client,
            normalizer_client=norm_client,
            out_dir=args.out_dir,
            normalize_substance=args.normalize_substance,
            order_swap=args.order_swap,
            arm=args.arm,
        )
        json_path, md_path = write_phase2_report(report, args.out_dir)
        print(f"Wrote Phase 2 report: {json_path} and {md_path}")
        return 0

    if args.command == "prior-ablation":
        prompts = load_phase1_prompts(args.prompts_path)
        if args.limit_prompts is not None:
            prompts = prompts[: args.limit_prompts]

        priors = load_eval_priors(
            args.registry_path,
            args.tvtropes_desc_path,
            sources=args.sources,
            require_gloss=args.require_gloss,
        )

        emb_model = None if args.use_tfidf_fallback else args.embedding_model
        gen_client = IdeationLLMClient(
            base_url=args.base_url,
            model=args.model,
            embedding_base_url=args.embedding_base_url or args.base_url,
            embedding_model=emb_model,
            thinking=args.thinking,
            max_tokens=args.max_tokens,
        )
        ann_client = gen_client
        if args.annotator_base_url or args.annotator_model or args.annotator_thinking != args.thinking:
            ann_client = IdeationLLMClient(
                base_url=args.annotator_base_url or args.base_url,
                model=args.annotator_model or args.model,
                thinking=args.annotator_thinking,
                max_tokens=args.max_tokens,
            )

        report = run_prior_ablation(
            prompts,
            priors,
            generator_client=gen_client,
            annotator_client=ann_client,
            forms=args.forms,
            samples_per_prompt=args.samples_per_prompt,
            priors_per_sample=args.priors_per_sample,
            seed=args.seed,
            out_dir=args.out_dir,
            use_tfidf_fallback=args.use_tfidf_fallback,
            skip_sui_generis=args.skip_sui_generis,
            skip_guardrails=args.skip_guardrails,
            skip_enactment=args.skip_enactment,
        )
        json_path, md_path = write_prior_ablation_report(report, args.out_dir)
        print(f"Wrote prior-ablation report: {json_path} and {md_path}")
        return 0

    if args.command == "stage-a":
        prompts = load_phase1_prompts(args.prompts_path)
        if args.limit_prompts is not None:
            prompts = prompts[: args.limit_prompts]

        priors = (
            load_eval_priors(
                args.registry_path,
                args.tvtropes_desc_path,
                sources=args.sources,
                require_gloss=args.require_gloss,
            )
            if "two_model_bridge" in args.arms
            else []
        )

        emb_model = None if args.use_tfidf_fallback else args.embedding_model
        writer_url = args.writer_base_url or args.base_url
        writer_model = args.writer_model or args.model

        direct_writer_client = IdeationLLMClient(
            base_url=writer_url,
            model=writer_model,
            embedding_base_url=args.embedding_base_url or args.base_url,
            embedding_model=emb_model,
            thinking=False,
            max_tokens=args.max_tokens,
        )
        thinking_writer_client = IdeationLLMClient(
            base_url=writer_url,
            model=writer_model,
            thinking=True,
            max_tokens=args.thinking_max_tokens,
        )
        primer_client = IdeationLLMClient(
            base_url=args.primer_base_url or args.base_url,
            model=args.primer_model or args.model,
            thinking=False,
            max_tokens=args.max_tokens,
        )
        pruner_client = IdeationLLMClient(
            base_url=args.pruner_base_url or args.base_url,
            model=args.pruner_model or args.model,
            thinking=False,
            max_tokens=args.max_tokens,
        )

        report = run_stage_a_bridge(
            prompts,
            priors,
            direct_writer_client=direct_writer_client,
            thinking_writer_client=thinking_writer_client,
            primer_client=primer_client,
            pruner_client=pruner_client,
            arms=args.arms,
            prior_form=args.prior_form,
            k_candidates=args.k_candidates,
            priors_per_candidate=args.priors_per_candidate,
            samples_per_prompt=args.samples_per_prompt,
            seed=args.seed,
            out_dir=args.out_dir,
            use_tfidf_fallback=args.use_tfidf_fallback,
            craft_judge_base_url=args.craft_judge_base_url,
            craft_judge_model=args.craft_judge_model,
            craft_judge_temperature=args.craft_judge_temperature,
            skip_craft_judge=args.skip_craft_judge,
        )
        json_path, md_path = write_stage_a_report(report, args.out_dir)
        print(f"Wrote Stage A bridge report: {json_path} and {md_path}")
        return 0

    if args.command == "race":
        needs_base = [arm for arm in args.arms if arm in BASE_MODEL_ARMS]
        if needs_base and not args.base_model:
            arm_desc = (
                f"Arm {needs_base[0]!r}"
                if len(needs_base) == 1
                else f"Arms {', '.join(repr(a) for a in needs_base)}"
            )
            parser.error(f"{arm_desc} requires --base-model")
        prompts = load_phase1_prompts(args.prompts_path)
        if args.limit_prompts is not None:
            prompts = prompts[: args.limit_prompts]

        emb_model = None if args.use_tfidf_fallback else args.embedding_model
        gen_client = IdeationLLMClient(
            base_url=args.base_url,
            model=args.model,
            embedding_base_url=args.embedding_base_url or args.base_url,
            embedding_model=emb_model,
            thinking=args.thinking,
            max_tokens=args.max_tokens,
        )
        pruner_url = args.pruner_base_url or args.base_url
        pruner_model = args.pruner_model or args.model
        if args.pruner_base_url or args.pruner_model or args.thinking:
            pruner_client = IdeationLLMClient(
                base_url=pruner_url,
                model=pruner_model,
                thinking=False,
                max_tokens=args.max_tokens,
            )
        else:
            pruner_client = gen_client

        ann_client = pruner_client
        if args.annotator_base_url or args.annotator_model:
            ann_client = IdeationLLMClient(
                base_url=args.annotator_base_url or pruner_url,
                model=args.annotator_model or pruner_model,
                thinking=False,
                max_tokens=args.max_tokens,
            )

        base_model_client = None
        if needs_base:
            base_model_url = args.base_model_url or args.base_url
            base_model_key = os.environ.get(args.base_model_api_key_env)
            if not base_model_key and same_origin(base_model_url, args.base_url):
                base_model_key = gen_client.api_key
            base_model_client = IdeationLLMClient(
                base_url=base_model_url,
                model=args.base_model,
                api_key=base_model_key,
                api_key_env=args.base_model_api_key_env,
                temperature=args.base_model_temperature,
                top_p=args.base_model_top_p,
                top_k=args.base_model_top_k,
                min_p=args.base_model_min_p,
                max_tokens=args.max_tokens,
            )

        try:
            report = run_ideation_race(
                prompts,
                generator_client=gen_client,
                pruner_client=pruner_client,
                normalizer_client=pruner_client,
                annotator_client=ann_client,
                base_model_client=base_model_client,
                arms=args.arms,
                samples_per_prompt=args.samples_per_prompt,
                shake_rounds=args.shake_rounds,
                pruner_batch_size=args.pruner_batch_size,
                token_budget_per_prompt=args.token_budget_per_prompt,
                normalize_substance=args.normalize_substance,
                jepa_bundles_path=args.jepa_bundles,
                out_dir=args.out_dir,
                use_tfidf_fallback=args.use_tfidf_fallback,
                skip_sui_generis=args.skip_sui_generis,
                skip_guardrails=args.skip_guardrails,
            )
        except BundleError as exc:
            parser.error(str(exc))
        json_path, md_path = write_race_report(report, args.out_dir)
        print(f"Wrote ideation race report: {json_path} and {md_path}")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
