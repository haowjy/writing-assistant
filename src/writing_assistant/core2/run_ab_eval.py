import argparse
import hashlib
import logging
from pathlib import Path

from .ab_report import write_report
from .beat_dataset import (
    _DATA,
    format_beat_to_prose_prompt,
    plan_test_beats,
    planner_args,
)
from .constraints import evaluate_prompt_constraints, measure_neat_button_endings
from .jsonl_io import open_jsonl, read_jsonl
from .nli_anchor import NLIAnchorScorer
from .train_base_renderer import BASE_MODEL, load_base

_LOG = logging.getLogger(__name__)
_PROMPTS = Path(__file__).parents[1] / "evals/prompts_v2/prose.jsonl"
_CONTROL = _DATA / "writer-rl-thinking-v3.1/run_v1/ood_eval_step_0060/step_0060_rollouts.jsonl"
_K = 6
_STOP = "\n[BEAT SHEET]"
CHECKS = ("pov", "tense", "dialogue_density")


def render_candidates(plans, path, adapter, base_model=BASE_MODEL):
    import torch
    from peft import PeftModel
    from transformers import GenerationConfig

    digest = hashlib.sha256()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        with (adapter / name).open("rb") as f:
            while chunk := f.read(1024**2):
                digest.update(chunk)
    jobs = [
        {
            "prompt_id": p["prompt_id"],
            "beat_sheet": p["beat_sheet"],
            "sample_idx": i,
            "base_model": base_model,
            "adapter_sha256": digest.hexdigest(),
        }
        for p in plans
        for i in range(_K)
    ]
    with open_jsonl(path) as (saved, append):
        if len(saved) > len(jobs) or any(
            any(row[k] != v for k, v in job.items()) for row, job in zip(saved, jobs)
        ):
            raise ValueError("Candidates belong to different plans or model")
        if len(saved) == len(jobs):
            return
        tokenizer, base = load_base(base_model)
        model = PeftModel.from_pretrained(base, adapter).eval()
        sampling = GenerationConfig(
            do_sample=True,
            temperature=0.85,
            top_p=0.95,
            top_k=0,
            max_new_tokens=1536,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            stop_strings=[_STOP],
        )
        with torch.inference_mode():
            idx = len(saved)
            while idx < len(jobs):
                pid = jobs[idx]["prompt_id"]
                group = [jobs[idx]]
                while idx + len(group) < len(jobs) and jobs[idx + len(group)]["prompt_id"] == pid:
                    group.append(jobs[idx + len(group)])
                torch.manual_seed(42 + idx)
                inputs = tokenizer(
                    format_beat_to_prose_prompt(group[0]["beat_sheet"]),
                    add_special_tokens=False,
                    return_tensors="pt",
                ).to(model.device)
                outputs = model.generate(
                    **inputs,
                    generation_config=sampling,
                    tokenizer=tokenizer,
                    num_return_sequences=len(group),
                )
                prompt_len = inputs.input_ids.shape[1]
                for job, seq in zip(group, outputs):
                    completion = seq[prompt_len:]
                    if tokenizer.eos_token_id is not None:
                        eos_pos = (completion == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                        if len(eos_pos):
                            completion = completion[: int(eos_pos[0]) + 1]
                    prose = tokenizer.decode(completion, skip_special_tokens=True).partition(_STOP)[0]
                    append(dict(job, prose=prose.strip(), generated_tokens=len(completion)))
                    _LOG.info("Rendered %s sample %d", job["prompt_id"], job["sample_idx"])
                idx += len(group)


def _diagnose(plan, row, scorer):
    prose = row["prose"]
    checks = evaluate_prompt_constraints(prose, prompt=plan["prompt"], **{k: plan[k] for k in CHECKS})
    return {
        "prose": prose,
        "sample_idx": row["sample_idx"],
        "constraints": checks,
        "buttons": measure_neat_button_endings(prose),
        "words": len(prose.split()),
        "nli": scorer.score(plan["beat_sheet"]["beats"], prose),
    }


def select_candidate(candidates):
    def rank(candidate):
        checks = candidate["constraints"]
        count = sum(checks[key]["ok"] for key in CHECKS)
        return (checks["passed"], count, checks["layer0"]["passed"], candidate["nli"]["mean_recall"])

    return max(candidates, key=rank)


def select_and_score(plans, candidates, control, out_dir, scorer):
    controls = {r["prompt_id"]: r for r in control}
    if (
        len(controls) != len(control)
        or len(plans) != len(controls)
        or set(controls) != {p["prompt_id"] for p in plans}
        or len(candidates) != len(plans) * _K
    ):
        raise ValueError("Need one control and six candidates per prompt")
    with open_jsonl(out_dir / "base_renderer_rollouts.jsonl") as (rows, append):
        for i, plan in enumerate(plans):
            pid = plan["prompt_id"]
            baseline = controls[pid]
            group = candidates[i * _K : (i + 1) * _K]
            plan = dict(
                plan,
                planner_model=plan["model"],
                model=candidates[0]["base_model"],
                adapter_sha256=candidates[0]["adapter_sha256"],
            )
            if baseline["prompt"] != plan["prompt"] or any(
                c["prompt_id"] != pid
                or c["beat_sheet"] != plan["beat_sheet"]
                or c["sample_idx"] != j
                or c["adapter_sha256"] != plan["adapter_sha256"]
                or c["base_model"] != plan["model"]
                for j, c in enumerate(group)
            ):
                raise ValueError(f"Mismatched inputs for {pid}")
            if i < len(rows):
                saved = rows[i]
                if (
                    any(saved[k] != v for k, v in plan.items())
                    or saved["sample_idx"] != baseline["sample_idx"]
                    or saved["control"]["prose"] != baseline["prose"]
                    or [c["prose"] for c in saved["candidates"]] != [c["prose"] for c in group]
                ):
                    raise ValueError(f"Scores belong to different run: {pid}")
                continue
            diagnostics = [_diagnose(plan, c, scorer) for c in group]
            selected = select_candidate(diagnostics)
            row = dict(
                plan,
                **selected,
                selected_idx=selected["sample_idx"],
                candidates=diagnostics,
                control=_diagnose(plan, baseline, scorer),
            )
            # Pairing uses the rollout index, not the winning draw within the group.
            row["sample_idx"] = baseline["sample_idx"]
            append(row)
            rows.append(row)
            _LOG.info("Selected %s candidate %d", pid, row["selected_idx"])
    if len(rows) != len(plans):
        raise ValueError("Unexpected extra rollouts")
    write_report(rows, out_dir)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    planner_args(parser)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--control", type=Path, default=_CONTROL)
    parser.add_argument("--stage", choices=("plan", "render", "score", "all"), default="all")
    parser.add_argument("--device", default="cuda", help="NLI device")
    args = parser.parse_args()
    if args.stage in ("all", "render") and not args.adapter:
        parser.error("--adapter is required for rendering")
    prompts = list(read_jsonl(_PROMPTS))
    if len({p["prompt_id"] for p in prompts}) != 48 or len(prompts) != 48:
        raise ValueError("Expected 48 unique test prompts")
    beats = args.out_dir / "test_beats.jsonl"
    candidates = args.out_dir / "candidates.jsonl"
    if args.stage in ("all", "plan"):
        plans = plan_test_beats(
            prompts, beats, base_url=args.base_url, model=args.model, max_workers=args.max_workers
        )
    else:
        plans = list(read_jsonl(beats))
        if len(plans) != len(prompts) or any(
            any(plan[k] != v for k, v in p.items()) for p, plan in zip(prompts, plans)
        ):
            raise ValueError("Run --stage plan first")
    if args.stage in ("all", "render"):
        render_candidates(plans, candidates, args.adapter, args.base_model)
    if args.stage in ("all", "score"):
        select_and_score(
            plans,
            list(read_jsonl(candidates)),
            list(read_jsonl(args.control)),
            args.out_dir,
            NLIAnchorScorer(device=args.device),
        )


if __name__ == "__main__":
    main()
