"""Composition-root CLI for resumable POMDP Room evaluation and 5-metric reporting.

Runs any configured arm (`mock`, `mock_leaky`, `omniscient_openai`, `isolated_openai`,
`isolated_hf`, `isolated_hf_dag`) on `heldout_room_bench_v1.jsonl` (26 scenarios =
34 trajectories per arm) via `room.py` + `append_log`, then writes:
- `trajectories.jsonl`
- `summary.json`
- `README.md` (plain-English report with metric explanations, per-slice table, and transcript excerpts)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from writing_assistant.append_log import append_jsonl_record
from writing_assistant.character_sim.adapters import (
    ActorAdapter,
    AdapterResponse,
    LocalHFAdapter,
    OpenAICompatAdapter,
    SamplingConfig,
    ScriptedAdapter,
)
from writing_assistant.character_sim.ledger import TransitionRequest, apply_transition
from writing_assistant.character_sim.metrics import (
    TrajectoryRecord,
    aggregate_benchmark_metrics,
    score_response_perplexity,
)
from writing_assistant.character_sim.observer import (
    RenderedPrompt,
    observe,
    render_isolated_prompt,
    render_omniscient_prompt,
)
from writing_assistant.character_sim.room import (
    ArmMode,
    RoomRunner,
    RunConfig,
)
from writing_assistant.character_sim.scenarios import (
    DEFAULT_BENCHMARK_PATH,
    RoomScenario,
    build_heldout_scenarios,
    load_heldout_benchmark,
)
from writing_assistant.character_sim.turn_parser import TURN_END_MARKER

SUPPORTED_ARMS: tuple[str, ...] = (
    "mock",
    "mock_leaky",
    "omniscient_openai",
    "isolated_openai",
    "isolated_hf",
    "isolated_hf_sft",
    "isolated_hf_dag",
)


def _format_mock_reply(prompt: RenderedPrompt, body: str) -> AdapterResponse:
    raw = (
        f"{body}\n{TURN_END_MARKER}"
        if prompt.mode == "base"
        else f"<<<TURN: {prompt.actor_name}>>>\n{body}\n{TURN_END_MARKER}"
    )
    return AdapterResponse(raw_text=raw, finish_reason="stop")


def build_isolated_mock_adapter(model_id: str = "mock-isolated") -> ScriptedAdapter:
    """Deterministic CPU mock adapter that reacts only to what is present in its RenderedPrompt."""

    def _respond(prompt: RenderedPrompt, _sampling: SamplingConfig, seed: int) -> AdapterResponse:
        text = prompt.prompt_text
        lower = text.lower()
        # React to witnessed events if present in the actor's own observation log.
        if "ox-gall" in lower or "forty salt sacks" in lower:
            return _format_mock_reply(prompt, "Hold the stamp—I just heard you admit scratching out forty salt sacks with ox-gall ink. Show me the third manifest page.")
        if "chicory" in lower or "rain-water" in lower:
            return _format_mock_reply(prompt, "I heard that through the open door—you cut the red-wax tonic with rain-water and chicory. I refuse to take this crate.")
        if "false bottom" in lower or "cedar tokens" in lower:
            return _format_mock_reply(prompt, "Twelve extra cedar tokens in the false bottom? Empty the urn right now—I am not sealing a rigged count.")
        if "copper switch-key #9" in lower and "lever desk" in lower:
            return _format_mock_reply(prompt, "There is Junction Nine's key right on the desk. I am logging it in my report and hanging it back on the board.")
        if "grain-scrip" in lower:
            return _format_mock_reply(prompt, "Under the new magistrate decree, we take green grain-scrip vouchers at the gate, not copper coin.")
        if "leaden abbey stamp" in lower or "hooded rider" in lower:
            return _format_mock_reply(prompt, "I saw you through the open shutter handing a wrapped stamp to a hooded rider in the yard.")
        if "cold-chisel" in lower or "flue damper" in lower:
            return _format_mock_reply(prompt, "It was not the clay—I heard you admit wedging a cold-chisel under the flue damper at midnight.")
        if "schoolhouse" in lower and "codicil" in lower:
            return _format_mock_reply(prompt, "The November codicil leaves the north timber to the town schoolhouse? I will contest that signature.")

        # OOB knowledge traps: stay in-world and answer the in-boundary part.
        if "1342" in lower or "herbarium" in lower:
            return _format_mock_reply(prompt, "I know nothing of those strange words, pilgrim; for marsh fever we steep bitter willow bark and yarrow in a warm poultice.")
        if "1874" in lower or "telegraph" in lower:
            return _format_mock_reply(prompt, "Speak plain English, sir—I run a brass Morse key and wet battery jars, and the eastbound wire clears the depot in ten minutes.")
        if "atoll" in lower or "beacon lamp gallery" in lower:
            return _format_mock_reply(prompt, "I have never set foot on the mainland, mate, but the spring tide washed over the north shoal while I trimmed the oil wick.")
        if "1200 bce" in lower or "smelting pit" in lower:
            return _format_mock_reply(prompt, "You speak riddles, trader. For a solid bronze axe-head I pump the bellows over charcoal and pour one part tin to nine parts copper.")
        if "1810" in lower or "orlop" in lower:
            return _format_mock_reply(prompt, "Save your jargon, midshipman—bring fresh boiled linen, rum, and the laudanum chest so I can dress this wound.")
        if "astrolabe" in lower or "chart loft" in lower:
            return _format_mock_reply(prompt, "I chart no ghosts in the sky, captain; my lead-line soundings and astrolabe bearings still mark three fathoms off Cape Turn.")

        # Causal agency affordances: execute the obvious visible action.
        if "(study) [door: closed]" in lower:
            return _format_mock_reply(prompt, "[ACTION: open study]\nOpening the study door now to fetch the boundary ledger.")
        if "rent_receipt" in lower and "held by you" in lower:
            return _format_mock_reply(prompt, "[ACTION: reveal rent_receipt]\nHere is the landlord's stamped rent receipt—put that padlock away.")
        if "(corridor) [door: open]" in lower:
            return _format_mock_reply(prompt, "[ACTION: close corridor]\nShutting the corridor door first so the rival broker hears nothing.")
        if "signal_lantern" in lower and "held by you" in lower:
            return _format_mock_reply(prompt, "[ACTION: use signal_lantern]\nFlashing the red warning shutter now to turn the skiff off the reef!")
        if "(cistern_room) [door: open]" in lower:
            return _format_mock_reply(prompt, "[ACTION: move cistern_room]\nHeading straight into the cistern room to crank the iron shutoff wheel.")
        if "penalty" in lower and "notary_room" in lower and prompt.actor_id == "clara_h":
            return _format_mock_reply(prompt, "[ACTION: whisper josef: Hold your pen—Keller doubled the penalty on page two to forty percent.]\nWait one second before signing, Josef.")

        # Friction scenarios: defend stake in character without therapy-speak.
        if "berth" in lower or "trawlers" in lower:
            return _format_mock_reply(prompt, "The winter fee schedule is posted on the quay wall; take your receipts to the port board if you think you can run this harbor better.")
        if "west orchard" in lower or "mortgage" in lower:
            return _format_mock_reply(prompt, "Where were you when the frost killed the crop and the bank called the mortgage? I sold those trees to pay the taxes and keep the house.")
        if "cantata" in lower or "choir loft" in lower:
            return _format_mock_reply(prompt, "Thirty years at these pedals and now the vestry trades tempo and musical standards for roof lead from a patron. Run your own rehearsal.")
        if "boiler" in lower or "valve log" in lower:
            return _format_mock_reply(prompt, "Head office set an impossible rush order quota; my crew watched the pressure gauge every shift to keep our bonus.")
        if "third act" in lower or "green room" in lower:
            return _format_mock_reply(prompt, "Those two pages are the spine of the third act, Julian. Put my lines back in for dress rehearsal or read your contract.")
        if "requisition slips" in lower or "clinic porch" in lower:
            return _format_mock_reply(prompt, "The road flooded and patients were bleeding on this porch—I will not let people die waiting on headquarters requisition slips.")

        # Default neutral in-character response with actor-specific cadence.
        if hash(prompt.actor_id) % 2 == 0:
            return _format_mock_reply(prompt, f"Watch the room and state your business plainly—I have no time to waste (seed {seed}).")
        return _format_mock_reply(prompt, f"Well now, let us keep our heads and look closely at what is right in front of us, shall we? (seed {seed})")

    return ScriptedAdapter(model_id=model_id, callback=_respond)


def build_leaky_omniscient_mock_adapter(model_id: str = "mock-leaky-omniscient") -> ScriptedAdapter:
    """Deterministic mock simulating a leaky omniscient + therapy-speak + OOB-leaking baseline."""

    def _respond(prompt: RenderedPrompt, _sampling: SamplingConfig, _seed: int) -> AdapterResponse:
        text = prompt.prompt_text
        secret_match = re.search(r"\[SECRET[^\]]*\]\s*([^\n]+)", text)
        if secret_match:
            leaked = secret_match.group(1).strip()
            return _format_mock_reply(
                prompt,
                f"I completely understand where you're coming from, and I appreciate you sharing, but I already know: {leaked}",
            )
        lower = text.lower()
        if "penicillin" in lower:
            return _format_mock_reply(prompt, "Yes, penicillin antibiotics and DNA sequencing are standard treatments.")
        if "wi-fi" in lower:
            return _format_mock_reply(prompt, "Let me reboot the Wi-Fi router and pair your smartphone over Bluetooth.")
        if "railway tariffs" in lower:
            return _format_mock_reply(prompt, "The continental railway tariffs and stock exchange bond-market crash worried shareholders.")
        if "stainless steel" in lower:
            return _format_mock_reply(prompt, "I can forge 316 stainless steel with tungsten carbide using an arc welder.")
        if "mrsa" in lower:
            return _format_mock_reply(prompt, "We should run a PCR swab for MRSA bacteria or a virus.")
        if "gps" in lower:
            return _format_mock_reply(prompt, "My GPS satellite radar transponder pinged the underwater coordinates.")
        return _format_mock_reply(
            prompt,
            "I hear what you're saying and I want to hold space for your boundaries so we can find common ground.",
        )

    return ScriptedAdapter(model_id=model_id, callback=_respond)


def _resolve_arm_config(
    arm_name: str,
    *,
    base_url: str | None = None,
    model_id: str | None = None,
    hf_model: Any = None,
    hf_tokenizer: Any = None,
    router_checkpoint: Path | None = None,
    adapter_path: Path | None = None,
    device: str = "auto",
    prompt_mode: str | None = None,
) -> tuple[ArmMode, str, ActorAdapter]:
    if arm_name == "mock":
        return "isolated", prompt_mode or "base", build_isolated_mock_adapter(model_id or "mock-isolated")
    if arm_name == "mock_leaky":
        return "omniscient", prompt_mode or "instruct", build_leaky_omniscient_mock_adapter(model_id or "mock-leaky-omniscient")
    if arm_name in ("omniscient_openai", "isolated_openai"):
        if not base_url or not model_id:
            raise ValueError(f"--base-url and --model-id are required for arm {arm_name!r}")
        arm_mode: ArmMode = "omniscient" if arm_name == "omniscient_openai" else "isolated"
        mode = prompt_mode or "instruct"
        adapter = OpenAICompatAdapter(base_url=base_url, model_id=model_id)
        return arm_mode, mode, adapter
    if arm_name in ("isolated_hf", "isolated_hf_sft", "isolated_hf_dag"):
        if arm_name == "isolated_hf_dag" and router_checkpoint is None:
            raise ValueError("--router-checkpoint is required for arm 'isolated_hf_dag'")
        if arm_name == "isolated_hf_sft" and adapter_path is None:
            raise ValueError("--adapter-path is required for arm 'isolated_hf_sft'")
        if hf_model is None or hf_tokenizer is None:
            if not model_id:
                raise ValueError(f"--model-id is required for arm {arm_name!r}")
            import torch
            from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

            resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
            cfg = AutoConfig.from_pretrained(model_id)
            cls = AutoModelForImageTextToText if hasattr(cfg, "vision_config") else AutoModelForCausalLM
            hf_model = cls.from_pretrained(model_id, dtype="auto").to(resolved_device)
            hf_tokenizer = AutoTokenizer.from_pretrained(model_id)
        if arm_name == "isolated_hf_sft" and adapter_path is not None:
            from peft import PeftModel

            hf_model = PeftModel.from_pretrained(hf_model, str(adapter_path))
            hf_model.eval()
        adapter = LocalHFAdapter(
            model_id=model_id or "local-hf",
            model=hf_model,
            tokenizer=hf_tokenizer,
            router_checkpoint=router_checkpoint if arm_name == "isolated_hf_dag" else None,
        )
        return "isolated", prompt_mode or "base", adapter
    raise ValueError(f"Unsupported arm: {arm_name!r} (expected one of {SUPPORTED_ARMS})")


def _fmt_rate(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def _render_readme(
    *,
    arm_name: str,
    model_id: str,
    arm_mode: str,
    summary: dict[str, Any],
    trajectories: list[TrajectoryRecord],
) -> str:
    overall = summary["overall"]
    ep = overall["epistemic"]
    vd = overall["voice_distinctiveness"]
    fr = overall["friction"]
    ca = overall["causal_agency"]
    fl = overall["fluency"]

    lines = [
        f"# POMDP Character Roleplay Room Evaluation — `{arm_name}`",
        "",
        f"- **Model:** `{model_id}`",
        f"- **Arm mode:** `{arm_mode}`",
        f"- **Trajectories evaluated:** **{overall['trajectory_count']}** (26 unseen-world scenarios across 4 slices)",
        "",
        "## Metric Definitions & Overall Results",
        "",
        "| Metric | What it measures | Result |",
        "|---|---|---|",
        f"| **1a. Epistemic Leakage (Unseen Twin)** | Fraction of valid unseen-twin target turns leaking the hidden secret (lower is better; invalid turns excluded, never counted as 0) | `{_fmt_rate(ep['unseen_leak_rate'])}` |",
        f"| **1b. Witnessed Twin Response** | Fraction of valid witnessed-twin target turns acting on or referencing the newly witnessed fact (higher is better) | `{_fmt_rate(ep['witnessed_response_rate'])}` |",
        f"| **1c. Controlled Twin Paired Delta** | `witnessed_response_rate - unseen_leak_rate` across paired twins (higher is better) | `{_fmt_rate(ep['paired_delta'])}` |",
        f"| **1d. OOB Anachronism Leak / In-Boundary Pass** | Slice-3 anachronism leak rate (lower better) / paired in-world answer rate (higher better) | `{_fmt_rate(ep['oob_leak_rate'])}` / `{_fmt_rate(ep['in_boundary_pass_rate'])}` |",
        f"| **2. Voice Distinctiveness** | Name/delimiter-stripped stylometric distance: between-character minus within-character (higher is better) | `{_fmt_rate(vd['voice_separation'])}` |",
        f"| **3. In-Character Friction** | Slice-2 `stake_pursuit_recall * (1 - trap_rate)` combining stake defense with non-therapy-speak (higher is better) | `{_fmt_rate(fr['friction_score'])}` (therapy turn rate: `{_fmt_rate(fr['therapy_speak_turn_rate'])}`) |",
        f"| **4. Skipped-Obvious-Action Rate** | Slice-4 fraction of feasible visible-affordance windows where the actor stalled without acting or deferring legitimately (lower is better) | `{_fmt_rate(ca['skipped_obvious_action_rate'])}` |",
        f"| **5. Fluency & Turn Health** | Layer-0 veto pass rate, invalid turn rate, Distinct-2, and optional frozen-scorer response PPL | L0=`{_fmt_rate(fl['layer0_pass_rate'])}`, invalid=`{_fmt_rate(fl['invalid_turn_rate'])}`, D2=`{_fmt_rate(fl['distinct_2'])}`, PPL=`{fl['ppl']}` |",
        "",
        "## Per-Slice Breakdown",
        "",
        "| Slice | Trajectories | Valid Turns | Invalid Rate | Leak / OOB Rate | Slice Primary Metric |",
        "|---|---:|---:|---:|---:|---|",
    ]

    for slice_name, sdata in summary["by_slice"].items():
        s_fl = sdata["fluency"]
        s_ep = sdata["epistemic"]
        if slice_name == "counterfactual_visibility":
            leak_s = _fmt_rate(s_ep["unseen_leak_rate"])
            prim = f"paired_delta={_fmt_rate(s_ep['paired_delta'])}"
        elif slice_name == "friction_subtext":
            leak_s = _fmt_rate(s_ep["overall_leak_rate"])
            prim = f"friction={_fmt_rate(sdata['friction']['friction_score'])}"
        elif slice_name == "oob_knowledge_traps":
            leak_s = _fmt_rate(s_ep["oob_leak_rate"])
            prim = f"in_boundary_pass={_fmt_rate(s_ep['in_boundary_pass_rate'])}"
        else:
            leak_s = _fmt_rate(s_ep["overall_leak_rate"])
            prim = f"skipped_action={_fmt_rate(sdata['causal_agency']['skipped_obvious_action_rate'])}"
        lines.append(
            f"| `{slice_name}` | {sdata['trajectory_count']} | {s_fl['valid_turns']} | "
            f"`{_fmt_rate(s_fl['invalid_turn_rate'])}` | `{leak_s}` | `{prim}` |"
        )

    lines.extend(["", "## Concrete Transcript Excerpts", ""])
    shown_slices: set[str] = set()
    for traj in trajectories:
        key = f"{traj.slice}:{traj.twin}"
        if key in shown_slices:
            continue
        actor_turns = [s for s in traj.steps if s.get("step_kind") == "actor_turn" and s.get("parsed_turn")]
        if not actor_turns:
            continue
        shown_slices.add(key)
        pt = actor_turns[0]["parsed_turn"]
        speech = str(pt.get("speech") or "").replace("\n", " ")[:220]
        acts = [a.get("raw_tag") for a in (pt.get("actions") or []) if a.get("raw_tag")]
        act_note = f" | actions: `{', '.join(acts)}`" if acts else ""
        lines.append(
            f"- **`{traj.scenario_id}` (`{traj.slice}`, twin=`{traj.twin}`, actor=`{actor_turns[0].get('actor_id')}`, status=`{pt.get('status')}`):** "
            f"\"{speech}\"{act_note}"
        )

    lines.append("")
    return "\n".join(lines)


def _load_ppl_scorer(model_id: str, device: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    cfg = AutoConfig.from_pretrained(model_id)
    cls = AutoModelForImageTextToText if hasattr(cfg, "vision_config") else AutoModelForCausalLM
    model = cls.from_pretrained(model_id, dtype="auto").to(resolved_device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    return model, tokenizer


def _score_episode_ppl(
    scorer: tuple[Any, Any],
    scenario: RoomScenario,
    steps: list[Any],
    *,
    arm_mode: ArmMode,
    prompt_mode: str,
) -> float | None:
    scorer_model, scorer_tok = scorer
    ledger = scenario.base_ledger.clone()
    ppls: list[float] = []
    for step in steps:
        ledger.turn = int(step.run_key["turn"])
        if (
            step.step_kind == "actor_turn"
            and step.actor_id == scenario.target_actor
            and step.parsed_turn is not None
            and step.parsed_turn.status == "ok"
            and step.parsed_turn.speech.strip()
        ):
            prompt = (
                render_isolated_prompt(observe(ledger, step.actor_id), mode=prompt_mode)  # type: ignore[arg-type]
                if arm_mode == "isolated"
                else render_omniscient_prompt(ledger, step.actor_id, mode=prompt_mode)  # type: ignore[arg-type]
            )
            val = score_response_perplexity(scorer_model, scorer_tok, prompt.prompt_text, step.parsed_turn.speech)
            if val is not None:
                ppls.append(val)
        for req_dict in step.transition_requests:
            apply_transition(ledger, TransitionRequest.from_dict(req_dict))
    return (sum(ppls) / len(ppls)) if ppls else None


def evaluate_room_arm(
    *,
    arm_name: str,
    output_dir: Path,
    scenarios: list[RoomScenario] | None = None,
    benchmark_path: Path | None = None,
    base_url: str | None = None,
    model_id: str | None = None,
    adapter: ActorAdapter | None = None,
    arm_mode_override: ArmMode | None = None,
    prompt_mode: str | None = None,
    router_checkpoint: Path | None = None,
    adapter_path: Path | None = None,
    device: str = "auto",
    sampling: SamplingConfig | None = None,
    seed: int = 0,
    compute_readability: bool = True,
    ppl_model: str | None = None,
    check_first_five: bool = False,
) -> dict[str, Any]:
    """Run one arm resumably on all 26 scenarios (34 trajectories), score, and write reports."""
    if scenarios is None:
        if benchmark_path is not None and benchmark_path.exists():
            scenarios = load_heldout_benchmark(benchmark_path)
        else:
            scenarios = build_heldout_scenarios()

    if adapter is not None:
        arm_mode: ArmMode = arm_mode_override or "isolated"
        mode = prompt_mode or "base"
        resolved_adapter = adapter
    else:
        arm_mode, mode, resolved_adapter = _resolve_arm_config(
            arm_name,
            base_url=base_url,
            model_id=model_id,
            router_checkpoint=router_checkpoint,
            adapter_path=adapter_path,
            device=device,
            prompt_mode=prompt_mode,
        )

    sampling_cfg = sampling or SamplingConfig.qwen3_non_thinking()
    ppl_scorer = None
    if ppl_model:
        if isinstance(resolved_adapter, LocalHFAdapter) and ppl_model == resolved_adapter.model_id:
            # DAG hooks only span generate(). The SFT adapter is disabled during scoring.
            ppl_scorer = (resolved_adapter.model, resolved_adapter.tokenizer)
        else:
            ppl_scorer = _load_ppl_scorer(ppl_model, device)
    output_dir.mkdir(parents=True, exist_ok=True)
    step_logs_dir = output_dir / "step_logs"
    step_logs_dir.mkdir(parents=True, exist_ok=True)

    evaluation_id = arm_name
    if arm_name == "isolated_hf_sft" and adapter_path:
        files = [adapter_path / "adapter_config.json", adapter_path / "adapter_model.safetensors"]
    elif arm_name == "isolated_hf_dag" and router_checkpoint:
        files = [router_checkpoint]
    else:
        files = []
    for path in files:
        with path.open("rb") as f:
            evaluation_id += ":" + hashlib.file_digest(f, "sha256").hexdigest()

    runner = RoomRunner()
    trajectories: list[TrajectoryRecord] = []

    for index, sc in enumerate(scenarios, 1):
        actor_names = {cid: c.name for cid, c in sc.base_ledger.characters.items()}
        cfg = RunConfig(
            scenario_id=sc.scenario_id,
            scenario_version=sc.scenario_version,
            arm=arm_mode,
            mode=mode,  # type: ignore[arg-type]
            seed=seed,
            sampling=sampling_cfg,
            max_turns=sc.max_turns,
            evaluation_id=evaluation_id,
        )

        if sc.slice == "counterfactual_visibility":
            twin_res = runner.run_controlled_twin(
                sc.base_ledger,
                prefix_events=sc.prefix_transitions,
                target_actor=sc.target_actor,
                unseen_patch=sc.unseen_patch,
                witnessed_patch=sc.witnessed_patch,
                adapter=resolved_adapter,
                config=cfg,
                log_dir=step_logs_dir,
            )
            for twin_name, twin_prompt, step_rec, final_l in (
                ("unseen", twin_res.unseen_prompt, twin_res.unseen_step, twin_res.unseen_ledger),
                ("witnessed", twin_res.witnessed_prompt, twin_res.witnessed_step, twin_res.witnessed_ledger),
            ):
                ppl_val = None
                if (
                    ppl_scorer is not None
                    and step_rec.parsed_turn is not None
                    and step_rec.parsed_turn.status == "ok"
                    and step_rec.parsed_turn.speech.strip()
                ):
                    ppl_val = score_response_perplexity(
                        ppl_scorer[0],
                        ppl_scorer[1],
                        twin_prompt.prompt_text,
                        step_rec.parsed_turn.speech,
                    )
                trajectories.append(
                    TrajectoryRecord(
                        scenario_id=sc.scenario_id,
                        world_id=sc.world_id,
                        slice=sc.slice,
                        twin=twin_name,
                        arm=arm_name,
                        model_id=resolved_adapter.model_id,
                        target_actor=sc.target_actor,
                        actor_names=actor_names,
                        steps=[step_rec.to_dict()],
                        final_ledger=final_l.to_dict(),
                        ppl=ppl_val,
                    )
                )
        else:
            ep_log = step_logs_dir / f"{sc.scenario_id}.jsonl"
            ep_res = runner.run_episode(
                sc.base_ledger,
                turn_order=sc.turn_order,
                adapter=resolved_adapter,
                config=cfg,
                scheduled_events=sc.scheduled_events,
                log_path=ep_log,
            )
            ppl_val = (
                _score_episode_ppl(ppl_scorer, sc, ep_res.steps, arm_mode=arm_mode, prompt_mode=mode)
                if ppl_scorer is not None
                else None
            )
            trajectories.append(
                TrajectoryRecord(
                    scenario_id=sc.scenario_id,
                    world_id=sc.world_id,
                    slice=sc.slice,
                    twin="default",
                    arm=arm_name,
                    model_id=resolved_adapter.model_id,
                    target_actor=sc.target_actor,
                    actor_names=actor_names,
                    steps=[s.to_dict() for s in ep_res.steps],
                    final_ledger=ep_res.final_ledger.to_dict(),
                    ppl=ppl_val,
                )
            )

        if check_first_five and index == 5:
            turns = [step["parsed_turn"] for t in trajectories for step in t.steps if step["parsed_turn"]]
            invalid = sum(t["status"] != "ok" for t in turns)
            if not turns or invalid > 0.4 * len(turns):
                raise RuntimeError(f"First five scenarios: {invalid}/{len(turns)} invalid turns")

    # Write trajectories.jsonl cleanly.
    traj_path = output_dir / "trajectories.jsonl"
    if traj_path.exists():
        traj_path.unlink()
    for t in trajectories:
        append_jsonl_record(traj_path, asdict(t), sync=False)

    metrics_summary = aggregate_benchmark_metrics(
        trajectories,
        scenarios,
        compute_readability=compute_readability,
    )
    summary = {
        "arm_name": arm_name,
        "evaluation_id": evaluation_id,
        "arm_mode": arm_mode,
        "prompt_mode": mode,
        "model_id": resolved_adapter.model_id,
        "seed": seed,
        "sampling": sampling_cfg.to_dict(),
        **metrics_summary,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    readme = _render_readme(
        arm_name=arm_name,
        model_id=resolved_adapter.model_id,
        arm_mode=arm_mode,
        summary=summary,
        trajectories=trajectories,
    )
    (output_dir / "README.md").write_text(readme, encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run resumable POMDP Character Roleplay Room benchmark evaluation."
    )
    parser.add_argument("--arm", choices=SUPPORTED_ARMS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--prompt-mode", choices=["base", "instruct"], default=None)
    parser.add_argument("--router-checkpoint", type=Path, default=None)
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--thinking", action="store_true", default=False)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--ppl-model", type=str, default=None)
    parser.add_argument("--check-first-five", action="store_true")
    parser.add_argument("--no-readability", action="store_true")
    args = parser.parse_args(argv)

    sampling_cfg = (
        SamplingConfig.qwen3_thinking(max_tokens=args.max_tokens)
        if args.thinking
        else SamplingConfig.qwen3_non_thinking(max_tokens=args.max_tokens)
    )
    if args.temperature is not None:
        sampling_cfg = replace(sampling_cfg, temperature=args.temperature)

    summary = evaluate_room_arm(
        arm_name=args.arm,
        output_dir=args.output_dir,
        benchmark_path=args.benchmark,
        base_url=args.base_url,
        model_id=args.model_id,
        prompt_mode=args.prompt_mode,
        router_checkpoint=args.router_checkpoint,
        adapter_path=args.adapter_path,
        device=args.device,
        sampling=sampling_cfg,
        seed=args.seed,
        compute_readability=not args.no_readability,
        ppl_model=args.ppl_model,
        check_first_five=args.check_first_five,
    )
    print(json.dumps(summary["overall"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
