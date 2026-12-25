"""Unit and mock-OpenAI-server integration tests for the Matched-Token Ideation Race."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from writing_assistant.evals.cpu_diagnostics.metrics import compute_elias_collapse
from writing_assistant.evals.ideation.__main__ import main as cli_main
from writing_assistant.evals.ideation.benchmarks import load_phase1_prompts
from writing_assistant.evals.ideation.client import (
    IdeationLLMClient,
    LLMRequestError,
    MockIdeationClient,
    same_origin,
)
from writing_assistant.evals.ideation.race import (
    BASE_MODEL_EXAMPLE_BUNDLES,
    BASE_MODEL_EXAMPLES,
    BASE_MODEL_STOP,
    DEFAULT_RACE_ARMS,
    RACE_ARMS,
    BundleError,
    JEPAConcept,
    JEPAConceptBundle,
    _parse_base_model_premise,
    build_base_model_fewshot_prompt,
    build_card_shake_messages,
    build_card_synthesis_messages,
    build_jepa_base_fewshot_prompt,
    build_jepa_bundle_synthesis_messages,
    build_vs_cot_messages,
    load_jepa_bundles,
    run_ideation_race,
)
from writing_assistant.evals.ideation.report import write_race_report
from writing_assistant.evals.ideation.schema import compute_config_hash
from writing_assistant.priming.tags.steering import JEPACatalog

_WORD_LIMIT_RE = re.compile(
    r"\b(?:max(?:imum)?\s+\d+\s+words?|\d+\s*[-–to]+\s*\d+\s+words?"
    r"|under\s+\d+\s+words?|at\s+most\s+\d+\s+words?|no\s+more\s+than\s+\d+\s+words?"
    r"|within\s+\d+\s+words?|word\s+limit)\b",
    re.IGNORECASE,
)


def _write_sample_jepa_bundles(path: Path, prompt_ids: list[str], n_per_prompt: int = 2) -> None:
    lines: list[str] = []
    for p_idx, pid in enumerate(prompt_ids):
        for b_idx in range(n_per_prompt):
            row = {
                "prompt_id": pid,
                "bundle_index": b_idx,
                "concepts": [
                    {
                        "id": f"Main/Concept_{p_idx}_{b_idx}_A",
                        "term": f"Ledger Dispute {p_idx}-{b_idx}",
                        "gloss": "A clerk uncovers a quietly altered tariff entry.",
                    },
                    {
                        "id": f"Main/Concept_{p_idx}_{b_idx}_B",
                        "term": f"Borrowed Alibi {p_idx}-{b_idx}",
                        "gloss": "Two rivals must defend each other's timetable to survive an audit.",
                    },
                ],
                "jepa_coherence": round(0.45 + 0.03 * b_idx, 4),
                "raw_cooccurrence_rate": 0.012,
                "mean_r_k": 0.31,
            }
            lines.append(json.dumps(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class _MockOpenAIState:
    """Deterministic OpenAI-compatible mock server state with exact token counts."""

    def __init__(self, *, reject_second_prompt_for_arm: str | None = None) -> None:
        self.chat_calls: list[dict[str, Any]] = []
        self.embed_calls: list[list[str]] = []
        self.raw_calls: list[dict[str, Any]] = []
        self.raw_auth: list[str | None] = []
        self.reject_second_prompt_for_arm = reject_second_prompt_for_arm
        self._lock = threading.Lock()
        self._call_counter = 0

    def handle_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._call_counter += 1
            call_num = self._call_counter
            self.chat_calls.append(payload)

        messages = payload.get("messages") or []
        sys_text = messages[0].get("content", "") if messages else ""
        user_text = messages[-1].get("content", "") if messages else ""
        is_json = bool(payload.get("response_format"))

        # Exact deterministic token counts per call type so accounting tests are airtight
        if "Verbalized Sampling with brief chain-of-thought" in sys_text:
            slot_m = re.search(r"Sample slot:\s*(\d+)", user_text)
            slot = slot_m.group(1) if slot_m else str(call_num)
            content = (
                f"<think>vs_cot plan {call_num}</think>"
                + json.dumps(
                    {
                        "tail_candidates": [
                            {"angle": f"Tail angle {slot}a", "probability": 0.07},
                            {"angle": f"Tail angle {slot}b", "probability": 0.05},
                        ],
                        "selected_angle": f"Tail angle {slot}b",
                        "cot_plan": f"Anchor stakes in harbor customs ledger {slot}.",
                        "premise": (
                            f"In variation {slot} (call {call_num}), a junior customs weigher "
                            f"catches a salt-barge manifest discrepancy and forces an inspection "
                            f"that implicates her own uncle's dry-dock cooperative."
                        ),
                    }
                )
            )
            p_tok, c_tok = 110, 65
        elif "compact 3-field story concept cards" in sys_text:
            n_m = re.search(r"(?:Generate|Evolve these into)\s+(\d+)", user_text)
            n_cards = int(n_m.group(1)) if n_m else 2
            round_tag = "shaken" if "Current concept cards" in user_text else "seed"
            cards = [
                {
                    "mechanism": f"{round_tag} mechanism {call_num}-{i}",
                    "tension": f"{round_tag} tension {call_num}-{i}",
                    "twist": f"{round_tag} twist {call_num}-{i}",
                }
                for i in range(n_cards)
            ]
            content = json.dumps({"cards": cards})
            p_tok, c_tok = 90, 50
        elif "turning a compact 3-field concept card" in sys_text:
            content = (
                f"Card-synthesized premise #{call_num}: an apprentice locksmith discovers "
                f"duplicate vault keys issued to a municipal water inspector and must decide "
                f"whether to report the breach before the winter reservoir freeze."
            )
            p_tok, c_tok = 80, 45
        elif "synthesizing a concept bundle" in sys_text:
            content = (
                f"JEPA-synthesized premise #{call_num}: a ferry purser and a retired surveyor "
                f"trade forged berth receipts to cover a missing ballast shipment, only for "
                f"the harbor master to schedule a surprise dry-dock audit."
            )
            p_tok, c_tok = 85, 42
        elif "stripping away stylistic polish" in sys_text:
            snippet = user_text.splitlines()[-1][:80]
            content = f"Plain substance card ({call_num}): {snippet}"
            p_tok, c_tok = 35, 20
        elif "fresh-context fiction development pruner" in sys_text:
            # Optionally return REJECT_ALL for a specific condition to test reject_all_rate
            if (
                self.reject_second_prompt_for_arm
                and self.reject_second_prompt_for_arm in user_text
            ):
                content = json.dumps(
                    {
                        "action": "REJECT_ALL",
                        "selected_label": None,
                        "rationale": "All candidates lacked concrete stakes.",
                    }
                )
            else:
                content = json.dumps(
                    {
                        "action": "ACCEPT",
                        "selected_label": "A",
                        "rationale": "Candidate A has the clearest concrete mechanism.",
                    }
                )
            p_tok, c_tok = 70, 25
        elif "plot-mechanism uniqueness" in sys_text:
            content = json.dumps(
                {
                    "echoed": False,
                    "echoed_by": [],
                    "reason": "Distinct plot mechanism.",
                }
            )
            p_tok, c_tok = 60, 18
        elif "four independent guardrails" in sys_text:
            content = json.dumps(
                {
                    "calibrated_familiarity": 2,
                    "spark_fidelity": 2,
                    "proportionate_invention": 2,
                    "beat_umphf": 2,
                    "rationale": "Grounded and concrete.",
                }
            )
            p_tok, c_tok = 65, 22
        else:
            content = json.dumps({"ok": True}) if is_json else f"Generic text {call_num}"
            p_tok, c_tok = 20, 10

        return {
            "id": f"chatcmpl-mock-{call_num}",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
            },
        }

    def handle_completion(
        self, payload: dict[str, Any], authorization: str | None
    ) -> dict[str, Any]:
        with self._lock:
            self.raw_calls.append(payload)
            self.raw_auth.append(authorization)
            n = len(self.raw_calls)
        text = f" Base premise #{n}: a tram conductor sells the same lost umbrella twice.\n"
        return {
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 150, "completion_tokens": 30, "total_tokens": 180},
        }

    def handle_embeddings(self, payload: dict[str, Any]) -> dict[str, Any]:
        texts = payload.get("input") or []
        if isinstance(texts, str):
            texts = [texts]
        with self._lock:
            self.embed_calls.append(list(texts))
        data = []
        for idx, text in enumerate(texts):
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vec = [round((b - 127.5) / 127.5, 5) for b in digest[:16]]
            if not any(vec):
                vec[0] = 1.0
            data.append({"object": "embedding", "index": idx, "embedding": vec})
        return {"object": "list", "data": data}


def _start_mock_server(state: _MockOpenAIState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            if self.path.endswith("/chat/completions"):
                body = state.handle_chat(payload)
            elif self.path.endswith("/completions"):
                body = state.handle_completion(payload, self.headers.get("Authorization"))
            elif self.path.endswith("/embeddings"):
                body = state.handle_embeddings(payload)
            else:
                self.send_response(404)
                self.end_headers()
                return
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1"


def test_race_prompts_contain_zero_explicit_word_limits() -> None:
    prompts = load_phase1_prompts()[:4]
    sample_card = {
        "mechanism": "Municipal salt-tax audit",
        "tension": "Duty to guild vs debt to brother",
        "twist": "The forged stamp belongs to the auditor's own mentor",
    }
    sample_bundle = JEPAConceptBundle(
        prompt_id=prompts[0].prompt_id,
        bundle_index=0,
        concepts=(
            JEPAConcept(id="Main/A", term="Audited Alibi", gloss="A ledger timestamp breaks an alibi."),
            JEPAConcept(id="Main/B", term="Shared Liability", gloss="Rivals must cover each other's defaults."),
        ),
        jepa_coherence=0.5,
        raw_cooccurrence_rate=0.01,
        mean_r_k=0.3,
    )

    for prompt in prompts:
        vs_msgs, _ = build_vs_cot_messages(prompt, 0)
        shake0 = build_card_shake_messages(prompt, n_cards=4, round_idx=0)
        shake1 = build_card_shake_messages(prompt, n_cards=4, round_idx=1, previous_cards=[sample_card])
        card_syn = build_card_synthesis_messages(prompt, sample_card)
        jepa_syn = build_jepa_bundle_synthesis_messages(prompt, sample_bundle)

        for label, msgs in (
            ("vs_cot", vs_msgs),
            ("shake0", shake0),
            ("shake1", shake1),
            ("card_syn", card_syn),
            ("jepa_syn", jepa_syn),
        ):
            joined = "\n".join(m["content"] for m in msgs)
            assert not _WORD_LIMIT_RE.search(joined), f"Found word limit in {label}: {joined}"


def test_jepa_bundle_evo_fails_fast_without_bundles_path(tmp_path: Path) -> None:
    prompts = load_phase1_prompts()[:1]
    state = _MockOpenAIState()
    server, base_url = _start_mock_server(state)
    try:
        client = IdeationLLMClient(base_url=base_url, model="qwen3-14b", embedding_model="mock-embed")
        with pytest.raises(ValueError, match="--jepa-bundles"):
            run_ideation_race(
                prompts,
                generator_client=client,
                arms=["jepa_bundle_evo"],
                samples_per_prompt=2,
                jepa_bundles_path=None,
                out_dir=tmp_path / "run",
            )

        # CLI fail-fast check
        with pytest.raises(SystemExit) as exc_info:
            cli_main(
                [
                    "race",
                    "--base-url",
                    base_url,
                    "--arms",
                    "vs_cot",
                    "jepa_bundle_evo",
                    "--out-dir",
                    str(tmp_path / "cli_run"),
                ]
            )
        assert exc_info.value.code == 2
        assert len(state.chat_calls) == 0
    finally:
        server.shutdown()
        server.server_close()


def test_race_end_to_end_token_accounting_resume_and_readme(tmp_path: Path) -> None:
    prompts = load_phase1_prompts()[:2]
    bundles_path = tmp_path / "jepa_bundles.jsonl"
    _write_sample_jepa_bundles(bundles_path, [p.prompt_id for p in prompts], n_per_prompt=2)

    # Trigger REJECT_ALL on one arm's pruner call to verify reject_all_rate > 0
    state = _MockOpenAIState(reject_second_prompt_for_arm="Card-synthesized premise")
    server, base_url = _start_mock_server(state)
    out_dir = tmp_path / "race_out"

    try:
        gen_client = IdeationLLMClient(
            base_url=base_url,
            model="qwen3-14b",
            embedding_model="qwen3-embed-0.6b",
            thinking=False,
        )
        pruner_client = IdeationLLMClient(
            base_url=base_url,
            model="qwen3-14b",
            thinking=False,
        )

        report = run_ideation_race(
            prompts,
            generator_client=gen_client,
            pruner_client=pruner_client,
            arms=list(DEFAULT_RACE_ARMS),
            samples_per_prompt=2,
            shake_rounds=2,
            pruner_batch_size=2,
            normalize_substance=True,
            jepa_bundles_path=bundles_path,
            out_dir=out_dir,
            use_tfidf_fallback=False,
            skip_sui_generis=False,
            skip_guardrails=False,
        )
        json_path, md_path = write_race_report(report, out_dir)

        assert json_path.is_file()
        assert md_path.is_file()
        assert (out_dir / "race_generations.jsonl").is_file()
        assert (out_dir / "race_pruner.jsonl").is_file()

        # Verify exact token accounting per arm (2 prompts x 2 samples = 4 premises/arm)
        # Arm A (vs_cot): 4 calls * (110 prompt + 65 completion = 175) = 700 total gen tokens
        ta_a = report["results"]["vs_cot"]["token_accounting"]
        assert ta_a["prompt_tokens"] == 4 * 110
        assert ta_a["completion_tokens"] == 4 * 65
        assert ta_a["total_tokens"] == 4 * 175
        assert ta_a["thinking_chars"] > 0
        assert ta_a["tokens_per_premise"] == pytest.approx(175.0)
        assert ta_a["n_pruner_batches"] == 2
        assert ta_a["n_surviving_premises"] == 2
        assert ta_a["pruner_accept_rate"] == pytest.approx(1.0)
        assert ta_a["pruner_reject_all_rate"] == pytest.approx(0.0)
        assert ta_a["tokens_per_surviving_premise"] == pytest.approx(700.0 / 2)

        # Arm B (llm_card_shake): 2 prompts * 2 shake rounds * (90+50) + 4 synth * (80+45)
        # = 4 * 140 + 4 * 125 = 560 + 500 = 1060 total gen tokens
        res_b = report["results"]["llm_card_shake"]
        ta_b = res_b["token_accounting"]
        assert res_b["stage_usage"]["shake"]["total_tokens"] == 4 * 140
        assert res_b["stage_usage"]["synthesis"]["total_tokens"] == 4 * 125
        assert ta_b["prompt_tokens"] == 4 * 90 + 4 * 80
        assert ta_b["completion_tokens"] == 4 * 50 + 4 * 45
        assert ta_b["total_tokens"] == 1060
        assert ta_b["tokens_per_premise"] == pytest.approx(1060.0 / 4)
        # Substance-normalized pruner rejected Arm B's batches -> 0 surviving, reject_all_rate == 1.0
        assert ta_b["n_surviving_premises"] == 0
        assert ta_b["pruner_accept_rate"] == pytest.approx(0.0)
        assert ta_b["pruner_reject_all_rate"] == pytest.approx(1.0)
        assert ta_b["tokens_per_surviving_premise"] is None

        # Arm C (jepa_bundle_evo): 4 synth * (85+42 = 127) = 508 total gen tokens
        ta_c = report["results"]["jepa_bundle_evo"]["token_accounting"]
        assert ta_c["prompt_tokens"] == 4 * 85
        assert ta_c["completion_tokens"] == 4 * 42
        assert ta_c["total_tokens"] == 4 * 127
        assert ta_c["tokens_per_premise"] == pytest.approx(127.0)
        assert ta_c["n_surviving_premises"] == 2
        assert ta_c["tokens_per_surviving_premise"] == pytest.approx(508.0 / 2)
        assert ta_c["pruner_accept_rate"] == pytest.approx(1.0)

        # Substance normalizer ran for all 3 arms * 4 premises = 12 normalizer calls
        for arm in DEFAULT_RACE_ARMS:
            assert report["results"][arm]["stage_usage"]["normalizer"]["n_calls"] == 4
            assert report["results"][arm]["diversity_scr_vendi"]["vendi_score"] > 1.0
            assert report["results"][arm]["sui_generis"]["unique_rate"] == pytest.approx(1.0)

        # Plain-English README checks
        readme_text = md_path.read_text(encoding="utf-8")
        assert "# Matched-Token Ideation Race Report" in readme_text
        assert "`vs_cot`" in readme_text
        assert "`llm_card_shake`" in readme_text
        assert "`jepa_bundle_evo`" in readme_text
        assert "Tok / Surviving" in readme_text
        assert "Pruner Accept" in readme_text
        assert "Concrete Verbatim Examples" in readme_text

        # Resumable restart: append a corrupt tail to race_generations.jsonl and re-run;
        # zero new chat completions should be made!
        calls_before_resume = len(state.chat_calls)
        with (out_dir / "race_generations.jsonl").open("ab") as fh:
            fh.write(b'{"id": "corrupt_partial_line"')

        resumed = run_ideation_race(
            prompts,
            generator_client=gen_client,
            pruner_client=pruner_client,
            arms=list(DEFAULT_RACE_ARMS),
            samples_per_prompt=2,
            shake_rounds=2,
            pruner_batch_size=2,
            normalize_substance=True,
            jepa_bundles_path=bundles_path,
            out_dir=out_dir,
            use_tfidf_fallback=False,
            skip_sui_generis=False,
            skip_guardrails=False,
        )
        assert len(state.chat_calls) == calls_before_resume
        assert resumed["results"]["llm_card_shake"]["token_accounting"]["total_tokens"] == 1060
        assert resumed["results"]["vs_cot"]["token_accounting"]["total_tokens"] == 700
        assert resumed["results"]["jepa_bundle_evo"]["token_accounting"]["total_tokens"] == 508
    finally:
        server.shutdown()
        server.server_close()


def _load_export_script() -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "priming" / "export_jepa_bundles.py"
    spec = importlib.util.spec_from_file_location("export_jepa_bundles", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _export_catalog(support: np.ndarray, index_pages: tuple[int, ...] = ()) -> JEPACatalog:
    rng = np.random.default_rng(7)
    vocab_size, dim = len(support), 16
    tag_ids = [f"Main/Tag{i:02d}" for i in range(vocab_size)]
    terms = [f"Harbor Ledger {i}" if i % 3 == 0 else f"Trope Term {i}" for i in range(vocab_size)]
    descriptions = {tid: f"Concrete story mechanism involving {terms[i]}." for i, tid in enumerate(tag_ids)}
    descriptions.update({tag_ids[i]: "An index of works about harbors." for i in index_pages})

    # Minimal valid v2-style state_dict for JEPACatalog
    emb = rng.standard_normal((vocab_size + 1, dim)).astype(np.float32)
    emb[0] = 0.0
    state_dict = {
        "tag_emb.id_emb.weight": emb,
        "context_encoder.seed_query": rng.standard_normal((1, dim)).astype(np.float32),
        "context_encoder.attn.in_proj_weight": rng.standard_normal((3 * dim, dim)).astype(np.float32) * 0.1,
        "context_encoder.attn.in_proj_bias": np.zeros(3 * dim, dtype=np.float32),
        "context_encoder.attn.out_proj.weight": np.eye(dim, dtype=np.float32),
        "context_encoder.attn.out_proj.bias": np.zeros(dim, dtype=np.float32),
        "context_encoder.norm1.weight": np.ones(dim, dtype=np.float32),
        "context_encoder.norm1.bias": np.zeros(dim, dtype=np.float32),
        "context_encoder.ffn.0.weight": np.eye(dim, dtype=np.float32),
        "context_encoder.ffn.0.bias": np.zeros(dim, dtype=np.float32),
        "context_encoder.norm2.weight": np.ones(dim, dtype=np.float32),
        "context_encoder.norm2.bias": np.zeros(dim, dtype=np.float32),
        "predictor.net.0.weight": np.eye(dim, dtype=np.float32) * 0.1,
        "predictor.net.0.bias": np.zeros(dim, dtype=np.float32),
    }

    return JEPACatalog(
        state_dict=state_dict,
        tag_ids=tag_ids,
        terms=terms,
        support=support,
        descriptions=descriptions,
        num_heads=4,
    )


def test_export_jepa_bundles_roundtrip_with_race_loader(tmp_path: Path) -> None:
    """Verify scripts/priming/export_jepa_bundles.py outputs valid JSONL for race.load_jepa_bundles."""
    mod = _load_export_script()
    catalog = _export_catalog(np.arange(24, 0, -1, dtype=np.int64) * 5)

    prompts = load_phase1_prompts()[:2]
    out_jsonl = tmp_path / "exported_bundles.jsonl"
    rows = mod.export_bundles_for_catalog(
        prompts,
        catalog,
        out_path=out_jsonl,
        bundles_per_prompt=3,
        bundle_size=3,
        csls_k=4,
        seed=17,
    )
    assert len(rows) == 6

    loaded = load_jepa_bundles(out_jsonl)
    assert set(loaded.keys()) == {p.prompt_id for p in prompts}
    for p in prompts:
        assert len(loaded[p.prompt_id]) == 3
        assert [b.bundle_index for b in loaded[p.prompt_id]] == [0, 1, 2]
        assert len(loaded[p.prompt_id][0].concepts) == 3


@pytest.mark.parametrize("description,expected", [
    ("Fanfic Pre-2000 | 2000-2009 | 2010-2011", True),
    ("An index of fictional works about pirates.", True),
    ("This is a list of all Useful Notes articles about famous cities.", True),
    ("Character Alignment Lawful Good | Neutral Good | Chaotic Good", False),
    ("A feminist drawn to be proven wrong. See also Useful Notes on Feminism.", False),
    ("The Siamese is the sly one. See This Index Meows for more about cats.", False),
    ("Adaptations change things; there's a whole index of 'em. A character's gender changes.", False),
])
def test_is_meta_or_index_tag(description: str, expected: bool) -> None:
    assert _load_export_script().is_meta_or_index_tag("Main/Tag", description) is expected


def test_export_min_support_and_index_page_filters(tmp_path: Path) -> None:
    mod = _load_export_script()
    # Tags 0-11 are well supported, three of them index pages; 12-23 are rare.
    catalog = _export_catalog(np.array([100] * 12 + [5] * 12), index_pages=(1, 2, 3))
    rare = set(catalog.tag_ids[12:])
    index = set(catalog.tag_ids[1:4])

    def exported_ids(**filters: Any) -> set[str]:
        rows = mod.export_bundles_for_catalog(
            load_phase1_prompts()[:2], catalog, out_path=tmp_path / "out.jsonl",
            bundles_per_prompt=3, bundle_size=3, csls_k=4, n_seed_tags=2, **filters,
        )
        return {concept["id"] for row in rows for concept in row["concepts"]}

    assert not exported_ids(min_support=15) & (rare | index)
    unfiltered = exported_ids(min_support=0, exclude_index_pages=False)
    assert unfiltered & rare and unfiltered & index
    # Too few tags clear the floor, so it is dropped; index pages stay excluded.
    relaxed = exported_ids(min_support=1000)
    assert relaxed & rare and not relaxed & index


@pytest.mark.parametrize("bad", [
    {"concepts": ["not a concept"]},
    {"concepts": [{"id": "t", "term": ["not text"]}]},
    {"bundle_index": None},
    {"jepa_coherence": float("nan")},
    {},  # duplicate index
])
def test_invalid_bundle_never_counts_toward_coverage(tmp_path: Path, bad: dict) -> None:
    path = tmp_path / "bundles.jsonl"
    _write_sample_jepa_bundles(path, ["p"], 1)
    second = {**json.loads(path.read_text()), **bad}
    with path.open("a") as stream:
        stream.write(json.dumps(second))
    with pytest.raises(ValueError, match="bundles.jsonl line 2"):
        load_jepa_bundles(path)


def test_resume_updates_bundle_metadata_without_rebilling_synthesis(tmp_path: Path) -> None:
    prompts = load_phase1_prompts()[:1]
    path = tmp_path / "bundles.jsonl"
    _write_sample_jepa_bundles(path, [prompts[0].prompt_id], 1)
    bundle = json.loads(path.read_text())
    client = MockIdeationClient(json_fn=lambda *_: {"action": "REJECT_ALL"})
    for coherence in (0.1, 0.9):
        bundle["jepa_coherence"] = coherence
        path.write_text(json.dumps(bundle))
        report = run_ideation_race(
            prompts, generator_client=client, arms=["jepa_bundle_evo"],
            samples_per_prompt=1, jepa_bundles_path=path, out_dir=tmp_path,
            skip_sui_generis=True, skip_guardrails=True,
        )
        result = report["results"]["jepa_bundle_evo"]
        assert result["examples"][0]["bundle"]["jepa_coherence"] == coherence
        assert result["token_accounting"]["tokens_per_surviving_premise"] is None
    assert len(client.text_calls) == 2  # synthesis and normalization
    assert len(client.json_calls) == 1


def test_token_budget_per_prompt_matches_spend_across_arms(tmp_path: Path) -> None:
    prompts = load_phase1_prompts()[:2]
    bundles_path = tmp_path / "jepa_bundles.jsonl"
    # Fewer bundles than samples_per_prompt=6 is allowed under matched_token_budget (>=1 required)
    _write_sample_jepa_bundles(bundles_path, [p.prompt_id for p in prompts], n_per_prompt=4)

    state = _MockOpenAIState()
    server, base_url = _start_mock_server(state)
    out_dir = tmp_path / "budget_out"

    try:
        gen_client = IdeationLLMClient(
            base_url=base_url,
            model="qwen3-14b",
            embedding_model="qwen3-embed-0.6b",
            thinking=False,
        )
        with pytest.raises(ValueError, match="positive integer"):
            run_ideation_race(
                prompts,
                generator_client=gen_client,
                arms=["vs_cot"],
                samples_per_prompt=4,
                token_budget_per_prompt=0,
                out_dir=tmp_path / "bad_budget",
            )

        rc = cli_main(
            [
                "race",
                "--base-url",
                base_url,
                "--arms",
                "llm_card_shake",
                "jepa_bundle_evo",
                "--limit-prompts",
                "2",
                "--samples-per-prompt",
                "6",
                "--token-budget-per-prompt",
                "500",
                "--shake-rounds",
                "2",
                "--pruner-batch-size",
                "4",
                "--jepa-bundles",
                str(bundles_path),
                "--out-dir",
                str(out_dir),
            ]
        )
        assert rc == 0

        report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        readme = (out_dir / "README.md").read_text(encoding="utf-8")

        assert report["budget_mode"] == "matched_token_budget"
        assert report["token_budget_per_prompt"] == 500

        # Arm B per prompt: 2 shake rounds (280) + s0 (125) = 405 < 500, + s1 (125) = 530 >= 500 -> stop at 2 samples
        ta_b = report["results"]["llm_card_shake"]["token_accounting"]
        assert ta_b["budget_mode"] == "matched_token_budget"
        assert ta_b["n_premises"] == 4
        assert ta_b["total_tokens"] == 2 * 530
        assert ta_b["mean_budget_utilization"] == pytest.approx(530 / 500)

        # Arm C per prompt: 4 * 127 = 508 >= 500 -> stop at 4 samples (more samples than Arm B!)
        ta_c = report["results"]["jepa_bundle_evo"]["token_accounting"]
        assert ta_c["budget_mode"] == "matched_token_budget"
        assert ta_c["n_premises"] == 8
        assert ta_c["total_tokens"] == 2 * 508
        assert ta_c["mean_budget_utilization"] == pytest.approx(508 / 500)
        assert ta_b["n_premises"] < ta_c["n_premises"]

        assert "matched_token_budget" in readme
        assert "Budget Util" in readme
        assert "`500`" in readme
    finally:
        server.shutdown()
        server.server_close()


def test_failed_generation_spend_persists_across_restart(tmp_path: Path) -> None:
    prompts = load_phase1_prompts()[:1]
    out_dir = tmp_path / "failed_spend_out"

    class _FailFirstShakeState(_MockOpenAIState):
        def __init__(self) -> None:
            super().__init__()
            self.shake_attempts = 0

        def handle_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
            messages = payload.get("messages") or []
            sys_text = messages[0].get("content", "") if messages else ""
            if "compact 3-field story concept cards" in sys_text and "Current concept cards" not in user_content(messages):
                self.shake_attempts += 1
                if self.shake_attempts == 1:
                    with self._lock:
                        self._call_counter += 1
                        call_num = self._call_counter
                        self.chat_calls.append(payload)
                    return {
                        "id": f"chatcmpl-bad-{call_num}",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": json.dumps({"cards": []})},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 90, "completion_tokens": 50, "total_tokens": 140},
                    }
            return super().handle_chat(payload)

    def user_content(messages: list[dict[str, Any]]) -> str:
        return messages[-1].get("content", "") if messages else ""

    state = _FailFirstShakeState()
    server, base_url = _start_mock_server(state)
    try:
        gen_client = IdeationLLMClient(
            base_url=base_url,
            model="qwen3-14b",
            embedding_model="qwen3-embed-0.6b",
            thinking=False,
        )

        # Call 1 returns invalid shake round (0 cards) spending 90 + 50 = 140 tokens
        with pytest.raises(ValueError, match="expected at least 1 cards"):
            run_ideation_race(
                prompts,
                generator_client=gen_client,
                arms=["llm_card_shake"],
                samples_per_prompt=1,
                shake_rounds=1,
                pruner_batch_size=1,
                out_dir=out_dir,
                skip_sui_generis=True,
                skip_guardrails=True,
            )

        spend_path = out_dir / "race_spend.jsonl"
        assert spend_path.is_file()
        spend_entries = [json.loads(line) for line in spend_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(spend_entries) == 1
        assert spend_entries[0]["prompt_tokens"] == 90
        assert spend_entries[0]["completion_tokens"] == 50
        assert spend_entries[0]["stage"] == "race_card_shake"
        assert spend_entries[0]["attempt"] == 1

        # Restart: call 2 succeeds (shake 90+50=140, synth 80+45=125)
        report = run_ideation_race(
            prompts,
            generator_client=gen_client,
            arms=["llm_card_shake"],
            samples_per_prompt=1,
            shake_rounds=1,
            pruner_batch_size=1,
            out_dir=out_dir,
            skip_sui_generis=True,
            skip_guardrails=True,
        )
        _, md_path = write_race_report(report, out_dir)
        ta = report["results"]["llm_card_shake"]["token_accounting"]

        # Total gen spend = failed shake (140) + valid shake (140) + synth (125) = 405
        assert ta["failed_generation_calls"] == 1
        assert ta["failed_generation_tokens"] == 140
        assert ta["prompt_tokens"] == 90 + 90 + 80
        assert ta["completion_tokens"] == 50 + 50 + 45
        assert ta["total_tokens"] == 405
        assert ta["tokens_per_premise"] == pytest.approx(405.0)
        assert ta["tokens_per_surviving_premise"] == pytest.approx(405.0)
        assert ta["end_to_end_total_tokens"] == 405 + ta["pruner_total_tokens"]
        assert ta["n_premises"] == 1

        readme = md_path.read_text(encoding="utf-8")
        assert "Failed Calls (Tok)" in readme
        assert "1 (140)" in readme

        # 3rd resume: zero new calls, identical totals (no double-counting)
        calls_before = len(state.chat_calls)
        resumed = run_ideation_race(
            prompts,
            generator_client=gen_client,
            arms=["llm_card_shake"],
            samples_per_prompt=1,
            shake_rounds=1,
            pruner_batch_size=1,
            out_dir=out_dir,
            skip_sui_generis=True,
            skip_guardrails=True,
        )
        assert len(state.chat_calls) == calls_before
        assert resumed["results"]["llm_card_shake"]["token_accounting"]["total_tokens"] == 405
        assert resumed["results"]["llm_card_shake"]["token_accounting"]["failed_generation_calls"] == 1
    finally:
        server.shutdown()
        server.server_close()


def test_budget_charges_prior_failed_sample_before_restart(tmp_path: Path) -> None:
    """Blocker 1: sample 0 (200 tok) + failed sample 1 (206 tok) >= 405 tok budget; restart must not retry s1."""
    prompts = load_phase1_prompts()[:1]
    out_dir = tmp_path / "blocker1_out"

    class _FailSample1State(_MockOpenAIState):
        def __init__(self) -> None:
            super().__init__()
            self.slot1_calls = 0

        def handle_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
            messages = payload.get("messages") or []
            sys_text = messages[0].get("content", "") if messages else ""
            user_text = messages[-1].get("content", "") if messages else ""
            if "Verbalized Sampling with brief chain-of-thought" in sys_text:
                if "Sample slot: 1" in user_text:
                    with self._lock:
                        self._call_counter += 1
                        call_num = self._call_counter
                        self.chat_calls.append(payload)
                    return {
                        "id": f"chatcmpl-s0-{call_num}",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": json.dumps(
                                        {
                                            "tail_candidates": [{"angle": "a", "probability": 0.1}],
                                            "selected_angle": "a",
                                            "cot_plan": "plan",
                                            "premise": "Valid sample 0 premise about harbor customs.",
                                        }
                                    ),
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200},
                    }
                if "Sample slot: 2" in user_text:
                    self.slot1_calls += 1
                    with self._lock:
                        self._call_counter += 1
                        call_num = self._call_counter
                        self.chat_calls.append(payload)
                    return {
                        "id": f"chatcmpl-s1-bad-{call_num}",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": json.dumps({"premise": ""})},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 126, "completion_tokens": 80, "total_tokens": 206},
                    }
            return super().handle_chat(payload)

    state = _FailSample1State()
    server, base_url = _start_mock_server(state)
    try:
        gen_client = IdeationLLMClient(
            base_url=base_url,
            model="qwen3-14b",
            embedding_model="qwen3-embed-0.6b",
            thinking=False,
        )

        for _ in range(2):
            report = run_ideation_race(
                prompts,
                generator_client=gen_client,
                arms=["vs_cot"],
                samples_per_prompt=2,
                token_budget_per_prompt=405,
                out_dir=out_dir,
                skip_sui_generis=True,
                skip_guardrails=True,
            )
            assert state.slot1_calls == 1
            ta = report["results"]["vs_cot"]["token_accounting"]
            assert ta["n_premises"] == 1
            assert ta["failed_generation_calls"] == 1
            assert ta["failed_generation_tokens"] == 206
            assert ta["total_tokens"] == 406
            assert ta["mean_budget_utilization"] == pytest.approx(406 / 405)

            _, md_path = write_race_report(report, out_dir)
            readme = md_path.read_text(encoding="utf-8")
            assert "Only the last admitted call can overshoot" in readme
    finally:
        server.shutdown()
        server.server_close()


def test_identical_arm_b_cards_keep_distinct_spend_slots(tmp_path: Path) -> None:
    """Blocker 2: identical Arm B cards failing in distinct slots must not collapse or double-count."""
    prompts = load_phase1_prompts()[:1]
    out_dir = tmp_path / "blocker2_out"

    class _IdenticalCardFailState(_MockOpenAIState):
        def __init__(self) -> None:
            super().__init__()
            self.synth_calls = 0

        def handle_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
            messages = payload.get("messages") or []
            sys_text = messages[0].get("content", "") if messages else ""
            if "compact 3-field story concept cards" in sys_text:
                with self._lock:
                    self._call_counter += 1
                    call_num = self._call_counter
                    self.chat_calls.append(payload)
                same_card = {
                    "mechanism": "Identical mechanism",
                    "tension": "Identical tension",
                    "twist": "Identical twist",
                }
                return {
                    "id": f"chatcmpl-shake-{call_num}",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": json.dumps({"cards": [same_card, same_card]})},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 90, "completion_tokens": 50, "total_tokens": 140},
                }
            if "turning a compact 3-field concept card" in sys_text:
                self.synth_calls += 1
                with self._lock:
                    self._call_counter += 1
                    call_num = self._call_counter
                    self.chat_calls.append(payload)
                if self.synth_calls <= 2:
                    return {
                        "id": f"chatcmpl-synth-bad-{call_num}",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "   "},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 80, "completion_tokens": 45, "total_tokens": 125},
                    }
                return {
                    "id": f"chatcmpl-synth-ok-{call_num}",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": f"Valid card premise #{call_num}."},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 45, "total_tokens": 125},
                }
            return super().handle_chat(payload)

    state = _IdenticalCardFailState()
    server, base_url = _start_mock_server(state)
    try:
        gen_client = IdeationLLMClient(
            base_url=base_url,
            model="qwen3-14b",
            embedding_model="qwen3-embed-0.6b",
            thinking=False,
            max_retries=1,
        )

        # Call 1: shake succeeds (140), slot 0 synth fails (125) and records sample_idx=0, attempt=1
        with pytest.raises(LLMRequestError):
            run_ideation_race(
                prompts,
                generator_client=gen_client,
                arms=["llm_card_shake"],
                samples_per_prompt=2,
                shake_rounds=1,
                pruner_batch_size=2,
                out_dir=out_dir,
                skip_sui_generis=True,
                skip_guardrails=True,
            )

        # Inject a slot-1 failure row sharing the exact same config_hash (identical card)
        spend_path = out_dir / "race_spend.jsonl"
        row_s0 = json.loads(spend_path.read_text(encoding="utf-8").splitlines()[0])
        assert row_s0["sample_idx"] == 0
        assert row_s0["attempt"] == 1
        row_s1 = {**row_s0, "sample_idx": 1, "attempt": 1, "prompt_tokens": 70, "completion_tokens": 30}
        with spend_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row_s1) + '\n{"x":')

        # Next run fails slot 0 a second time (attempt=2 for s0, 125 tok)
        with pytest.raises(LLMRequestError):
            run_ideation_race(
                prompts,
                generator_client=gen_client,
                arms=["llm_card_shake"],
                samples_per_prompt=2,
                shake_rounds=1,
                pruner_batch_size=2,
                out_dir=out_dir,
                skip_sui_generis=True,
                skip_guardrails=True,
            )

        spend_entries = [
            json.loads(line)
            for line in spend_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        # 3 distinct ledger rows: (s0, a1), (s1, a1), (s0, a2) -> none collapsed!
        assert [(r["sample_idx"], r["attempt"]) for r in spend_entries] == [(0, 1), (1, 1), (0, 2)]

        report = run_ideation_race(
            prompts,
            generator_client=gen_client,
            arms=["llm_card_shake"],
            samples_per_prompt=2,
            shake_rounds=1,
            pruner_batch_size=2,
            out_dir=out_dir,
            skip_sui_generis=True,
            skip_guardrails=True,
        )
        ta = report["results"]["llm_card_shake"]["token_accounting"]
        # Failed spend = s0 a1 (125) + s1 a1 (100) + s0 a2 (125) = 350 across 3 calls (no double-count!)
        assert ta["failed_generation_calls"] == 3
        assert ta["failed_generation_tokens"] == 125 + 100 + 125
        # Total = shake (140) + 2 valid synths (250) + failed (350) = 740
        assert ta["total_tokens"] == 140 + 250 + 350

        calls_before = len(state.chat_calls)
        resumed = run_ideation_race(
            prompts,
            generator_client=gen_client,
            arms=["llm_card_shake"],
            samples_per_prompt=2,
            shake_rounds=1,
            pruner_batch_size=2,
            out_dir=out_dir,
            skip_sui_generis=True,
            skip_guardrails=True,
        )
        assert len(state.chat_calls) == calls_before
        assert resumed["results"]["llm_card_shake"]["token_accounting"]["failed_generation_calls"] == 3
        assert resumed["results"]["llm_card_shake"]["token_accounting"]["total_tokens"] == 740
    finally:
        server.shutdown()
        server.server_close()


def test_exhausted_client_retries_persist_accumulated_usage(tmp_path: Path) -> None:
    """Blocker 3: 2 malformed JSON responses exhausting retries propagate usage to race_spend.jsonl."""
    prompts = load_phase1_prompts()[:1]
    out_dir = tmp_path / "blocker3_out"

    class _MalformedJSONState(_MockOpenAIState):
        def handle_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
            with self._lock:
                self._call_counter += 1
                call_num = self._call_counter
                self.chat_calls.append(payload)
            p_tok, c_tok = (50, 20) if call_num == 1 else (60, 25)
            return {
                "id": f"chatcmpl-malformed-{call_num}",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "<think>oops</think>not valid json {"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok},
            }

    state = _MalformedJSONState()
    server, base_url = _start_mock_server(state)
    try:
        gen_client = IdeationLLMClient(
            base_url=base_url,
            model="qwen3-14b",
            embedding_model="qwen3-embed-0.6b",
            thinking=False,
            max_retries=2,
            retry_backoff_s=0.0,
        )

        with pytest.raises(LLMRequestError) as exc_info:
            run_ideation_race(
                prompts,
                generator_client=gen_client,
                arms=["vs_cot"],
                samples_per_prompt=1,
                out_dir=out_dir,
                skip_sui_generis=True,
                skip_guardrails=True,
            )

        err = exc_info.value
        assert err.usage == {"prompt_tokens": 110, "completion_tokens": 45, "total_tokens": 155}
        assert err.thinking_chars == 8
        assert err.latency_s >= 0.0

        spend_path = out_dir / "race_spend.jsonl"
        assert spend_path.is_file()
        rows = [
            json.loads(line)
            for line in spend_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows) == 1
        assert rows[0]["prompt_tokens"] == 110
        assert rows[0]["completion_tokens"] == 45
        assert rows[0]["thinking_chars"] == 8
        assert rows[0]["stage"] == "race_vs_cot"
        assert rows[0]["attempt"] == 1
    finally:
        server.shutdown()
        server.server_close()


def test_restart_replays_all_cached_samples_despite_failed_overshoot(tmp_path: Path) -> None:
    """p24685 regression: cached s0 (175) and s1 (175) + failed s2 (300) under 450 budget.

    On restart, both cached samples must be retained, all 650 tokens must be reported,
    and zero new generation calls may be made.
    """
    prompts = load_phase1_prompts()[:1]
    out_dir = tmp_path / "p24685_out"

    class _FailSample2State(_MockOpenAIState):
        def __init__(self) -> None:
            super().__init__()
            self.gen_calls = 0

        def handle_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
            messages = payload.get("messages") or []
            sys_text = messages[0].get("content", "") if messages else ""
            user_text = messages[-1].get("content", "") if messages else ""
            if "Verbalized Sampling with brief chain-of-thought" in sys_text:
                with self._lock:
                    self._call_counter += 1
                    call_num = self._call_counter
                    self.gen_calls += 1
                    self.chat_calls.append(payload)
                if "Sample slot: 1" in user_text:
                    return {
                        "id": f"chatcmpl-s0-{call_num}",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": json.dumps(
                                        {
                                            "tail_candidates": [{"angle": "a", "probability": 0.1}],
                                            "selected_angle": "a",
                                            "cot_plan": "plan",
                                            "premise": "Valid sample 0 premise about a clockwork tide.",
                                        }
                                    ),
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 105, "completion_tokens": 70, "total_tokens": 175},
                    }
                if "Sample slot: 2" in user_text:
                    return {
                        "id": f"chatcmpl-s1-{call_num}",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": json.dumps(
                                        {
                                            "tail_candidates": [{"angle": "b", "probability": 0.1}],
                                            "selected_angle": "b",
                                            "cot_plan": "plan",
                                            "premise": "Valid sample 1 premise about glass orchards.",
                                        }
                                    ),
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 105, "completion_tokens": 70, "total_tokens": 175},
                    }
                if "Sample slot: 3" in user_text:
                    return {
                        "id": f"chatcmpl-s2-bad-{call_num}",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": json.dumps({"premise": ""})},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 180, "completion_tokens": 120, "total_tokens": 300},
                    }
            return super().handle_chat(payload)

    state = _FailSample2State()
    server, base_url = _start_mock_server(state)
    try:
        gen_client = IdeationLLMClient(
            base_url=base_url,
            model="qwen3-14b",
            embedding_model="qwen3-embed-0.6b",
            thinking=False,
        )

        for _ in range(2):
            report = run_ideation_race(
                prompts,
                generator_client=gen_client,
                arms=["vs_cot"],
                samples_per_prompt=3,
                token_budget_per_prompt=450,
                out_dir=out_dir,
                skip_sui_generis=True,
                skip_guardrails=True,
            )
            assert state.gen_calls == 3
            ta = report["results"]["vs_cot"]["token_accounting"]
            assert ta["n_premises"] == 2
            assert ta["failed_generation_calls"] == 1
            assert ta["failed_generation_tokens"] == 300
            assert ta["prompt_tokens"] == 105 + 105 + 180
            assert ta["completion_tokens"] == 70 + 70 + 120
            assert ta["total_tokens"] == 650
            assert ta["mean_budget_utilization"] == pytest.approx(650 / 450)
    finally:
        server.shutdown()
        server.server_close()


def test_tiny_export_reserves_non_index_candidates_for_distinct_bundles(tmp_path: Path) -> None:
    catalog = _export_catalog(np.full(12, 100), index_pages=(1, 2))
    rows = _load_export_script().export_bundles_for_catalog(
        load_phase1_prompts()[:1], catalog, out_path=tmp_path / "out.jsonl",
    )
    assert len(rows) == 8
    assert not {c["id"] for r in rows for c in r["concepts"]} & set(catalog.tag_ids[1:3])


def test_complete_raw_payload_stop_and_retry_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, dict[str, Any], dict[str, str]]] = []
    choices: list[dict[str, Any]] = []

    def post(self: httpx.Client, url: str, **kwargs: Any) -> httpx.Response:
        seen.append((url, kwargs["json"], kwargs["headers"]))
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [choices.pop(0)] if choices else [],
                "usage": {"prompt_tokens": 100, "completion_tokens": 7},
            },
        )

    monkeypatch.setattr(httpx.Client, "post", post)
    monkeypatch.setenv("BASE_KEY", "base-secret")
    client = IdeationLLMClient(
        "http://base-host:8402/v1", "Qwen3-8B-Base", api_key_env="BASE_KEY",
        temperature=0.9, top_p=0.95, top_k=40, min_p=0.05, max_tokens=300,
        max_retries=2, retry_backoff_s=0.0,
    )

    # A truncated first attempt is retried and still charged.
    choices[:] = [
        {"text": "runs on", "finish_reason": "length"},
        {"text": " A premise. \n", "finish_reason": "stop"},
    ]
    resp = client.complete_raw("Premise:\n", stop=["\n---"])
    assert (resp.text, resp.prompt_tokens, resp.completion_tokens) == ("A premise.", 200, 14)
    url, payload, headers = seen[0]
    assert url == "http://base-host:8402/v1/completions"
    assert headers["Authorization"] == "Bearer base-secret"
    assert payload == {
        "model": "Qwen3-8B-Base", "prompt": "Premise:\n", "temperature": 0.9, "top_p": 0.95,
        "top_k": 40, "min_p": 0.05, "max_tokens": 300, "stop": ["\n---"],
    }

    # Empty text followed by an empty choices list: both responses incurred usage.
    choices[:] = [{"text": "  ", "finish_reason": "stop"}]
    with pytest.raises(LLMRequestError) as exc_info:
        client.complete_raw("Premise:\n")
    assert exc_info.value.usage == {
        "prompt_tokens": 200, "completion_tokens": 14, "total_tokens": 214,
    }
    assert "stop" not in seen[-1][1]


def test_base_model_fewshot_prompt_is_clean_and_ends_at_target() -> None:
    prompts = load_phase1_prompts()
    seeds = {p.seed_text for p in prompts}
    assert not seeds & {seed for seed, _, _ in BASE_MODEL_EXAMPLES}
    examples = [f"{seed} {' '.join(cons)} {premise}" for seed, cons, premise in BASE_MODEL_EXAMPLES]
    assert compute_elias_collapse(examples)["total_hits"] == 0

    texts = []
    for sample_idx in range(3):
        text, stop, meta = build_base_model_fewshot_prompt(prompts[0], sample_idx)
        assert not _WORD_LIMIT_RE.search(text)
        blocks = text.split("\n---\n")
        assert len(blocks) == 4
        assert blocks[-1].startswith(f"Story seed:\n{prompts[0].seed_text}\n\nAuthor constraints:\n- ")
        assert blocks[-1].endswith("\n\nPremise:\n")
        assert stop == [
            "\n---",
            "\nStory seed:",
            "\n\nStory seed:",
            "\nAssistant:",
            "\nUser:",
            "\n###",
        ]
        assert stop == list(BASE_MODEL_STOP)
        assert meta["arm"] == "base_model_fewshot"
        texts.append(text)
    assert len(set(texts)) == 3


@pytest.mark.parametrize("bad_reply", ["too short", "---\nStory seed:\nA different example."])
def test_base_model_fewshot_budget_failed_spend_and_pruning(tmp_path: Path, bad_reply: str) -> None:
    prompts = load_phase1_prompts()[:1]
    replies = ["First base premise about a tram conductor's umbrella.", bad_reply]
    base = MockIdeationClient(model="mock-base", raw_fn=lambda *_: replies.pop(0))
    chat = MockIdeationClient(
        json_fn=lambda *_: {"action": "ACCEPT", "selected_label": "A", "rationale": "Concrete."}
    )

    def tokens(sample_idx: int, reply: str) -> int:
        return len(build_base_model_fewshot_prompt(prompts[0], sample_idx)[0].split()) + len(reply.split())

    s0 = tokens(0, replies[0])
    failed = tokens(1, replies[1])

    def run() -> dict[str, Any]:
        return run_ideation_race(
            prompts, generator_client=chat, base_model_client=base, arms=["base_model_fewshot"],
            samples_per_prompt=4, token_budget_per_prompt=s0 + failed, out_dir=tmp_path,
            skip_sui_generis=True, skip_guardrails=True,
        )

    first = run()
    assert first["results"]["base_model_fewshot"]["token_accounting"]["total_tokens"] == s0 + failed
    spend = json.loads((tmp_path / "race_spend.jsonl").read_text())
    assert (spend["arm"], spend["sample_idx"]) == ("base_model_fewshot", 1)
    assert spend["prompt_tokens"] + spend["completion_tokens"] == failed

    # Cached s0 plus the failed s1 already reach the budget, so the restart generates nothing.
    report = run()
    assert len(base.raw_calls) == 2
    ta = report["results"]["base_model_fewshot"]["token_accounting"]
    assert (ta["n_premises"], ta["failed_generation_calls"]) == (1, 1)
    assert ta["total_tokens"] == s0 + failed
    assert ta["n_surviving_premises"] == 1
    assert ta["tokens_per_surviving_premise"] == s0 + failed
    assert len(chat.text_calls) == 1  # substance normalization only
    assert len(chat.json_calls) == 1  # pruning only

    readme = write_race_report(report, tmp_path)[1].read_text(encoding="utf-8")
    assert "**Arm D / E base model:** `mock-base`" in readme
    assert "| `base_model_fewshot` |" in readme


def test_base_model_changes_only_arm_d_hashes(tmp_path: Path) -> None:
    prompts = load_phase1_prompts()[:1]
    chat = MockIdeationClient(
        json_fn=lambda _, tag: {"premise": f"Premise for {tag}."}
        if tag.startswith("race_vs_cot")
        else {"action": "REJECT_ALL"}
    )

    def run(arms: list[str], base: MockIdeationClient | None) -> None:
        run_ideation_race(
            prompts, generator_client=chat, base_model_client=base, arms=arms,
            samples_per_prompt=1, out_dir=tmp_path, skip_sui_generis=True, skip_guardrails=True,
        )

    run(["vs_cot"], None)
    calls = len(chat.json_calls), len(chat.text_calls)
    run(["vs_cot"], MockIdeationClient(model="base-a"))
    assert (len(chat.json_calls), len(chat.text_calls)) == calls

    for model in ("base-a", "base-b"):
        base = MockIdeationClient(model=model)
        run(["vs_cot", "base_model_fewshot"], base)
        assert len(base.raw_calls) == 1  # a different base model never reuses the other's premises
    vs_cot_calls = [c for c in chat.json_calls if c["task_tag"].startswith("race_vs_cot")]
    assert len(vs_cot_calls) == 1


def test_base_model_fewshot_requires_its_own_client(tmp_path: Path) -> None:
    chat = MockIdeationClient()
    with pytest.raises(ValueError, match="requires base_model_client"):
        run_ideation_race(
            load_phase1_prompts()[:1], generator_client=chat, arms=["base_model_fewshot"],
            out_dir=tmp_path / "run",
        )
    assert not chat.raw_calls and not chat.text_calls
    with pytest.raises(SystemExit):
        cli_main(["race", "--arms", "base_model_fewshot", "--out-dir", str(tmp_path / "cli")])
    with pytest.raises(ValueError, match="Fireworks"):
        cli_main(
            ["race", "--arms", "base_model_fewshot", "--base-model", "qwen3-8b-base",
             "--base-model-url", "https://api.fireworks.ai/inference/v1",
             "--out-dir", str(tmp_path / "cli")]
        )


def test_base_model_cli_end_to_end_keeps_keys_per_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("IDEATION_API_KEY", "chat-secret")
    monkeypatch.delenv("IDEATION_BASE_MODEL_API_KEY", raising=False)
    chat_state, base_state = _MockOpenAIState(), _MockOpenAIState()
    chat_server, chat_url = _start_mock_server(chat_state)
    base_server, base_url = _start_mock_server(base_state)
    argv = [
        "race", "--base-url", chat_url, "--arms", "vs_cot", "base_model_fewshot",
        "--base-model", "qwen3-8b-base", "--limit-prompts", "1", "--samples-per-prompt", "8",
        "--token-budget-per-prompt", "350",
    ]
    try:
        out_dir = tmp_path / "separate"
        assert cli_main([*argv, "--base-model-url", base_url, "--out-dir", str(out_dir)]) == 0
        # 175 tokens per vs_cot sample and 180 per base sample: two of each reach 350.
        report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        spent = {a: r["token_accounting"]["total_tokens"] for a, r in report["results"].items()}
        assert spent == {"vs_cot": 350, "base_model_fewshot": 360}
        assert report["base_model"]["model"] == "qwen3-8b-base"
        assert report["base_model"]["temperature"] == 0.9
        assert len(base_state.raw_calls) == 2 and not base_state.chat_calls
        assert "Bearer chat-secret" not in base_state.raw_auth

        assert cli_main([*argv, "--out-dir", str(tmp_path / "shared")]) == 0
        assert set(chat_state.raw_auth) == {"Bearer chat-secret"}
    finally:
        for server in (chat_server, base_server):
            server.shutdown()
            server.server_close()


def test_key_sharing_uses_effective_origin() -> None:
    url = "https://chat-host/v1"
    assert same_origin(url, "https://CHAT-HOST:443/base")
    assert not same_origin(url, "https://chat-host:8443/base")
    assert not same_origin(url, "http://chat-host/base")


def test_shake_can_exhaust_budget_before_first_premise(tmp_path: Path) -> None:
    state = _MockOpenAIState()
    server, base_url = _start_mock_server(state)
    try:
        client = IdeationLLMClient(base_url, "qwen3-14b", embedding_model="mock-embed")
        for _ in range(2):
            report = run_ideation_race(
                load_phase1_prompts()[:1], generator_client=client,
                arms=["llm_card_shake", "vs_cot"], samples_per_prompt=6,
                token_budget_per_prompt=100, out_dir=tmp_path,
            )
            shake = report["results"]["llm_card_shake"]
            ta = shake["token_accounting"]
            assert (ta["total_tokens"], ta["n_gen_calls"], ta["n_premises"]) == (140, 1, 0)
            assert ta["exhausted_prompt_ids"] == list(shake["samples_per_prompt_by_id"])
            assert ta["tokens_per_premise"] is None
            assert ta["n_pruner_batches"] == 0
            assert shake["stage_usage"]["shake"]["total_tokens"] == 140
            assert report["results"]["vs_cot"]["token_accounting"]["total_tokens"] == 175
            assert "exhausted" in write_race_report(report, tmp_path)[1].read_text()
        assert sum("compact 3-field story concept cards" in c["messages"][0]["content"]
                   for c in state.chat_calls) == 1
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(("arm", "budget", "content", "calls"), [
    ("vs_cot", 175, "not JSON", 1),
    ("llm_card_shake", 280, "not JSON", 2),
    ("llm_card_shake", 140, '{"cards": []}', 1),
])
def test_retry_admission_charges_invalid_responses_on_restart(
    tmp_path: Path, arm: str, budget: int, content: str, calls: int,
) -> None:
    class Malformed(_MockOpenAIState):
        def handle_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
            result = super().handle_chat(payload)
            result["choices"][0]["message"]["content"] = content
            return result

    state = Malformed()
    server, base_url = _start_mock_server(state)
    try:
        client = IdeationLLMClient(base_url, "qwen3-14b", max_retries=3, retry_backoff_s=0)
        for _ in range(2):
            report = run_ideation_race(
                load_phase1_prompts()[:1], generator_client=client, arms=[arm],
                token_budget_per_prompt=budget, out_dir=tmp_path,
            )
            ta = report["results"][arm]["token_accounting"]
            assert ta["failed_generation_tokens"] == ta["total_tokens"] == budget
            assert ta["n_premises"] == 0
            assert len(state.chat_calls) == calls
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("marker", ["\nAssistant: Sure, here is another one.", "\nUser: Give me more", "\n### Next Seed"])
def test_parse_base_model_premise_strips_bleed_markers_mid_text(marker: str) -> None:
    clean = "A harbor clerk pawns the union banner to the quarry manager's wife."
    assert _parse_base_model_premise(f"  {clean}{marker}\nextra text", "test") == clean


@pytest.mark.parametrize(
    "raw",
    [
        "Assistant: A long continuation that starts with a chat role marker.",
        "User: A long continuation that starts with a user role marker.",
        "### A heading that starts immediately instead of a premise.",
        "Too short.\nAssistant: followed by a long continuation that must be stripped.",
        "Too short.\nUser: followed by a long continuation that must be stripped.",
        "Too short.\n### followed by a long heading that must be stripped.",
    ],
)
def test_parse_base_model_premise_rejects_leading_or_short_after_bleed_strip(raw: str) -> None:
    with pytest.raises(ValueError, match="Degenerate base-model premise"):
        _parse_base_model_premise(raw, "test")


def test_jepa_base_fewshot_prompt_rotates_includes_bundle_and_has_no_word_limits() -> None:
    assert DEFAULT_RACE_ARMS == ("vs_cot", "llm_card_shake", "jepa_bundle_evo")
    assert RACE_ARMS == (*DEFAULT_RACE_ARMS, "base_model_fewshot", "jepa_base_fewshot")

    prompts = load_phase1_prompts()
    seeds = {p.seed_text for p in prompts}
    assert not seeds & {seed for seed, _, _ in BASE_MODEL_EXAMPLES}
    assert len(BASE_MODEL_EXAMPLE_BUNDLES) == len(BASE_MODEL_EXAMPLES)
    fewshot_texts = [
        f"{seed} {' '.join(cons)} {' '.join(f'{t} {g}' for t, g in ex_bundle)} {premise}"
        for (seed, cons, premise), ex_bundle in zip(
            BASE_MODEL_EXAMPLES, BASE_MODEL_EXAMPLE_BUNDLES, strict=True
        )
    ]
    assert compute_elias_collapse(fewshot_texts)["total_hits"] == 0

    bundle = JEPAConceptBundle(
        prompt_id=prompts[0].prompt_id,
        bundle_index=2,
        concepts=(
            JEPAConcept(id="Main/A", term="Forged Manifest", gloss="Altered cargo weights hide a debt."),
            JEPAConcept(id="Main/B", term="Borrowed Alibi", gloss=""),
        ),
        jepa_coherence=0.612,
        raw_cooccurrence_rate=0.015,
        mean_r_k=0.28,
    )

    texts = []
    for sample_idx in range(len(BASE_MODEL_EXAMPLES)):
        text, stop, meta = build_jepa_base_fewshot_prompt(prompts[0], bundle, sample_idx)
        assert not _WORD_LIMIT_RE.search(text)
        blocks = text.split("\n---\n")
        assert len(blocks) == len(BASE_MODEL_EXAMPLES) + 1
        target = blocks[-1]
        assert target.startswith(f"Story seed:\n{prompts[0].seed_text}\n\nAuthor constraints:\n- ")
        assert "Concept bundle:\n- Forged Manifest: Altered cargo weights hide a debt.\n- Borrowed Alibi\n\nPremise:\n" in target
        assert target.endswith("\n\nPremise:\n")
        assert stop == list(BASE_MODEL_STOP)
        assert meta["arm"] == "jepa_base_fewshot"
        assert meta["sample_idx"] == sample_idx
        assert meta["bundle"]["bundle_index"] == 2
        assert meta["bundle"]["jepa_coherence"] == pytest.approx(0.612)
        assert meta["bundle"]["raw_cooccurrence_rate"] == pytest.approx(0.015)
        assert [c["term"] for c in meta["bundle"]["concepts"]] == ["Forged Manifest", "Borrowed Alibi"]
        texts.append(text)
    assert len(set(texts)) == len(BASE_MODEL_EXAMPLES)


def test_jepa_base_fewshot_validates_missing_base_model_and_bundles(tmp_path: Path) -> None:
    prompts = load_phase1_prompts()[:1]
    bundles_path = tmp_path / "jepa_bundles.jsonl"
    _write_sample_jepa_bundles(bundles_path, [prompts[0].prompt_id], n_per_prompt=2)
    chat = MockIdeationClient()
    base = MockIdeationClient(model="mock-base")

    # Missing base_model_client
    with pytest.raises(ValueError, match="requires base_model_client"):
        run_ideation_race(
            prompts, generator_client=chat, base_model_client=None,
            arms=["jepa_base_fewshot"], samples_per_prompt=2,
            jepa_bundles_path=bundles_path, out_dir=tmp_path / "no_base",
        )
    # Missing jepa_bundles_path
    with pytest.raises(BundleError, match="--jepa-bundles"):
        run_ideation_race(
            prompts, generator_client=chat, base_model_client=base,
            arms=["jepa_base_fewshot"], samples_per_prompt=2,
            jepa_bundles_path=None, out_dir=tmp_path / "no_bundles",
        )
    assert not chat.text_calls and not chat.json_calls and not base.raw_calls

    # CLI fail-fast on missing --base-model and missing --jepa-bundles
    with pytest.raises(SystemExit) as exc1:
        cli_main([
            "race", "--arms", "jepa_base_fewshot",
            "--jepa-bundles", str(bundles_path), "--out-dir", str(tmp_path / "cli_no_base"),
        ])
    assert exc1.value.code == 2
    with pytest.raises(SystemExit) as exc2:
        cli_main([
            "race", "--arms", "jepa_base_fewshot",
            "--base-model", "mock-base", "--out-dir", str(tmp_path / "cli_no_bundles"),
        ])
    assert exc2.value.code == 2


def test_jepa_base_fewshot_budget_failed_spend_resume_and_report(tmp_path: Path) -> None:
    prompts = load_phase1_prompts()[:1]
    bundles_path = tmp_path / "jepa_bundles.jsonl"
    _write_sample_jepa_bundles(bundles_path, [prompts[0].prompt_id], n_per_prompt=3)
    bundles = load_jepa_bundles(bundles_path)[prompts[0].prompt_id]

    replies = [
        "First JEPA base premise about a harbor tariff ledger and borrowed alibi.\nAssistant: ignored bleed",
        "### Degenerate heading only",
    ]
    base = MockIdeationClient(model="mock-base", raw_fn=lambda *_: replies.pop(0))
    chat = MockIdeationClient(
        json_fn=lambda *_: {"action": "ACCEPT", "selected_label": "A", "rationale": "Concrete."}
    )

    def tokens(sample_idx: int, reply: str) -> int:
        prompt_text = build_jepa_base_fewshot_prompt(prompts[0], bundles[sample_idx], sample_idx)[0]
        return len(prompt_text.split()) + len(reply.split())

    s0 = tokens(0, replies[0])
    failed = tokens(1, replies[1])

    def run() -> dict[str, Any]:
        return run_ideation_race(
            prompts, generator_client=chat, base_model_client=base,
            arms=["jepa_base_fewshot"], samples_per_prompt=3,
            token_budget_per_prompt=s0 + failed, jepa_bundles_path=bundles_path,
            out_dir=tmp_path / "run", skip_sui_generis=True, skip_guardrails=True,
        )

    first = run()
    assert first["results"]["jepa_base_fewshot"]["token_accounting"]["total_tokens"] == s0 + failed
    spend = json.loads((tmp_path / "run" / "race_spend.jsonl").read_text(encoding="utf-8"))
    assert (spend["arm"], spend["stage"], spend["sample_idx"]) == (
        "jepa_base_fewshot", "race_jepa_base_fewshot", 1,
    )
    assert spend["prompt_tokens"] + spend["completion_tokens"] == failed

    # Resume: zero new calls on base or chat clients
    base_calls_before = len(base.raw_calls)
    chat_text_before = len(chat.text_calls)
    chat_json_before = len(chat.json_calls)
    resumed = run()
    assert len(base.raw_calls) == base_calls_before == 2
    assert len(chat.text_calls) == chat_text_before == 1
    assert len(chat.json_calls) == chat_json_before == 1

    res_e = resumed["results"]["jepa_base_fewshot"]
    ta = res_e["token_accounting"]
    assert (ta["n_premises"], ta["failed_generation_calls"]) == (1, 1)
    assert ta["total_tokens"] == s0 + failed
    assert ta["n_surviving_premises"] == 1
    assert res_e["examples"][0]["premise_text"] == (
        "First JEPA base premise about a harbor tariff ledger and borrowed alibi."
    )
    assert res_e["examples"][0]["bundle"]["bundle_index"] == 0
    assert [c["term"] for c in res_e["examples"][0]["bundle"]["concepts"]] == [
        "Ledger Dispute 0-0", "Borrowed Alibi 0-0",
    ]

    json_path, md_path = write_race_report(resumed, tmp_path / "run")
    report_disk = json.loads(json_path.read_text(encoding="utf-8"))
    assert "jepa_base_fewshot" in report_disk["results"]
    readme = md_path.read_text(encoding="utf-8")
    assert "**Arm C / E JEPA bundles:**" in readme
    assert "**Arm D / E base model:** `mock-base`" in readme
    assert "| `jepa_base_fewshot` |" in readme
    assert "JEPA bundle #0 (coherence=0.450): Ledger Dispute 0-0, Borrowed Alibi 0-0" in readme


def test_default_three_arm_config_hashes_unchanged() -> None:
    """Guard against unintended cache invalidation for existing 3-arm checkpoints."""
    prompt = load_phase1_prompts()[0]
    fp = {"model": "qwen3-14b", "thinking": False, "temperature": 0.7}
    card = {"mechanism": "M", "tension": "T", "twist": "W"}
    bundle = JEPAConceptBundle(
        prompt_id=prompt.prompt_id,
        bundle_index=0,
        concepts=(
            JEPAConcept(id="Main/A", term="Term A", gloss="Gloss A."),
            JEPAConcept(id="Main/B", term="Term B", gloss=""),
        ),
    )
    vs_msgs, _ = build_vs_cot_messages(prompt, 0)
    assert compute_config_hash({
        "stage": "race_vs_cot", "generator": fp, "token_budget_per_prompt": None,
        "messages": vs_msgs,
    }) == "4afa5905fbde84be"
    assert compute_config_hash({
        "stage": "race_card_shake", "generator": fp, "round_idx": 0,
        "token_budget_per_prompt": None,
        "messages": build_card_shake_messages(prompt, n_cards=2, round_idx=0),
    }) == "88cf63d682a06c72"
    assert compute_config_hash({
        "stage": "race_card_synth", "generator": fp, "token_budget_per_prompt": None,
        "messages": build_card_synthesis_messages(prompt, card),
    }) == "b8544ee114426e47"
    assert compute_config_hash({
        "stage": "race_jepa_synth", "generator": fp, "token_budget_per_prompt": None,
        "messages": build_jepa_bundle_synthesis_messages(prompt, bundle),
    }) == "0f9ceb5b2ec42f09"
