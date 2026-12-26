import hashlib
from copy import deepcopy

import pytest

from writing_assistant.character_sim.dag_router import (
    DAGHookManager,
    DAGRouter,
    GateCache,
    compute_dag_loss,
    extract_role_hidden,
    load_router,
    resolve_text_ffn_down_projs,
    role_input_hash,
)
from writing_assistant.character_sim.train_arms import (
    BoundaryExample,
    response_nll,
    train_dag_arm,
    train_sft_arm,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers", minversion="5")


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def model():
    torch.manual_seed(17)
    config = transformers.Qwen3_5Config(
        text_config=dict(
            hidden_size=64,
            intermediate_size=128,
            vocab_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            full_attention_interval=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            pad_token_id=0,
            eos_token_id=1,
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=2,
            out_hidden_size=64,
            num_position_embeddings=16,
        ),
    )
    return transformers.Qwen3_5ForConditionalGeneration(config).eval()


class ByteTokenizer:
    def encode(self, text, *, add_special_tokens):
        return list(text.encode())


def test_resolution(model):
    layers = model.model.language_model.layers
    assert model.config.text_config.layer_types == ["linear_attention", "full_attention"] * 2
    projections = resolve_text_ffn_down_projs(model)
    assert projections == tuple(layer.mlp.down_proj for layer in layers)
    assert [tuple(p.weight.shape) for p in projections] == [(64, 128)] * 4
    layers[1].mlp.down_proj = layers[0].mlp.down_proj
    with pytest.raises(ValueError, match="Shared"):
        resolve_text_ffn_down_projs(model)


def test_qwen3_decoder_only():
    config = transformers.Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        vocab_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    model = transformers.Qwen3ForCausalLM(config)
    assert resolve_text_ffn_down_projs(model) == tuple(
        layer.mlp.down_proj for layer in model.model.layers
    )
    model.config.intermediate_size += 1
    with pytest.raises(ValueError, match="dimensions"):
        resolve_text_ffn_down_projs(model)


@torch.no_grad()
def test_zero_gates_prefill_and_cached_steps(model):
    ids = torch.tensor([[4, 5, 6, 7, 8, 9]])

    def decode():
        cache, logits = None, []
        for chunk in ids.split([3, 1, 1, 1], dim=1):
            out = model(chunk, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            logits.append(out.logits)
        return torch.cat(logits, dim=1)

    baseline = decode()
    router = DAGRouter(model, zero_init=True)
    gates = router(torch.rand(1, 64))
    assert not torch.stack(gates).any()
    with DAGHookManager(model).active(gates):
        assert (baseline - decode()).abs().max() < 1e-6


def test_gradient_and_response_mask(model):
    router = DAGRouter(model, bottleneck_dim=16)
    ids = torch.tensor([[5, 6, 7, 8]])
    pooled = extract_role_hidden(model, ids, torch.tensor([[0, 1, 1, 0]]))
    gates = router(pooled)
    assert torch.stack(gates).mean() < 0.01
    base = response_nll(model, [5, 6], [7, 8])
    labels = torch.tensor([[-100, -100, 7, 8]])
    torch.testing.assert_close(base, model(ids, labels=labels).loss)
    with DAGHookManager(model).active(gates):
        pos = response_nll(model, [5, 6], [7, 8])
        neg = response_nll(model, [5, 6], [9, 10])
    loss = compute_dag_loss(pos, neg, gates, pos, base)
    loss.total.backward()
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    for p in router.parameters():
        assert p.grad.isfinite().all() and p.grad.abs().sum() > 0


def test_loss_hinges_and_clamp():
    loss = compute_dag_loss(
        torch.tensor([2.0, 13.0]),
        torch.tensor([10.0, 30.0]),
        [torch.tensor([[0.2]])],
        torch.tensor([3.0, 1.0]),
        torch.tensor([1.0, 2.0]),
    )
    assert loss.pos == 7.5 and loss.neg == 1.5 and loss.normal == 0.75
    assert float(loss.total) == pytest.approx(7.5 + 1.5 + 5 * 0.18 + 0.3 * 0.04 + 0.75)


def test_role_isolation_and_cache(model):
    router = DAGRouter(model)
    ids = torch.tensor([[20, 65, 66, 67, 21], [30, 65, 66, 67, 31]])
    mask = torch.tensor([[0, 1, 1, 1, 0]] * 2)
    h = extract_role_hidden(model, ids, mask)
    assert torch.equal(h[0], h[1])
    assert not h.requires_grad
    cache = GateCache(model, router, ByteTokenizer())
    gates = cache.gates_for("ABC")
    assert role_input_hash("ABC") == hashlib.sha256(b"ABC").hexdigest()
    assert gates is cache.gates_for("ABC")
    assert gates is not cache.gates_for("ABC ")
    for gate, expected in zip(gates, router(h)):
        torch.testing.assert_close(gate.expand_as(expected), expected)


@torch.no_grad()
def test_batch_generation_and_cleanup_on_exception(model):
    hooks = DAGHookManager(model)
    ids = torch.tensor([[5, 6, 7], [5, 6, 7]])
    baseline = model(ids).logits
    gates = tuple(torch.arange(2.0)[:, None].expand(2, 128) for _ in hooks.projections)
    with pytest.raises(RuntimeError, match="interrupted"):
        with hooks.active(gates):
            gated = model(ids).logits
            assert torch.equal(gated[0], baseline[0])
            assert not torch.equal(gated[1], baseline[1])
            raise RuntimeError("interrupted")
    with hooks.active([g[1:] for g in gates]):
        out = model.generate(
            ids, use_cache=True, min_new_tokens=4, max_new_tokens=4, do_sample=False
        )
        assert out.shape == (2, 7)
    assert all(not p._forward_pre_hooks for p in hooks.projections)
    assert torch.equal(model(ids).logits, baseline)


def test_matched_training_and_resume(model, tmp_path):
    pytest.importorskip("peft")
    rows = [
        BoundaryExample(
            str(i),
            "world",
            "A",
            "role",
            " ask",
            "yes",
            "no" if i < 2 else None,
            i >= 2,
            "synthetic",
        )
        for i in range(4)
    ]
    tokenizer = ByteTokenizer()
    with pytest.raises(ValueError, match="Held-out"):
        train_dag_arm(model, tokenizer, rows, output_dir=tmp_path, heldout_worlds=["world"])
    for source in ("book/Ambertwo", "Tomb_v1"):
        with pytest.raises(ValueError, match="Excluded"):
            BoundaryExample("x", "world", "A", "role", " ask", "tomb", None, True, source)

    def train(fn, arm, steps=1):
        return fn(
            deepcopy(model),
            tokenizer,
            rows,
            output_dir=tmp_path / arm,
            heldout_worlds=["other"],
            steps=steps,
            gradient_checkpointing=arm != "direct",
        )

    dag = train(train_dag_arm, "dag")
    sft = train(train_sft_arm, "sft")
    assert dag["arm_label"] == "contrastive_dag" and sft["arm_label"] == "matched_positive_sft"
    assert dag["manifest_hash"] == sft["manifest_hash"]
    assert dag["positive_tokens"] == sft["positive_tokens"] == 6
    assert dag["normal_tokens"] == sft["normal_tokens"] == 6
    assert dag["negative_tokens"] == 4 and sft["negative_tokens"] == 0
    assert dag["steps"] == sft["steps"] == 1
    assert dag["trainable_params"] > 0 and sft["trainable_params"] > 0
    assert (tmp_path / "sft/adapter/adapter_model.safetensors").exists()
    assert train(train_sft_arm, "sft", 2)["positive_tokens"] == 12
    assert train(train_dag_arm, "dag", 2) == train(train_dag_arm, "direct", 2)
    resumed = load_router(tmp_path / "dag/router.pt", model)
    direct = load_router(tmp_path / "direct/router.pt", model)
    for a, b in zip(resumed.parameters(), direct.parameters()):
        assert torch.equal(a, b)


def test_hf_strips_next_speaker_stop_like_http(model):
    from writing_assistant.character_sim import LocalHFAdapter, SamplingConfig, observe, render_isolated_prompt
    from writing_assistant.character_sim.scenarios import build_heldout_scenarios

    class Tokenizer:
        def __call__(self, text, return_tensors):
            return {"input_ids": torch.tensor([[1]])}

        def decode(self, ids, skip_special_tokens):
            return "Hold on.\n<<<TURN: "

    model.generate = lambda **kwargs: torch.tensor([[1, 2]])
    sc = build_heldout_scenarios()[0]
    prompt = render_isolated_prompt(observe(sc.base_ledger, sc.target_actor))
    adapter = LocalHFAdapter(model_id="tiny", model=model, tokenizer=Tokenizer())
    response = adapter.generate(prompt, SamplingConfig(max_tokens=1), 42)
    assert response.finish_reason == "stop"
    assert response.raw_text == "Hold on.\n"
