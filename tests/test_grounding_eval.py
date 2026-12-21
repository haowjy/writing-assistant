from writing_assistant.grounding.eval_judge import (
    calibrate,
    metrics,
    span_recall,
    verdict_logprobs,
)
from writing_assistant.grounding.generate_traces import sample_pair, trace_length
from writing_assistant.grounding.train_cot_judge import encode_example


class Characters:
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"] + "\nassistant\n"

    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, tokens):
        return bytes(tokens).decode()


def test_verdict_position():
    content = [
        {"token": " A", "top_logprobs": {" A": -0.9, " B": -0.7}},
        {"token": "Verdict:"},
        {
            "token": " A",
            "top_logprobs": [
                {"token": " A", "logprob": -0.1},
                {"token": " B", "logprob": -5.0},
            ],
        },
        {"token": "."},
    ]
    assert verdict_logprobs(content, "A") == (-0.1, -5.0)
    assert verdict_logprobs(None, "B") == (0, 1)


def test_calibration_and_swaps():
    a = {"verdict": "A", "think": "lost key"}
    b = {"verdict": "B", "think": "key"}
    pair = {"bucket": "test", "meta": {"corrupted_span": "lost key"}}
    rows = [
        {"pair": pair, "f": a, "r": b, "delta_ab": 1},
        {"pair": pair, "f": a, "r": a, "delta_ab": 0},
    ]
    temperature, tau = calibrate(rows)
    m = metrics(rows, temperature, tau)
    assert m["balanced_accuracy"] == 0.75 and m["swap_consistency"] == 0.5
    assert temperature < 1 and m["after"]["brier"] < m["before"]["brier"]
    assert span_recall(b["think"], pair["meta"]) == 0.5
    clean = dict(rows[0], pair=dict(pair, bucket="clean_human_fp"))
    t, tau = calibrate(rows + [clean])
    assert metrics([clean], t, tau)["veto_fp"] == 0


def test_filter():
    def check(think, verdict="A"):
        return trace_length(
            f"<think>{think}</think>\nVerdict: {verdict}",
            "A",
            {"corrupted_span": "lost key"},
            Characters(),
        )

    assert check("lost key") == 8
    assert check("lost key", "B") is None
    assert check("lost key" * 50) is None
    assert check("lost key: trauma response") is None
    assert check("unrelated") is None


def test_completion_mask():
    raw = "<think>lost key</think>\nVerdict: A"
    messages = [
        {"role": "user", "content": "Compare"},
        {"role": "assistant", "content": raw},
    ]
    example = encode_example(Characters(), messages)
    assert example["labels"] == [-100] * len("Compare\nassistant\n") + list(
        raw.encode()
    )
    assert example["input_ids"][-len(raw) :] == list(raw.encode())


def test_rationalize_misses():
    pair = {
        "pair_id": "p1",
        "group_id": "g1",
        "bucket": "cf_knowledge_leak",
        "pillar": "knowledge",
        "source": "cf",
        "context": "Mara left the key in the desk.",
        "chosen": "Mara reached into her empty pocket.",
        "rejected": "Mara unlocked the door with the key.",
        "meta": {"corrupted_span": "unlocked the door with the key"},
    }

    def make_request(rat_think_by_verdict):
        seen = []

        def req(messages, *, thinking, limit, temperature, sample):
            seen.append((sample, messages[-1]["content"]))
            if sample != "rat":
                return "<think>unrelated guess</think>\nVerdict: A", None
            verdict = "B" if "The better-grounded passage is B." in messages[-1]["content"] else "A"
            return f"<think>{rat_think_by_verdict[verdict]}</think>\nVerdict: {verdict}", None

        return req, seen

    # Rescues pair with hint-free messages and trace_source="rationalized"
    req, seen = make_request(
        {
            "A": "Passage B wrongly says unlocked the door with the key.",
            "B": "Passage A wrongly says unlocked the door with the key.",
        }
    )
    examples = sample_pair(
        pair, "armA_plain_cot", req, k=1, tokenizer=Characters(), rationalize_misses=True
    )
    assert len(examples) == 2
    assert [s for s, _ in seen] == [0, "rat", 0, "rat"]
    for ex in examples:
        assert ex["meta"]["trace_source"] == "rationalized"
        user_content = ex["messages"][-2]["content"]
        assert "Private guidance" not in user_content
        assert "better-grounded passage" not in user_content

    # Rejects rationalized trace that leaks "hint" or "ground truth"
    for leaked in (
        "Based on the hint, unlocked the door with the key.",
        "The ground truth says unlocked the door with the key.",
    ):
        req_leak, _ = make_request(
            {
                "A": leaked,
                "B": "Passage A wrongly says unlocked the door with the key.",
            }
        )
        assert (
            sample_pair(
                pair,
                "armA_plain_cot",
                req_leak,
                k=1,
                tokenizer=Characters(),
                rationalize_misses=True,
            )
            == []
        )
