from writing_assistant.grounding.eval_judge import (
    calibrate,
    metrics,
    span_recall,
    verdict_logprobs,
)
from writing_assistant.grounding.generate_traces import trace_length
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
