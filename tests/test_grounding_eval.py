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
    assert verdict_logprobs(content, "A") == (-0.1, -5.0, True)
    assert verdict_logprobs(None, "B") == (None, None, False)


def test_calibration_and_swaps():
    a = {"verdict": "A", "think": "lost key"}
    b = {"verdict": "B", "think": "key"}
    pair = {"bucket": "test", "meta": {"corrupted_span": "lost key"}}
    rows = [
        {"pair": pair, "f": a, "r": b, "score_available": True, "delta_ab": 1},
        {"pair": pair, "f": a, "r": a, "score_available": True, "delta_ab": 0},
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
                return "<think>unrelated guess</think>\nVerdict: A", None, "stop"
            verdict = (
                "B"
                if "The better-grounded passage is B." in messages[-1]["content"]
                else "A"
            )
            return (
                f"<think>{rat_think_by_verdict[verdict]}</think>\nVerdict: {verdict}",
                None,
                "stop",
            )

        return req, seen

    # Rescues pair with hint-free messages and trace_source="rationalized"
    req, seen = make_request(
        {
            "A": "Passage B wrongly says unlocked the door with the key.",
            "B": "Passage A wrongly says unlocked the door with the key.",
        }
    )
    examples = sample_pair(
        pair,
        "armA_plain_cot",
        req,
        k=1,
        tokenizer=Characters(),
        rationalize_misses=True,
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


def test_verdict_not_in_reasoning():
    from writing_assistant.grounding.prompts import parse_cot_response

    for text in (
        "<think>Verdict: B.</think>\nVer",
        "Verdict: B.</think>\nVer",
        "I compared A and B.",
    ):
        assert parse_cot_response(text)["verdict"] is None


def test_missing_scores():
    from writing_assistant.grounding.eval_judge import evaluate

    token = {"token": "A", "top_logprobs": {"A": -0.1}}
    assert verdict_logprobs([token], "A") == (None, None, False)
    token["ab_logprobs"] = {"A": -0.1, "B": -42}
    assert verdict_logprobs([token], "A") == (-0.1, -42, True)
    pair = {
        "pair_id": "p",
        "bucket": "test",
        "context": "",
        "chosen": "x",
        "rejected": "y",
        "meta": {},
    }
    answers = iter([("Verdict: A", [token], "length"), ("Verdict: B", [], "stop")])
    rows = evaluate([pair], "armA_plain_cot", lambda *a, **kw: next(answers))
    assert rows[0]["score_available"] is False
    assert calibrate(rows) == (None, None)
    m = metrics(rows, 1, 0.4)
    assert m["before"] is m["after"] is None
    assert m["balanced_accuracy"] == 1 and m["invalid_rate"] == 0
    assert m["length_truncated_rate"] == 0.5


def test_versioned_cache(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from writing_assistant.grounding import eval_judge as judge

    req = judge.Requests(
        SimpleNamespace(
            out=tmp_path, backend="local", model="fake", adapter=None, base_url=""
        )
    )
    req.local = lambda *a, **kw: ("A", [], "stop")
    req([], thinking=False, limit=1)
    monkeypatch.setattr(judge, "SCORE_VERSION", "changed")
    req([], thinking=False, limit=1)
    assert len(req.index) == 2


def test_strict_post_think():
    from writing_assistant.grounding.prompts import parse_cot_response

    for suffix in ("Verdict: A or B?", "Verdict: B\nVerdict: A", "Verdict: B\nVer"):
        assert parse_cot_response("<think>x</think>" + suffix)["verdict"] is None


def test_claim_tie_and_invalid():
    from writing_assistant.grounding.eval_judge import evaluate

    pair = {"pair_id": "x", "bucket": "test", "context": "", "chosen": "x", "rejected": "y", "meta": {}}
    replies = iter(['[{"status":"neutral"}]'] * 4 + ["[]", "[]"])
    rows = evaluate([pair], "armC_claim_verify", lambda *a, **kw: (next(replies), [], "stop"))
    result = metrics(rows, None, None)
    assert result["invalid_rate"] == result["tie_rate"] == 0.5


def test_local_verdict_token_ids():
    from writing_assistant.grounding.eval_judge import _verdict_token_ids

    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            return [{"A": 32, "B": 33, " A": 362, " B": 425}[text]]

    select = _verdict_token_ids(Tokenizer())
    assert select("A") == select("B") == [32, 33]
    assert select(" A") == select(" B") == [362, 425]
