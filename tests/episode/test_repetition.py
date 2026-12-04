import pytest

from writing_assistant.episode.repetition import repetition_loop


@pytest.mark.parametrize("text", [
    "She checked the latch at the back of the shop. " * 3,
    "Check the plan. " * 14,
    "one " * 48,
    (" ".join(f"word{i}" for i in range(80)) + " ") * 3,
    ("Carla folded the letter and stared at the harbour. On the quay, a crew threw the black ropes "
     "into the water before anyone could stop them.\n\n") * 2,
])
def test_stuck_text_in_either_channel(text):
    for channels in [(text, ""), ("", text)]:
        metrics = repetition_loop(*channels)
        assert metrics["loop_count"] == 1
        assert 0.4 <= metrics["penalty"] == metrics["severity"] <= 1


def test_anaphora_and_dialogue_are_not_loops():
    text = ('"No, no, no." She pressed her hand to the glass. '
            'I remember how the water carried the boats. I remember how the water caught the fire. '
            'I remember how the water kept the bodies. '
            '"Are you sure?" he said. "Are you sure?" She looked away.')
    assert repetition_loop(text, text) == {"loop_count": 0, "severity": 0, "penalty": 0}
