import hashlib
import json
import re
from collections import Counter

import pytest

from writing_assistant.judges.fiction_taxonomy import ELIAS_11_RE, STOCK_CAST_NAMES_RE
from writing_assistant.priming.judge import build_v32_contrasts as v32


def passage(request):
    target = request.validators
    person = "I" if target.get("pov") == "first_person" else "She"
    verb = "opens" if target.get("tense") == "present" else "opened"
    body = " ".join(f"{person} {verb} box number {i}." for i in range(26))
    if target.get("dialogue_density") == "high":
        body = f'“{body}”'
    return f"# Title\n\n{request.passage_id}. {body}"


def test_bank_and_offline_assembly(tmp_path):
    held = v32.HeldOut([])
    scenes = v32.build_scenes()
    rows = []
    for i, scene in enumerate(scenes):
        assert not held.overlap(scene.premise)
        assert not STOCK_CAST_NAMES_RE.search(scene.premise) and not ELIAS_11_RE.search(scene.premise)
        for request in scene.requests.values():
            assert not re.search(r"\b\d+\s*words?\b", request.prompt)
            rows.append({"passage_id": request.passage_id, "model_id": f"free-{i%2}", "text": passage(request)})
    assert len(rows) == 600
    source = tmp_path / "external.jsonl"
    v32.write_jsonl(source, rows)
    v32.write_jsonl(tmp_path / "train_pairs.jsonl", [{"base": True}] * 4728)
    out = tmp_path / "out"
    args = ["--assemble-only", "--base-dir", str(tmp_path), "--out-dir", str(out), "--passages-jsonl", str(source)]
    for flag in ("prose", "cowriter", "probe"):
        args.extend([f"--{flag}-jsonl", str(tmp_path / f"{flag}.jsonl")])
    for name in (*v32.FROZEN, "prose.jsonl", "cowriter.jsonl", "probe.jsonl"):
        (tmp_path / name).write_bytes(b'{ "text" : "Other prose." }\r\n')
    v32.main(args)
    manifest = json.loads((out / "manifest.json").read_text())
    for name in v32.FROZEN:
        data = (out / name).read_bytes()
        assert data == (tmp_path / name).read_bytes()
        assert manifest["heldout_sha256"][name] == hashlib.sha256(data).hexdigest()
    pairs = list(v32._rows(out / "v32_contrasts_only.jsonl"))
    train = list(v32._rows(out / "train_pairs.jsonl"))
    assert len(train) == 5208 and pairs == train[4728:]
    assert all(pair["chosen_model"] == pair["rejected_model"] for pair in pairs)
    assert Counter(p["category"] for p in pairs) == {"constraint": 180, "style": 180, "psychology": 120}
    assert Counter(p["chosen_variant"] for p in pairs if p["category"] == "style") == dict.fromkeys(
        v32.CWS_STYLE_PROFILES, 30
    )
    assert all(p["context"] == p["premise"] for p in pairs if p["category"] == "psychology")
    for a, b in zip(pairs[:180:2], pairs[1:180:2], strict=True):
        assert a["chosen"] == b["rejected"] and a["rejected"] == b["chosen"]
        assert "# Title" not in a["chosen"]


def test_bad_passages_and_retries():
    scene = v32.build_scenes()[0]
    left, right = scene.requests.values()
    held = v32.HeldOut([])
    held.add("Forty tired men in uniform waited for the train.")
    with pytest.raises(ValueError, match="8-gram"):
        v32.screen(passage(left) + " Tired men in uniform waited for the train.", left, held)
    with pytest.raises(ValueError, match="drafting_leak"):
        v32.screen("Draft: " + passage(left), left, held)
    with pytest.raises(ValueError, match="pov"):
        v32.screen(passage(right), left, held)
    candidates = v32.Candidates([scene], held)
    candidates.add({"passage_id": left.passage_id, "model_id": "a", "text": passage(left)})
    candidates.add({"passage_id": right.passage_id, "model_id": "b", "text": passage(right)})
    assert not candidates.match(scene, generating=False)[0]
    longer = passage(right) + " ".join(f"She folded bag {i}." for i in range(24))
    candidates.add({"passage_id": right.passage_id, "model_id": "a", "text": longer})
    assert not candidates.match(scene, generating=False)[0]
    candidates.add({"passage_id": right.passage_id, "model_id": "a", "text": passage(right)})
    assert len(candidates.match(scene, generating=False)[0]) == 2


async def test_generate_retry_and_resume_without_provider(tmp_path, monkeypatch):
    from argparse import Namespace

    scene = v32.build_scenes()[0]
    left, right = scene.requests.values()
    outputs = {left.prompt: iter(["Draft: try again", passage(left)]), right.prompt: iter([passage(right)])}

    async def initialize(self):
        pass

    async def sample(self, messages):
        assert self.model_id.endswith(":free")
        return next(outputs[messages[0]["content"]])

    monkeypatch.setattr(v32.InklingClient, "initialize", initialize)
    monkeypatch.setattr(v32.InklingClient, "sample_text", sample)
    args = Namespace(out_dir=tmp_path, backend="tinker", assemble_only=False,
                     passages_jsonl=[], concurrency=1, max_retries=1)
    held = v32.HeldOut([])
    rows = await v32.collect([scene], v32.Candidates([scene], held), args)
    assert len(rows) == 2
    with (tmp_path / "passages.jsonl").open("a") as f:
        f.write('{"text":')
    assert await v32.collect([scene], v32.Candidates([scene], held), args) == rows
