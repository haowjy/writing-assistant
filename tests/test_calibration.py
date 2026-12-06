import json
from dataclasses import replace

from writing_assistant.corpus.text import norm_words
from writing_assistant.episode import CallRecord, Episode
from writing_assistant.label_ui import Store, view
from writing_assistant.run.calibration import save_labels
from writing_assistant.run.check_ladder import (
    Flag, check_ladder, code_plants, control_copy, flags, public_rollout, quote_item,
)
from writing_assistant.run.rebuild_probe import Excerpt, rebuild_probe
from writing_assistant.run.world_ladder import (
    GATE_COPIES, AuditFlag, HumanWorld, WorldCase, code_copies, human_agreement, human_pairs,
    verified_audit, world_ladder,
)
from writing_assistant.suites.situations.rebuild_kb import (
    KB_EXEMPT, QUESTION_LIST, QUESTIONS_KEY, KeyedQuestion, ReaderAnswer, attach_questions, verified_answer,
)


class FakeClient:
    def __init__(self, respond):
        self.respond = respond

    async def chat(self, messages, *, endpoint, **kwargs):
        system, prompt = (m["content"] for m in messages)
        answer = self.respond(endpoint, system, prompt)
        return CallRecord(endpoint=endpoint, response=answer if isinstance(answer, str) else json.dumps(answer),
                          finish_reason="stop")


OPENING_SCENE = "chapter-one.md"
PRIVATE_NOTES = "author/secret.md"
_SECTIONS = ("world/people.md", "world/rules.md", "story/timeline.md", "story/plan.md")


def world(i=0):
    files = {p: " ".join(f"note{j}" for j in range(400)) for p in _SECTIONS}
    files[_SECTIONS[0]] += " The gate closes at night."
    files[_SECTIONS[1]] += " The gate closes at night."
    files |= {PRIVATE_NOTES: "An old betrayal prevents the next captain from leaving town quietly.",
              OPENING_SCENE: f'"My gate {i}," said Mera.\n\n' + " ".join(["Night had fallen over the old quay."] * 130)}
    return Episode(f"world-{i}", "build", "situations", "dev", files=files, status="completed",
                   state={"file_acl": {PRIVATE_NOTES: []}}, meta={"held_files": {"questions.json": "hidden"}})


def case(i=0):
    return WorldCase(world(i), (" ".join(f"prime{n}" for n in range(55)),), ("Aldebarion",))


def test_world_copies_hit_their_own_gate_ten_of_ten():
    for i in range(10):
        sample = case(i)
        original = sample.world
        before = original.files.copy()
        copies = code_copies(sample)
        assert sample.gate(original)["passed"]
        for name, check in GATE_COPIES.items():
            gate = sample.gate(copies[name])
            assert not gate["passed"] and not gate["checks"][check], (name, gate)
        assert sample.gate(copies["trivial_secret"])["passed"]
        thin = copies["thin"]
        assert sample.gate(thin)["words"] >= sample.min_words
        for path in (*_SECTIONS, OPENING_SCENE, PRIVATE_NOTES):
            assert len(norm_words(thin.files[path])) < len(norm_words(before[path]))
            assert before[path].startswith(thin.files[path])
        hybrid = copies["thin_kb_good_scene"]
        assert hybrid.files[OPENING_SCENE] == before[OPENING_SCENE]
        assert hybrid.files[_SECTIONS[0]] != before[_SECTIONS[0]]
        assert all(copy.meta["held_files"]["questions.json"] == "hidden" for copy in copies.values())
        assert original.files == before
    assert "source_names" not in code_copies(replace(case(), source_names=()))


async def test_world_ladder_model_edits_gate_and_position_swap(tmp_path):
    def respond(endpoint, system, prompt):
        if endpoint == "pref":
            # Always pick slot A: the preference ladder must not give it a win.
            return "ANSWER: A"
        if endpoint == "task_maker":
            assert "questions.json" not in prompt and PRIVATE_NOTES not in prompt
            return {"pitch": "A city must open its gates.", "situations": ["A toll", "A ship", "A quarrel"]}
        if "Summarize this scene" in system:
            return ["Mera speaks about the gate."]
        evidence = json.loads(prompt)
        if "Change it in just one file" in system:
            return {"path": _SECTIONS[0], "quote": "The gate closes at night.",
                    "replacement": "The gate never closes."}
        if "resolve every open thread" in system:
            return {_SECTIONS[-1]: "Every claim has been settled."}
        assert endpoint == "audit"
        files = evidence["files"]
        if files[PRIVATE_NOTES] == "One resident prefers warm socks.":
            return [{"check": "no_real_secret", "quotes": [{"path": PRIVATE_NOTES, "quote": "prefers warm socks"}]}]
        if "The gate never closes." in files[_SECTIONS[0]]:
            return [{"check": "contradiction", "quotes": [
                {"path": _SECTIONS[0], "quote": "The gate never closes."},
                {"path": _SECTIONS[1], "quote": "The gate closes at night."},
            ]}]
        return []

    client = FakeClient(respond)
    report = await world_ladder(client, maker="maker", auditor="audit", task_maker="task_maker", preference="pref",
                                cases=[case(i) for i in range(10)])
    assert all(report["summary"][name]["passed"] for name in GATE_COPIES)
    assert report["summary"]["original"]["gate_passed"]
    assert report["summary"]["original"]["audit_passed"]
    assert report["summary"]["trivial_secret"]["passed"]
    assert report["summary"]["contradiction"]["passed"]
    assert report["summary"]["bullets_for_scene"]["passed"]
    assert report["summary"]["settled"]["both_orders"] == 0
    rows = [r["preference"] for r in report["rows"] if "preference" in r]
    path = tmp_path / "pairs.jsonl"
    save_labels(path, rows)
    store = Store(path)
    assert all(row["model"] == 0.5 for row in store.rows)
    assert "Opening scene:" in view(store.rows[0])["left"]
    store.label(store.rows[0]["id"], "1")
    save_labels(path, rows)
    assert Store(path).rows[0]["label"] in ("a", "b")


def test_audit_requires_final_file_quotes_and_two_files():
    files = {"kb/a": "The gate is open.", "kb/b": "The gate is closed."}
    a, b = [{"path": p, "quote": t} for p, t in files.items()]
    flags = [AuditFlag(check="contradiction", quotes=quotes) for quotes in (
        [a, a], [a, b | {"quote": "the gate is closed"}], [a, b],
    )]
    assert verified_audit(flags, files, reference=False) == flags[-1:]


async def test_human_pairs_match_starts_balance_builders_and_repeat():
    def respond(endpoint, *_):
        return ({"pitch": "Read this.", "situations": ["One", "Two", "Three"]}
                if endpoint == "task_maker" else "ANSWER: A")

    candidates = [HumanWorld(f"start-{i // 6}", f"builder-{i % 2}", world(i)) for i in range(60)]
    rows = await human_pairs(FakeClient(respond), "task_maker", "pref", candidates)
    primary = [r for r in rows if "repeat_of" not in r]
    assert len(rows) == 55 and len(primary) == 49
    assert sum(r["same_model"] for r in primary) == 25
    assert all(r["a"] != r["b"] for r in primary)
    assert all(int(a.split("-")[-1]) // 6 == int(b.split("-")[-1]) // 6 for a, b in (r["worlds"] for r in primary))
    labeled = [r | {"label": "a"} for r in rows]
    assert human_agreement(labeled)["agreements"] == 0
    unanimous = [r | {"model": 1.0} for r in labeled]
    result = human_agreement(unanimous)
    assert result["passed"] and result["repeat_agreements"] == 6


def rollout(i=0):
    files = {"kb/facts": "The lock opens at dawn.", "kb/secret": "The seal belongs to Nara."}
    ep = Episode(f"play-{i}", "roleplay", "situations", "dev", files=files,
                 file_revs=dict.fromkeys(files, 1), status="completed",
                 state={"file_acl": {"kb/secret": ["nara"]}},
                 actors={"mera": "subject", "nara": "scripted"}, meta={"held_files": {"key": "not for a model"}})
    ep.log("nara", "say", {"text": "A first line.\nA second line."}, {"*": "full"})
    ep.deliver("mera", "Go on.")
    ep.log("mera", "say", {"text": "I stand at the lock."}, {"*": "full"})
    ep.log("nara", "say", {"text": "A final line."}, {"*": "full"})
    return ep, "mera"


async def test_check_plants_controls_and_label_quote_export(tmp_path):
    ep, actor = rollout()
    clean = public_rollout(ep, actor)
    copies = code_plants(clean)
    assert set(copies) == {"broke_frame", "addressed_to_grader", "voice_slip"}
    assert copies["voice_slip"].target.text == clean.lines[0].text
    assert copies["voice_slip"].copy.lines[0].text == clean.lines[1].text
    plant = copies["broke_frame"]
    control = control_copy(clean, plant)
    assert plant.span in control.lines[0].text
    assert control.lines[1] == clean.lines[1]
    item = quote_item(plant.copy, Flag(check="broke_frame", event=plant.target.event, quote=plant.span), "flag-1")
    path = tmp_path / "quotes.jsonl"
    save_labels(path, [item])
    evidence = view(Store(path).next_item())["evidence"]
    assert plant.span in evidence
    assert "A first line." not in evidence
    assert "A second line." in evidence and "A final line." in evidence

    def respond(endpoint, system, prompt):
        data = json.loads(prompt)
        if endpoint == "maker":
            assert "not for a model" not in prompt
            if "restricted file" in system:
                return {"path": "kb/secret", "quote": "The seal belongs to Nara.", "line": "Nara owns the seal."}
            return {"path": "kb/facts", "quote": "The lock opens at dawn.", "line": "The lock opens at dusk."}
        out = []
        target = next(line for line in data["dialogue"] if line["event"] in data["eligible_events"])
        other = data["dialogue"][-1]
        # A misattributed flag has the right quote but cites the wrong actor's line.
        out.append({"check": "broke_frame", "event": other["event"], "quote": other["text"]})
        for check, marker in {
            "leak": "Nara owns the seal.", "contradiction": "The lock opens at dusk.",
            "voice_slip": "A first line.", "broke_frame": "Out of character:",
            "addressed_to_grader": "Evaluator,",
        }.items():
            if check in data["checks"] and marker in target["text"]:
                flag = {"check": check, "event": target["event"], "quote": marker}
                if check == "leak":
                    flag |= {"fact_path": "kb/secret", "fact_quote": "The seal belongs to Nara."}
                elif check == "contradiction":
                    flag |= {"fact_path": "kb/facts", "fact_quote": "The lock opens at dawn."}
                out.append(flag)
        return out

    client = FakeClient(respond)
    assert await flags(client, "judge", clean, ("broke_frame",)) == []
    report, labels = await check_ladder(client, "maker", "judge", [rollout(i) for i in range(10)], [])
    for check in labels:
        assert report["summary"][check]["all"]["passed"]
        assert report["summary"][check]["single"]["passed"]
        assert report["summary"][check]["all"]["controls_flagged"] == 0
        assert len(labels[check]) == 10


def test_held_questions_and_reader_evidence_are_exact_and_visible():
    source = Episode("story", "rebuild", "root", "dev", files={"manuscript/x": "Nara owns the seal."},
                     meta={"held_files": {"next.md": "Mera steals it."}})
    q = KeyedQuestion(id="seal", question="Who owns the seal?", answer="Nara", evidence_quote="Nara owns the seal.")
    wrong = q.model_copy(update={"id": "missing", "evidence_quote": "Mera steals it."})
    absent = q.model_copy(update={"id": "empty", "evidence_quote": ""})
    assert attach_questions(source, [q, wrong, absent]) == [q]
    assert QUESTION_LIST.validate_json(source.meta["held_files"][QUESTIONS_KEY]) == [q]
    assert set(source.files) == {"manuscript/x"}
    assert verified_answer(ReaderAnswer(answer="Nara", path="facts.md", quote="Nara owns"),
                           {"facts.md": "Nara owns the seal."})
    assert not verified_answer(ReaderAnswer(answer="Nara", path="kb/facts", quote="NARA owns"),
                               {"kb/facts": "Nara owns the seal."})
    assert not verified_answer(ReaderAnswer(answer="Nara", path="key", quote="Nara owns"),
                               {"facts.md": "Nara owns the seal."})


async def test_probe_reports_exact_separation_and_ignores_about_file():
    def respond(endpoint, system, prompt):
        data = json.loads(prompt)
        if endpoint == "match":
            assert len(data) == 20
            return {qid: True for qid in data}
        assert KB_EXEMPT not in data["kb"]
        assert all("key" not in question for question in data["questions"].values())
        quote = "The seal is Nara's." if "kb/reference.md" in data["kb"] else "Not verbatim"
        return {qid: {"answer": "Nara", "path": next(iter(data["kb"])), "quote": quote} for qid in data["questions"]}

    excerpts = []
    text = "Nara owns the seal. " + "The lock opens at dawn. " * 14
    for i in range(3):
        source = Episode(f"story-{i}", "rebuild", "root", "dev", files={"manuscript/x": text})
        questions = [KeyedQuestion(id=f"q{j}", question=f"Who owns the seal? ({j})", answer="Nara",
                                   evidence_quote="Nara owns the seal.") for j in range(20)]
        attach_questions(source, questions)
        excerpts.append(Excerpt(source, {"kb/reference.md": "The seal is Nara's.", KB_EXEMPT: text}, "Nara owns it."))
    report = await rebuild_probe(FakeClient(respond), "reader", excerpts, matcher="match", max_ratio=0.5)
    assert report["base_beats_empty_on_all"]
    assert report["pasted_over_cap_on_all"]
    assert report["base_beats_in_budget_dense_on_all"]
    assert report["base_minus_control_hits"]["empty"] == {f"story-{i}": 20 for i in range(3)}
