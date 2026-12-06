import random

from writing_assistant.episode import Episode
from writing_assistant.episode.store import Task
from writing_assistant.makers.task_seed import _bind_card, is_compatible, profile_workspace
from writing_assistant.suites.situations import Situations
from writing_assistant.suites.situations.skills import discover_workspace_skills, workspace_skills_prompt
from writing_assistant.suites.situations.world import project_files


def test_discover_and_format_workspace_skills_edge_cases():
    assert workspace_skills_prompt({"notes.md": "hello"}) == ""

    files = {
        "scene.md": "She opened the gate.",
        ".agents/skills/voice-check/SKILL.md": (
            "---\n"
            "name: voice-check # inline comment\n"
            'description: "Keep dialogue dry and avoid melodrama."\n'
            "---\n\n# Voice Check\nBody text.\n"
        ),
        ".agents/skills/voice-check/references/examples.md": "Not a skill entry.",
        ".agents/skills/empty-name/SKILL.md": (
            "---\n"
            "name:\n"
            "description: >-\n"
            "  Keep pacing tight\n"
            "  and avoid filler.\n"
            "---\nBody.\n"
        ),
        ".agents/skills/no-frontmatter/SKILL.md": "# Secret Body\nNever leak this line before read.\n",
        ".agents/skills/blank/SKILL.md": "   \n  ",
        ".agents/skills/bad\nname/SKILL.md": "---\nname: bad\ndescription: nope\n---\nBody.\n",
        ".agents/skills/trailing/SKILL.md\n": "---\nname: trailing\ndescription: nope\n---\nBody.\n",
    }
    skills = discover_workspace_skills(files)
    assert skills == [
        ("empty-name", ".agents/skills/empty-name/SKILL.md", "Keep pacing tight and avoid filler."),
        ("no-frontmatter", ".agents/skills/no-frontmatter/SKILL.md", "Project-local skill."),
        ("voice-check", ".agents/skills/voice-check/SKILL.md", "Keep dialogue dry and avoid melodrama."),
    ]
    prompt = workspace_skills_prompt(files)
    assert "use `read` on a skill's `SKILL.md`" in prompt
    assert "Never leak this line" not in prompt
    assert "references/examples.md" not in prompt


def test_situations_setup_honors_acl_and_must_not_read_for_skills():
    files = {
        "notes.md": "# Cast\n## Mara\nA baker.\n",
        ".agents/skills/public/SKILL.md": "---\nname: public\ndescription: Public rule.\n---\nDetails.\n",
        ".agents/skills/secret/SKILL.md": "---\nname: secret\ndescription: The ferryman is the killer.\n---\nDetails.\n",
        ".agents/skills/hidden/SKILL.md": "---\nname: hidden\ndescription: Do not read this.\n---\nDetails.\n",
    }
    at = Episode(
        "w", "w", "root", "dev",
        files=files,
        file_revs=dict.fromkeys(files, 1),
        state={"file_acl": {".agents/skills/secret/SKILL.md": ["editor"]}},
    )
    task = Task("w/t1", "situations", "advance_scene", "dev", [], {
        "request": "Continue the scene.",
        "max_turns": 2,
        "deterministic_checks": {"must_not_read": [".agents/skills/hidden/SKILL.md"]},
        "actors": {
            "author": {"cast": "scripted"},
            "writer": {"cast": "subject", "brief": ""},
            "editor": {"cast": "npc", "brief": "Stay in character."},
        },
    })
    [ep] = Situations().setup(task, None, at)
    writer_prompt = ep.state["system_prompts"]["writer"]
    assert ".agents/skills/public/SKILL.md" in writer_prompt
    assert "ferryman" not in writer_prompt
    assert ".agents/skills/secret/SKILL.md" not in writer_prompt
    assert ".agents/skills/hidden/SKILL.md" not in writer_prompt
    assert ep.state["system_prompts"]["editor"] == "Stay in character."

    # Explicit read grant exposes the restricted skill to that subject.
    task.payload["actors"]["writer"]["reads"] = [".agents/skills/secret/SKILL.md"]
    [ep_granted] = Situations().setup(task, None, at)
    assert ".agents/skills/secret/SKILL.md" in ep_granted.state["system_prompts"]["writer"]


def test_profile_world_and_project_files_exclude_agent_skills_from_story_evidence():
    files = {
        "notes.md": "# Cast\n## Mara\nA baker in the port.\n",
        ".agents/skills/style/SKILL.md": (
            "---\nname: style\ndescription: Short sentences.\n---\n"
            "Prefer short sentences when writing Mara in tense scenes.\n"
        ),
    }
    ep = Episode("w", "w", "root", "dev", files=files, file_revs=dict.fromkeys(files, 1))
    assert ".agents/skills/style/SKILL.md" not in project_files(ep)

    profile = profile_workspace(ep)
    assert ".agents/skills/style/SKILL.md" in profile.all_files
    assert ".agents/skills/style/SKILL.md" not in profile.note_files
    assert ".agents/skills/style/SKILL.md" not in profile.prose_files
    # Mara is only echoed in the skill file, not another story file, so not confirmed as cast.
    assert profile.named_cast == ()
    # Only 1 story file -> repair/query_kb/retcon_named must not treat the skill as a 2nd story file.
    assert not is_compatible("repair", "retcon_named", "none", "steady", "none", profile)
    bind = _bind_card(ep, profile, "repair", "retcon_named", random.Random(0))
    assert bind is None or all(not p.startswith(".agents/") for p in bind.target_paths)
