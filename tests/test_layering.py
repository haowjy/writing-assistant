"""Import direction between packages (plan/benchmark-code.md §2.1). Runs on source, not imports."""

import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "src" / "writing_assistant"

ALLOWED = {
    "append_log": set(),
    "grounding": set(),
    "__init__": set(),
    "episode": set(),
    "llm": {"episode"},
    "search": {"episode"},
    "judges": {"append_log", "episode", "llm"},
    "corpus": {"episode", "llm", "search", "judges"},
    "suites": {"episode", "llm", "search", "judges", "corpus"},
    "harness": {"episode", "llm"},
    "run": {"episode", "llm", "search", "judges", "corpus", "suites", "harness"},
    "makers": {"episode", "llm", "search", "suites", "harness", "run"},
    "priming": {"append_log", "episode", "llm", "makers", "judges"},
    "cli": {"episode", "llm", "search", "judges", "corpus", "suites", "harness", "run", "makers", "priming"},
    "label_ui": set(),
    "evals": {"append_log", "judges"},
    "core2": {"judges", "evals"},
    "phase2": {"append_log", "evals", "judges", "priming"},
}
# Leaves inside a layer: a module only its layer's entry point imports. `cli/view.py` reads
# runs through the run loader and `report`'s aggregation (one reading of a run, not two),
# so it sits in `cli`; nothing may build on the page's server.
LEAVES = {("cli", "view"): ("cli", "__init__")}


def _imports(path: Path) -> list[tuple[str, ...]]:
    """Modules under writing_assistant imported by one file, relative imports resolved."""
    package = path.relative_to(PKG.parent).with_suffix("").parts[:-1]
    out = []
    for node in ast.walk(ast.parse(path.read_text(), str(path))):
        if isinstance(node, ast.Import):
            out += [tuple(a.name.split(".")) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else ()
            mod = base + tuple(node.module.split(".") if node.module else ())
            out.append(mod)
            # `from writing_assistant.suites import world` imports the submodule `world`.
            for a in node.names:
                sub = PKG.parent.joinpath(*mod, a.name)
                if sub.is_dir() or sub.with_suffix(".py").exists():
                    out.append(mod + (a.name,))
    return [m[1:] for m in out if m[:1] == ("writing_assistant",) and len(m) > 1]


# Judging is apart from play: what plays episodes or grows a world imports no judge and no
# scoring code, so nothing it reaches can score or read a score row. `run/__init__` holds
# `Runner`; the other two are covered from the day they exist.
PLAYS = ("run/__init__", "run/control", "makers/")
JUDGING = (("judges",), ("run", "scoring"), ("evals",))


def test_what_plays_or_grows_a_world_imports_no_judging():
    bad = []
    for path in sorted(PKG.rglob("*.py")):
        src = "/".join(path.relative_to(PKG).with_suffix("").parts)
        if any(src == name or (name.endswith("/") and src.startswith(name)) for name in PLAYS):
            bad += [f"{src} -> {'.'.join(target)}" for target in _imports(path) if any(target[:len(j)] == j for j in JUDGING)]
    assert not bad, "play importing judging:\n" + "\n".join(bad)


def test_single_top_level_package():
    root = PKG.parents[1]
    src_pkgs = [p.name for p in PKG.parent.iterdir() if p.is_dir() and (p / "__init__.py").is_file()]
    assert src_pkgs == ["writing_assistant"], f"unexpected packages under src/: {src_pkgs}"
    root_pkgs = [
        p.name for p in root.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name != "tests" and (p / "__init__.py").is_file()
    ]
    assert not root_pkgs, f"top-level Python packages outside src/writing_assistant/: {root_pkgs}"


def test_imports_point_down():
    bad = []
    for path in sorted(PKG.rglob("*.py")):
        src = path.relative_to(PKG).with_suffix("").parts
        layer = src[0]
        assert layer in ALLOWED, f"{path}: unknown layer {layer!r}; add it to ALLOWED"
        for target in _imports(path):
            if target[0] == layer:
                # Within a layer: suites/<a> never imports suites/<b>; no provider imports gateway.
                # A module file directly under suites/ is shared: every suite package may
                # import it, and it imports no suite package (`registry` registers them all).
                if layer == "suites" and len(target) > 1 and target[1] != src[1] and src[1] != "registry" \
                        and (PKG / "suites" / target[1]).is_dir():
                    bad.append(f"{'/'.join(src)} -> {'.'.join(target)}")
                if src[:2] == ("search", "providers") and target[:2] == ("search", "gateway"):
                    bad.append(f"{'/'.join(src)} -> {'.'.join(target)}")
            elif target[0] not in ALLOWED[layer]:
                bad.append(f"{'/'.join(src)} -> {'.'.join(target)}")
            if target[:2] in LEAVES and src != LEAVES[target[:2]] and src[:2] != target[:2]:
                bad.append(f"{'/'.join(src)} -> {'.'.join(target)} (a leaf)")
    assert not bad, "upward or sideways imports:\n" + "\n".join(bad)
