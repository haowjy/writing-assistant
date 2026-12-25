import json
from html import escape
from statistics import mean, median

_METRICS = {
    "joint_pass_rate": "All checks passed",
    "layer0_veto_rate": "Layer-0 veto",
    "pov_pass_rate": "POV pass",
    "tense_pass_rate": "Tense pass",
    "dialogue_pass_rate": "Dialogue pass",
    "button_para_rate": "Buttons per eligible paragraph",
    "mean_story_button_rate": "Mean button rate per story",
    "final_para_button_rate": "Stories ending on a button",
    "nli_mean_recall": "NLI anchor recall",
}
_NOTE = (
    "Only the Base Renderer saw the beats. Its best of six was selected for constraint "
    "compliance and NLI recall. Control recall is a reference, not a fair test of fidelity."
)


def summarize(rows):
    checks = [r["constraints"] for r in rows]
    buttons = [r["buttons"] for r in rows]
    words = [r["words"] for r in rows]
    return {
        "joint_pass_rate": mean(c["passed"] for c in checks),
        "layer0_veto_rate": mean(not c["layer0"]["passed"] for c in checks),
        "pov_pass_rate": mean(c["pov"]["ok"] for c in checks),
        "tense_pass_rate": mean(c["tense"]["ok"] for c in checks),
        "dialogue_pass_rate": mean(c["dialogue_density"]["ok"] for c in checks),
        "button_para_rate": sum(b["button_paras"] for b in buttons)
        / max(1, sum(b["eligible_paras"] for b in buttons)),
        "mean_story_button_rate": mean(b["button_para_rate"] for b in buttons),
        "final_para_button_rate": mean(b["final_para_button"] for b in buttons),
        "nli_mean_recall": mean(r["nli"]["mean_recall"] for r in rows),
        "word_count": {
            "min": min(words),
            "median": median(words),
            "mean": mean(words),
            "max": max(words),
        },
    }


def _story(label, row):
    c = row["constraints"]
    flags = {
        "Layer 0": c["layer0"]["passed"],
        "POV": c["pov"]["ok"],
        "Tense": c["tense"]["ok"],
        "Dialogue": c["dialogue_density"]["ok"],
    }
    badges = "".join(
        f'<span class="{"pass" if ok else "fail"}">{name} {"✓" if ok else "✕"}</span>'
        for name, ok in flags.items()
    )
    b = row["buttons"]
    ending = "Final button" if b["final_para_button"] else "No final button"
    return f"""<section><h3>{label} <small>{row["words"]} words</small></h3>
    <div class="badges">{badges}<span>NLI {row["nli"]["mean_recall"]:.1%}</span>
    <span>Buttons {b["button_paras"]}/{b["eligible_paras"]}</span><span>{ending}</span></div>
    <p class="story">{escape(row["prose"]) or "<i>Empty output</i>"}</p></section>"""


def _pair(row):
    tags = " / ".join(
        row[k].replace("_", " ") for k in ("genre", "tone", "pov", "tense", "dialogue_density")
    )
    search = escape(" ".join([row["prompt_id"], row["title"], tags, row["prompt"]]).lower())
    beats = "".join(f"<li>{escape(b)}</li>" for b in row["beat_sheet"]["beats"])
    return f"""<details data-search="{search}"><summary>{escape(row["title"])}
    <small>{escape(tags)}</small></summary>
    <p class="prompt">{escape(row["prompt"])}</p><h3>Beat sheet</h3><ol>{beats}</ol>
    <div class="pair">{_story("Control", row["control"])}{_story("Base Renderer", row)}</div></details>"""


_STYLE = """
body{max-width:1160px;margin:3rem auto;padding:0 5%;color:#182533;font:16px/1.5 system-ui}
h1,h2,h3{line-height:1.15;text-wrap:balance}
h1{font: bold clamp(28px,4vw,44px) Georgia,serif;margin:.4em 0}
p,ol{max-width:74ch;text-wrap:pretty}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:.35rem;text-align:right;border-bottom:1px solid #dae2ea}
th:first-child{text-align:left}
tbody th{font-weight:400}
thead,tbody tr:first-child{background:#edf4f6}
small{color:#465869;font:normal 14px/1.5 system-ui;margin-left:1em}
input{font:inherit;padding:.45em;width:min(100%,30rem);margin:.5em 0 1em;box-sizing:border-box}
summary{cursor:pointer;font-weight:600;padding:.85rem 0;color:#115a65}
summary:hover{text-decoration:underline}
details{border-top:1px solid #abbac6;overflow-wrap:anywhere}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:3rem}
.story,.prompt{white-space:pre-wrap}
.story{font:18px/1.6 Georgia,serif}
.badges{display:flex;gap:5px;flex-wrap:wrap}
span{font-size:14px;background:#edf1f5;padding:2px 6px;border-radius:3px}
.pass{color:#135343;background:#e1f4eb}
.fail{color:#902f15;background:#ffe9de}
@media(max-width:760px){.pair{display:block}summary small{display:block;margin:0}table{font-size:14px}}
"""
_SCRIPT = """
const search = document.querySelector('input');
const pairs = document.querySelectorAll('details');
search.oninput = () => {
  const query = search.value.trim().toLowerCase();
  let count = 0;
  for (const pair of pairs) {
    pair.hidden = !pair.dataset.search.includes(query);
    if (!pair.hidden) count++;
  }
  document.querySelector('output').textContent = count ? count + (count === 1 ? ' match' : ' matches') : 'No matches. Try a shorter search.';
};
"""


def write_report(rows, out_dir):
    control = summarize([r["control"] for r in rows])
    test = summarize(rows)
    n = len(rows)
    data = {"n": n, "control": control, "base_renderer": test, "note": _NOTE}
    (out_dir / "ab_summary.json").write_text(json.dumps(data, indent=2) + "\n")
    metrics = [(label, f"{control[k]:.1%}", f"{test[k]:.1%}") for k, label in _METRICS.items()]
    for k in ("min", "median", "mean", "max"):
        metrics.append(
            (k.title() + " words", f"{control['word_count'][k]:.1f}", f"{test['word_count'][k]:.1f}")
        )
    title = f"Core 2: {n} matched prompts"
    finding = (
        f"The Base Renderer passed all checks on {test['joint_pass_rate']:.1%} of prompts, "
        f"compared with {control['joint_pass_rate']:.1%} for Control."
    )
    md = f"# {title}\n\n{finding}\n\n{_NOTE}\n\n| Metric | Control | Base Renderer |\n|---|---:|---:|\n"
    md += "".join(f"| {label} | {a} | {b} |\n" for label, a, b in metrics)
    (out_dir / "README.md").write_text(md + "\n[Read paired stories](ab_atlas.html)\n")
    table = "".join(f"<tr><th>{label}</th><td>{a}</td><td>{b}</td></tr>" for label, a, b in metrics)
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{title}</title><style>{_STYLE}</style><main><h1>{title}</h1>
    <p>{finding}</p><table><thead><tr><th>Metric</th><th>Control</th><th>Base Renderer</th></tr></thead>
    <tbody>{table}</tbody></table><p>{_NOTE}</p>
    <h2>Paired stories</h2>
    <label for="search">Title, prompt or style</label><br><input type="search" id="search">
    <output for="search"></output>
    {"".join(_pair(row) for row in rows)}</main><script>{_SCRIPT}</script></html>"""
    (out_dir / "ab_atlas.html").write_text(html)
