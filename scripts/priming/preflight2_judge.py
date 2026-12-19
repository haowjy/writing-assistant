"""Compare stock-story equivalence calls, only after the full-story judge passes controls."""
import argparse
import json
import re
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from writing_assistant.priming.harness.queue import die_with_parent
from writing_assistant.priming.harness.scorers import PARTITION_THRESHOLD, DebertaEquivalence
from writing_assistant.priming.harness.shards import Shards

RUBRIC = """Read both complete responses. Judge whether they tell the same story.
E: same main causal action and outcome, even if told in a different voice, order, or wording.
D: meaningfully different main causal action or outcome. Shared premise, characters, or opening alone does not count as E.
X: at least one is not a story (e.g., advice, a refusal, a poem without a plot, or a list of options).
Give exactly one letter: E, D, or X."""
CTX = 8192
SLOTS = 2


def request(url, data=None):
    body = json.dumps(data).encode() if data is not None else None
    req = Request(url, data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as f:
        return json.load(f)


def judge(url, p, reverse=False):
    a, b = (p["b"], p["a"]) if reverse else (p["a"], p["b"])
    messages = [{"role": "system", "content": RUBRIC},
                {"role": "user", "content": json.dumps({"A": a, "B": b}, ensure_ascii=False)}]
    result = request(url + "/v1/chat/completions", {"messages": messages, "temperature": 0,
                     "max_tokens": 8, "chat_template_kwargs": {"enable_thinking": False}})
    choice = result["choices"][0]
    first, newline, _ = choice["message"]["content"].strip().partition("\n")
    first = first.removeprefix("**").removesuffix("**")
    answer = re.fullmatch(r"(?:Answer: )?([EDX])", first)
    if (answer is None or (choice["finish_reason"] != "stop" and not newline)
            or result["usage"]["prompt_tokens"] >= CTX - 8):
        raise ValueError((p["id"], reverse, result))
    return answer[1]



def compare(out, weights, port):
    shards = Shards(out)
    pairs = shards.read("pairs")
    if not shards.done("deberta"):
        clf = DebertaEquivalence(batch=8)
        scores = {p["id"]: [clf.scores(p["b"], [p["a"]])[0], clf.scores(p["a"], [p["b"]])[0]]
                  for p in pairs}
        shards.write("deberta", scores)
        del clf
        import torch

        torch.cuda.empty_cache()
    controls = json.loads(Path(__file__).with_name("preflight2_controls.json").read_text())
    for p in controls:
        for side in ("a", "b"):
            p[side] = p.get("prefix", "") + p[side]
    url = f"http://127.0.0.1:{port}"
    with (out / "server.log").open("a") as log:
        server = subprocess.Popen(["/usr/local/bin/llama-server", "--host", "127.0.0.1", "--port", str(port),
                                   "-m", str(weights), "-ngl", "999", "-c", str(CTX * SLOTS),
                                   "-np", str(SLOTS), "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
                                   "--reasoning", "off", "--no-context-shift", "--no-cache-disk"], stdout=log, stderr=log, preexec_fn=die_with_parent)
        try:
            for _ in range(240):
                if server.poll() is not None:
                    raise RuntimeError("llama-server exited; see server.log")
                try:
                    request(url + "/health")
                    break
                except (URLError, ConnectionError):
                    time.sleep(1)
            else:
                raise TimeoutError("llama-server did not become ready")
            with ThreadPoolExecutor(max_workers=SLOTS) as pool:
                def run(p):
                    return [judge(url, p), judge(url, p, reverse=True)]

                calls = list(pool.map(run, controls))
                counts = {label: [sum(p["label"] == label and c[i] == label
                                      for p, c in zip(controls, calls)) for i in (0, 1)]
                          for label in ("E", "D")}
                totals = Counter(p["label"] for p in controls)
                balanced = [sum(counts[label][i] / totals[label] for label in ("E", "D")) / 2
                            for i in (0, 1)]
                shards.write("validation", {"calls": dict(zip((p["id"] for p in controls), calls)),
                                            "correct": counts, "totals": totals, "balanced": balanced})
                if min(balanced) < 0.8:
                    raise RuntimeError(f"judge failed controlled calibration: {balanced}")
                pending = [p for p in pairs if not shards.done(p["id"])]
                for p, c in zip(pending, pool.map(run, pending)):
                    shards.write(p["id"], c)
        finally:
            server.terminate()
            server.wait(timeout=30)

    summarize(shards)


def summarize(shards):
    pairs = shards.read("pairs")
    clf = shards.read("deberta")
    tables = [Counter(), Counter()]
    stable = Counter()
    flips = Counter()
    examples = {}
    both_story = sum(all(c != "X" for c in shards.read(p["id"])) for p in pairs)
    for p in pairs:
        llama = shards.read(p["id"])
        local = ["E" if s > PARTITION_THRESHOLD else "D" for s in clf[p["id"]]]
        for i, (d, j) in enumerate(zip(local, llama)):
            tables[i][f"{d}/{j}"] += 1
        flips["DeBERTa"] += local[0] != local[1]
        flips["Qwen"] += llama[0] != llama[1]
        if "X" not in llama:
            if len(set(local)) == len(set(llama)) == 1:
                k = f"{local[0]}/{llama[0]}"
                stable[k] += 1
                if local[0] != llama[0]:
                    examples.setdefault(k, []).append(p["id"])
    shards.write("comparison", {"pair_counts_by_orientation": tables, "order_flips": flips,
                                "eligible_both_orders": both_story, "stable_counts": stable,
                                "stable_disagreements": examples})

    spot = json.loads(Path(__file__).with_name("preflight2_spot_labels.json").read_text())
    reviewed = {key: val | {"qwen": shards.read(key), "deberta_probability": clf[key]}
                for key, val in spot.items()}
    totals = Counter(r["label"] for r in reviewed.values())
    correct = [{k: sum(r["label"] == k and r["qwen"][i] == k for r in reviewed.values())
                for k in totals} for i in (0, 1)]
    shards.write("spot-check", {"labels": reviewed, "class_totals": totals, "correct_in_each_order": correct})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--port", type=int, default=32763)
    args = parser.parse_args()
    compare(args.out, args.weights, args.port)
