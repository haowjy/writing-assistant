"""Read-only Halo GRPO rollout loader for `wa-bench view`.

Discovers `completions/completions_*/rank*.parquet` under `--train` run directories,
optionally maps each rollout to `(world, task_id, kind, task, files)` via
`--train-dataset`, and parses Halo completion transcripts into structured turns,
file edits, tool calls/results, and untruncated judge verdicts.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

from writing_assistant.cli.view_summary import natural, signature

_ROLE_RE = re.compile(r"^\[(user|assistant|tool|system)\](?:[ \t]+|$)", re.M)
_TOOL_CALL_RE = re.compile(r"^\s*<tool_call\s+([^>]+)>\s*(\{.*\})\s*$")
_RANK_RE = re.compile(r"rank(\d+)", re.I)
_STEP_DIR_RE = re.compile(r"completions_(\d+)$")
_EDIT_TOOLS = frozenset({"edit", "write", "create", "patch"})
_PROSE_KEYS = ("content", "new_string", "old_string", "new", "old", "text", "body")


def _load_pyarrow() -> Any | None:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
        return pq
    except ImportError:
        return None


def _safe_json(raw: Any, default: Any) -> Any:
    if raw is None:
        return default
    if isinstance(raw, (dict, list)):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return default
    try:
        return json.loads(raw)
    except ValueError:
        return default


def _infer_group_size(prompts: list[str], default: int = 4) -> int:
    """Infer GRPO group size from consecutive identical prompts at the start of a step."""
    if not prompts:
        return default
    first = prompts[0]
    run = 0
    for p in prompts:
        if p == first:
            run += 1
        else:
            break
    if run > 1 and len(prompts) % run == 0:
        return run
    return default if len(prompts) % default == 0 else 1


def _parse_tool_result(raw: str) -> dict[str, Any]:
    trimmed = raw.strip()
    parsed = _safe_json(trimmed, None)
    if not isinstance(parsed, dict):
        return {"type": "tool_result", "ok": None, "raw": trimmed}

    if parsed.get("ok") is False and isinstance(parsed.get("error"), str):
        return {"type": "tool_result", "ok": False, "error": parsed["error"]}

    if isinstance(parsed.get("matches"), list):
        matches = [
            {"path": str(m.get("path", "")), "line": m.get("line"), "text": str(m.get("text", ""))}
            for m in parsed["matches"]
            if isinstance(m, dict)
        ]
        return {"type": "tool_result", "ok": parsed.get("ok"), "matches": matches}

    if isinstance(parsed.get("files"), list):
        files = [
            {
                "path": str(f.get("path", "")),
                "words": f.get("words"),
                "readonly": bool(f.get("readonly", False)),
                "lines": f.get("lines"),
                "rev": f.get("rev"),
            }
            for f in parsed["files"]
            if isinstance(f, dict)
        ]
        return {"type": "tool_result", "ok": parsed.get("ok"), "files": files}

    rest: dict[str, Any] = {}
    prose: list[dict[str, str]] = []
    for k, v in parsed.items():
        if k in _PROSE_KEYS and isinstance(v, str) and ("\n" in v or len(v) > 100):
            prose.append({"key": k, "text": v})
        else:
            rest[k] = v
    return {
        "type": "tool_result",
        "ok": parsed.get("ok") if isinstance(parsed.get("ok"), bool) else None,
        "fields": rest,
        "prose": prose,
    }


def _parse_tool_call(name: str, raw_args: str) -> dict[str, Any]:
    base_name = name.split()[0].strip()
    args = _safe_json(raw_args, None)
    block: dict[str, Any] = {"type": "tool_call", "name": name, "tool": base_name, "args": args}
    if args is None:
        block["raw"] = raw_args
        return block
    if isinstance(args, dict):
        if base_name == "edit" or ("old" in args and "new" in args):
            block["diff"] = {
                "path": args.get("path"),
                "old": args.get("old"),
                "new": args.get("new"),
            }
        elif base_name in ("write", "create"):
            content = args.get("content") if isinstance(args.get("content"), str) else args.get("text")
            if isinstance(content, str):
                block["write"] = {
                    "path": args.get("path"),
                    "content": content,
                }
    return block


def _parse_assistant_blocks(text: str) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    buf: list[str] = []
    in_reasoning = False

    def flush() -> None:
        nonlocal buf
        if not buf:
            return
        chunk = "\n".join(buf).strip()
        buf = []
        if not chunk:
            return
        blocks.append({"type": "reasoning" if in_reasoning else "text", "text": chunk})

    for line in text.splitlines():
        m = _TOOL_CALL_RE.match(line)
        if m:
            flush()
            in_reasoning = False
            blocks.append(_parse_tool_call(m.group(1).strip(), m.group(2)))
            continue
        stripped = line.lstrip()
        if stripped.startswith("<reasoning>"):
            flush()
            in_reasoning = True
            rest = stripped[len("<reasoning>"):].strip()
            if rest:
                buf.append(rest)
            continue
        if "</reasoning>" in line:
            before, after = line.split("</reasoning>", 1)
            if before.strip():
                buf.append(before)
            flush()
            in_reasoning = False
            if after.strip():
                buf.append(after)
            continue
        buf.append(line)
    flush()
    return blocks


def parse_completion(text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse a Halo completion string into `(turns, visible_messages, edits)`."""
    if not text:
        return [], [], []
    matches = list(_ROLE_RE.finditer(text))
    if not matches:
        turns = [{"idx": 1, "role": "assistant", "text": text.strip(), "blocks": [{"type": "text", "text": text.strip()}]}]
        return turns, [{"idx": 1, "role": "assistant", "text": text.strip()}], []

    turns: list[dict[str, Any]] = []
    visible: list[dict[str, Any]] = []
    edits: list[dict[str, Any]] = []
    for i, m in enumerate(matches):
        role = m.group(1)
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        idx = i + 1
        if role == "tool":
            blocks = [_parse_tool_result(body)]
        elif role == "assistant":
            blocks = _parse_assistant_blocks(body)
            for b in blocks:
                if b["type"] == "tool_call" and b.get("tool") in _EDIT_TOOLS:
                    args = b.get("args") if isinstance(b.get("args"), dict) else {}
                    content = args.get("content") if isinstance(args.get("content"), str) else args.get("text")
                    edits.append({
                        "turn_idx": idx,
                        "tool": b["tool"],
                        "path": args.get("path"),
                        "old": args.get("old"),
                        "new": args.get("new"),
                        "content": content,
                        "args": args,
                    })
            visible_text = "\n\n".join(b["text"] for b in blocks if b["type"] == "text").strip()
            if visible_text:
                visible.append({"idx": idx, "role": "assistant", "text": visible_text})
        else:
            blocks = [{"type": "text", "text": body}]
            if role == "user":
                visible.append({"idx": idx, "role": "user", "text": body})
        turns.append({"idx": idx, "role": role, "text": body, "blocks": blocks})
    return turns, visible, edits


def _penalties(rc: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for k, v in sorted(rc.items()):
        if k == "reward/objective" or not isinstance(v, (int, float)):
            continue
        if abs(float(v)) > 1e-6:
            out.append({"key": k, "name": k.removeprefix("reward/"), "value": float(v)})
    return out


def _discover_parquets(roots: list[Path], auto_train: Path) -> list[tuple[str, Path]]:
    """Return `(run_name, parquet_path)` pairs for Halo completion files."""
    seen: set[Path] = set()
    found: list[tuple[str, Path]] = []

    def add_dir(run_root: Path) -> None:
        if not run_root.is_dir():
            return
        candidates = sorted(run_root.glob("completions/completions_*/rank*.parquet"))
        if not candidates and run_root.name == "completions":
            candidates = sorted(run_root.glob("completions_*/rank*.parquet"))
        if not candidates:
            candidates = sorted(run_root.rglob("completions_*/rank*.parquet"))
        for p in candidates:
            if not p.is_file():
                continue
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            # Run name is the parent of `completions/` when structured that way.
            run_name = p.parent.parent.parent.name if p.parent.parent.name == "completions" else run_root.name
            found.append((run_name, rp))

    for root in roots:
        if root.is_dir():
            add_dir(root)
        elif root.is_file():
            # If `--train` pointed at `metrics.jsonl/metrics.jsonl` or `<run>/metrics.jsonl`, check parent dirs.
            parent = root.parent.parent if root.parent.name == root.name else root.parent
            add_dir(parent)
    if auto_train.is_dir():
        for child in sorted(auto_train.iterdir()):
            if child.is_dir():
                add_dir(child)

    found.sort(key=lambda item: (natural(item[0]), natural(item[1].parent.name), natural(item[1].name)))
    return found


class GrpoStore:
    """Read-only, signature-cached index of Halo GRPO completion rollouts."""

    def __init__(self, train: list[Path], auto_train: Path, dataset_path: Path | None = None) -> None:
        self._train = train
        self._auto_train = auto_train
        self._dataset_path = dataset_path
        self._lock = threading.RLock()
        self._sig: tuple = ()
        self._dataset_sig: tuple = ()
        self._dataset_rows: list[dict[str, Any]] = []
        self._dataset_by_prompt: dict[str, dict[str, Any]] = {}
        self._summaries: list[dict[str, Any]] = []
        self._details: dict[str, dict[str, Any]] = {}
        self._error: str | None = None

    def _refresh_dataset(self) -> None:
        if self._dataset_path is None:
            self._dataset_sig = ()
            self._dataset_rows = []
            self._dataset_by_prompt = {}
            return
        sig = signature((self._dataset_path,))
        if sig == self._dataset_sig:
            return
        rows: list[dict[str, Any]] = []
        by_prompt: dict[str, dict[str, Any]] = {}
        try:
            with self._dataset_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = _safe_json(line, None)
                    if isinstance(row, dict):
                        rows.append(row)
                        prompt = row.get("prompt")
                        if isinstance(prompt, str) and prompt not in by_prompt:
                            by_prompt[prompt] = row
        except OSError:
            rows, by_prompt = [], {}
        self._dataset_rows = rows
        self._dataset_by_prompt = by_prompt
        self._dataset_sig = sig

    def _refresh(self) -> None:
        with self._lock:
            self._refresh_dataset()
            parquets = _discover_parquets(self._train, self._auto_train)
            sig = (self._dataset_sig, signature(p for _, p in parquets))
            if sig == self._sig and (self._summaries or not parquets):
                return
            self._sig = sig
            self._summaries = []
            self._details = {}
            self._error = None
            if not parquets:
                return
            pq = _load_pyarrow()
            if pq is None:
                self._error = "pyarrow is not installed; install pyarrow to inspect Halo GRPO parquet rollouts"
                return
            for run_name, path in parquets:
                self._load_parquet(pq, run_name, path)

    def _load_parquet(self, pq: Any, run_name: str, path: Path) -> None:
        try:
            table = pq.read_table(path)
        except Exception as exc:  # noqa: BLE001 — corrupted or mid-write parquet should not crash server
            self._error = f"Could not read {path.name}: {exc}"
            return
        data = table.to_pydict()
        n = table.num_rows
        if n == 0:
            return
        steps_col = data.get("step") or []
        prompts_col = data.get("prompt") or [""] * n
        completions_col = data.get("completion") or [""] * n
        rewards_col = data.get("environment_reward") or [0.0] * n
        adv_col = data.get("advantage") or [0.0] * n
        rc_col = data.get("reward_components") or ["{}"] * n
        rd_col = data.get("reward_details") or ["{}"] * n

        m_rank = _RANK_RE.search(path.stem)
        rank = int(m_rank.group(1)) if m_rank else 0
        m_step_dir = _STEP_DIR_RE.search(path.parent.name)
        fallback_step = int(m_step_dir.group(1)) if m_step_dir else 0

        group_size = _infer_group_size([str(p or "") for p in prompts_col])
        prompts_per_step = max(n // group_size, 1)

        for i in range(n):
            step = int(steps_col[i]) if i < len(steps_col) and steps_col[i] is not None else fallback_step
            prompt = str(prompts_col[i] or "")
            completion = str(completions_col[i] or "")
            reward = float(rewards_col[i]) if rewards_col[i] is not None else 0.0
            advantage = float(adv_col[i]) if adv_col[i] is not None else 0.0
            rc = _safe_json(rc_col[i], {})
            if not isinstance(rc, dict):
                rc = {}
            rd = _safe_json(rd_col[i], {})
            if not isinstance(rd, dict):
                rd = {}

            ds_row = self._dataset_by_prompt.get(prompt)
            if ds_row is None and self._dataset_rows and step >= 1:
                ds_idx = (step - 1) * prompts_per_step + (i // group_size)
                if 0 <= ds_idx < len(self._dataset_rows):
                    ds_row = self._dataset_rows[ds_idx]

            world = ds_row.get("world") if ds_row else None
            task_id = (ds_row.get("task_id") or ds_row.get("situation_id")) if ds_row else None
            kind = ds_row.get("kind") if ds_row else None
            task_obj = _safe_json(ds_row.get("task"), {}) if ds_row else {}
            if not isinstance(task_obj, dict):
                task_obj = {}
            payload = task_obj.get("payload") if isinstance(task_obj.get("payload"), dict) else {}
            title = payload.get("title") if isinstance(payload.get("title"), str) else None
            files = _safe_json(ds_row.get("files"), {}) if ds_row else {}
            if not isinstance(files, dict):
                files = {}

            turns, visible_messages, edits = parse_completion(completion)
            penalties = _penalties(rc)
            judged = len(rd) > 0
            ep_id = f"{run_name}:s{step}-r{rank}-i{i:02d}"

            summary = {
                "id": ep_id,
                "run": run_name,
                "step": step,
                "rank": rank,
                "idx": i,
                "group": i // group_size,
                "world": world,
                "task_id": task_id,
                "kind": kind,
                "title": title,
                "prompt_preview": prompt[:180],
                "reward": reward,
                "advantage": advantage,
                "reward_components": rc,
                "penalties": penalties,
                "judged": judged,
                "turns_count": len(turns),
                "edits_count": len(edits),
                "visible_count": len(visible_messages),
            }
            self._summaries.append(summary)
            self._details[ep_id] = summary | {
                "prompt": prompt,
                "task": task_obj or None,
                "reward_details": {str(k): str(v) for k, v in rd.items()},
                "turns": turns,
                "visible_messages": visible_messages,
                "edits": edits,
                "files": {str(k): str(v) for k, v in files.items()},
            }

    def count(self) -> int:
        with self._lock:
            self._refresh()
            return len(self._summaries)

    def list_rollouts(self, q: dict[str, str]) -> dict[str, Any]:
        with self._lock:
            self._refresh()
            run_filter = q.get("run") or None
            step_filter = int(q["step"]) if (q.get("step") or "").isdigit() else None
            kind_filter = q.get("kind") or None
            world_filter = q.get("world") or None
            task_filter = q.get("task_id") or None
            judged_filter = q.get("judged")  # "1" or "0"
            include_detail = q.get("include") == "detail"

            all_items = self._summaries
            filtered = []
            for item in all_items:
                if run_filter and item["run"] != run_filter:
                    continue
                if step_filter is not None and item["step"] != step_filter:
                    continue
                if kind_filter and item["kind"] != kind_filter:
                    continue
                if world_filter and item["world"] != world_filter:
                    continue
                if task_filter and item["task_id"] != task_filter:
                    continue
                if judged_filter == "1" and not item["judged"]:
                    continue
                if judged_filter == "0" and item["judged"]:
                    continue
                filtered.append(self._details[item["id"]] if include_detail else item)

            return {
                "available": self._error is None,
                "error": self._error,
                "total": len(filtered),
                "all_total": len(all_items),
                "runs": sorted({x["run"] for x in all_items}, key=natural),
                "steps": sorted({x["step"] for x in all_items}),
                "kinds": sorted({x["kind"] for x in all_items if x["kind"]}),
                "worlds": sorted({x["world"] for x in all_items if x["world"]}, key=natural),
                "rollouts": filtered,
            }

    def get_rollout(self, ep_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._refresh()
            return self._details.get(ep_id)
