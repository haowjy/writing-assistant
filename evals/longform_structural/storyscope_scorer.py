"""StoryScope 30-core + frozen CPU XGBoost p(human) scorer.

Held-out evaluation diagnostic only — never wire StoryScope features or XGBoost
p(human) as a GRPO reward (CraftAlign arXiv:2608.01377 shows targeted features are
farmable with 14% non-target drift; report the 30-core vector, never optimize it).

Primary references:
- Russell, Rajendhran, Pham, Iyyer, Wieting (COLM 2026), "StoryScope: Investigating
  Idiosyncrasies in AI Fiction", arXiv:2604.03136v6 (Tables 14–16).
- MIT repository: https://github.com/jenna-russell/storyscope
  pinned at commit b82d93534ab25dbf20dfe902c21e77d0b0602ca1.
  - `data/taxonomy.json` (10 NarraBench dimensions, 304 features; 265 without `style`)
  - `data/models/binary_narrative.json` (265 narrative features -> 410 multi_hot cols)
  - `storyscope/utils/feature_encoder.py` (exact normalization + multi_hot encoding)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

from evals.longform_structural.assets import DEFAULT_ASSETS_ROOT, resolve_storyscope_assets
from evals.longform_structural.checkpoints import atomic_write_json, checkpoint_path
from evals.longform_structural.llm_client import AnnotatorClient

CORE30_MANIFEST_PATH = Path(__file__).resolve().parent / "storyscope_core30.json"

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "full": (),
    "narrative": ("style",),
}

NA_CODE = -1.0


@dataclass(frozen=True)
class FeatureSpec:
    id: str
    name: str
    question: str
    type: str
    values: list[str]
    dimension_key: str
    dimension_name: str
    condition: str | None = None


@dataclass(frozen=True)
class DimensionSpec:
    key: str
    name: str
    description: str
    features: list[FeatureSpec]


@dataclass(frozen=True)
class StoryScopeTaxonomy:
    dimensions: list[DimensionSpec]
    feature_map: dict[str, FeatureSpec]

    @classmethod
    def from_json(cls, path: str | Path) -> "StoryScopeTaxonomy":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = json.load(f)
        ft = raw.get("feature_taxonomy", raw)
        dims: list[DimensionSpec] = []
        fmap: dict[str, FeatureSpec] = {}
        for dim_key, dim_data in ft.items():
            if dim_key in ("taxonomy_metadata", "feature_index") or not isinstance(dim_data, dict):
                continue
            dim_name = dim_data.get("dimension_name", dim_key)
            dim_desc = dim_data.get("dimension_description", "")
            feats: list[FeatureSpec] = []
            for asp_data in dim_data.get("aspects", {}).values():
                for fd in asp_data.get("features", []):
                    spec = FeatureSpec(
                        id=fd["id"],
                        name=fd.get("name", fd["id"]),
                        question=fd.get("question", ""),
                        type=fd.get("type", "categorical"),
                        values=[str(v) for v in fd.get("values", [])],
                        dimension_key=dim_key,
                        dimension_name=dim_name,
                        condition=fd.get("condition"),
                    )
                    feats.append(spec)
                    fmap[spec.id] = spec
            if feats:
                dims.append(
                    DimensionSpec(
                        key=dim_key,
                        name=dim_name,
                        description=dim_desc,
                        features=feats,
                    )
                )
        return cls(dimensions=dims, feature_map=fmap)

    def get_feature_ids(self, feature_set: str = "narrative") -> list[str]:
        if feature_set not in FEATURE_SETS:
            raise ValueError(
                f"Unknown feature_set {feature_set!r}; use one of {sorted(FEATURE_SETS)}"
            )
        excluded = FEATURE_SETS[feature_set]
        ids: list[str] = []
        for dim in self.dimensions:
            if dim.key in excluded:
                continue
            for feat in dim.features:
                ids.append(feat.id)
        return ids

    def get_dimensions(
        self,
        *,
        feature_set: str = "narrative",
        only_feature_ids: set[str] | None = None,
    ) -> list[DimensionSpec]:
        if feature_set not in FEATURE_SETS:
            raise ValueError(
                f"Unknown feature_set {feature_set!r}; use one of {sorted(FEATURE_SETS)}"
            )
        excluded = FEATURE_SETS[feature_set]
        selected: list[DimensionSpec] = []
        for dim in self.dimensions:
            if dim.key in excluded:
                continue
            if only_feature_ids is None:
                selected.append(dim)
            else:
                kept = [f for f in dim.features if f.id in only_feature_ids]
                if kept:
                    selected.append(
                        DimensionSpec(
                            key=dim.key,
                            name=dim.name,
                            description=dim.description,
                            features=kept,
                        )
                    )
        return selected


def load_core30_manifest() -> list[dict[str, Any]]:
    """Load the pinned StoryScope Table 16 30-core feature manifest."""
    data = json.loads(CORE30_MANIFEST_PATH.read_text(encoding="utf-8"))
    return list(data["core_30_features"])


# ---------------------------------------------------------------------------
# Normalization & multi-hot encoding (matches jenna-russell/storyscope@b82d935)
# ---------------------------------------------------------------------------

def _normalize_str(s: str) -> str:
    s = str(s).strip().lower()
    s = re.sub(r"\s*\([^)]*\)", "", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def _best_match(raw_value: str, allowed: list[str], *, min_token_overlap: float = 0.33) -> str:
    """Fuzzy-match a raw LLM value onto the taxonomy's canonical allowed list."""
    if not allowed:
        return raw_value
    raw_norm = _normalize_str(raw_value)

    for canonical in allowed:
        if _normalize_str(canonical) == raw_norm:
            return canonical

    raw_num = re.match(r"^(\d+)", raw_norm)
    if raw_num:
        num = raw_num.group(1)
        for canonical in allowed:
            c_num = re.match(r"^(\d+)", _normalize_str(canonical))
            if c_num and c_num.group(1) == num:
                return canonical

    for canonical in allowed:
        c_norm = _normalize_str(canonical)
        if raw_norm and c_norm and (raw_norm.startswith(c_norm) or c_norm.startswith(raw_norm)):
            return canonical

    raw_tokens = set(t for t in raw_norm.split("_") if t)
    best_score = 0.0
    best_canonical: str | None = None
    for canonical in allowed:
        c_tokens = set(t for t in _normalize_str(canonical).split("_") if t)
        if not c_tokens or not raw_tokens:
            continue
        score = len(raw_tokens & c_tokens) / max(len(raw_tokens), len(c_tokens))
        if score > best_score:
            best_score = score
            best_canonical = canonical
    if best_score >= min_token_overlap and best_canonical is not None:
        return best_canonical
    return raw_value


def _to_canonical_value_set(
    raw_val: Any,
    allowed: list[str],
    *,
    split_pipes: bool,
) -> frozenset[str] | str | None:
    """Map one raw feature cell to None (missing), 'n/a', or canonical frozenset."""
    if isinstance(raw_val, (list, tuple, np.ndarray)):
        parts = [str(v) for v in raw_val]
    elif raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return None
    else:
        s = str(raw_val)
        parts = s.split("|") if split_pipes else [s]

    if parts == ["n/a"]:
        return "n/a"
    parts = [p for p in parts if p and p != "n/a"]
    matched: set[str] = set()
    for p in parts:
        c = p if p in allowed else _best_match(p, allowed)
        if c in allowed:
            matched.add(c)
    return frozenset(matched)


def normalize_extracted_features(
    raw_features: dict[str, Any],
    taxonomy: StoryScopeTaxonomy,
) -> dict[str, Any]:
    """Normalize raw LLM JSON output values onto canonical StoryScope taxonomy values."""
    normalized: dict[str, Any] = {}
    for fid, raw_val in raw_features.items():
        spec = taxonomy.feature_map.get(fid)
        if spec is None:
            continue
        allowed = spec.values
        if raw_val is None or str(raw_val).strip().lower() == "n/a":
            normalized[fid] = "n/a"
        elif spec.type == "multi_select":
            vals = raw_val if isinstance(raw_val, list) else str(raw_val).split("|")
            seen: set[str] = set()
            deduped: list[str] = []
            for v in vals:
                if v is None or str(v).strip().lower() in ("", "n/a"):
                    continue
                m = _best_match(str(v), allowed, min_token_overlap=0.5)
                if m in allowed:
                    k = _normalize_str(m)
                    if k not in seen:
                        seen.add(k)
                        deduped.append(m)
            normalized[fid] = deduped
        elif spec.type == "scale":
            m = re.match(r"^(\d+)", str(raw_val).strip())
            if m:
                normalized[fid] = _best_match(m.group(1), allowed, min_token_overlap=0.5)
            else:
                normalized[fid] = _best_match(str(raw_val), allowed, min_token_overlap=0.5)
        elif spec.type == "binary" and isinstance(raw_val, bool):
            # LLMs occasionally emit JSON true/false for binary yes/no features.
            bool_str = "yes" if raw_val else "no"
            normalized[fid] = _best_match(bool_str, allowed, min_token_overlap=0.5)
        else:
            normalized[fid] = _best_match(str(raw_val), allowed, min_token_overlap=0.5)
    return normalized


def encode_feature_rows(
    rows: list[dict[str, Any]],
    taxonomy: StoryScopeTaxonomy,
    *,
    feature_set: str = "narrative",
    mode: str = "multi_hot",
) -> tuple[np.ndarray, list[str]]:
    """Encode feature dicts into the exact float32 matrix expected by StoryScope XGBoost.

    Matches `storyscope/utils/feature_encoder.py:encode_features(..., mode="multi_hot")`:
    - `feature_set="narrative"` drops `style` -> 265 features -> 410 encoded columns.
    - `multi_select` expands to one 0/1 column per canonical taxonomy value (`{fid}__{val}`).
    - Single-valued features map to their 0-based index in `values`, `-1` for `"n/a"`,
      `NaN` for missing/unrecognized.
    """
    feature_ids = taxonomy.get_feature_ids(feature_set=feature_set)
    n_rows = len(rows)
    col_arrays: list[np.ndarray] = []
    col_names: list[str] = []

    for fid in feature_ids:
        spec = taxonomy.feature_map[fid]
        allowed = spec.values
        split_pipes = spec.type == "multi_select"
        parsed = [
            _to_canonical_value_set(row.get(fid), allowed, split_pipes=split_pipes)
            for row in rows
        ]

        if spec.type == "multi_select" and mode in ("multi_hot", "multi_hot_count"):
            for val in allowed:
                col = np.empty(n_rows, dtype=np.float32)
                for idx, vset in enumerate(parsed):
                    if vset is None:
                        col[idx] = np.nan
                    elif vset == "n/a":
                        col[idx] = 0.0
                    else:
                        col[idx] = 1.0 if val in vset else 0.0
                col_arrays.append(col)
                col_names.append(f"{fid}__{val}")
            if mode == "multi_hot_count":
                col = np.empty(n_rows, dtype=np.float32)
                for idx, vset in enumerate(parsed):
                    if vset is None:
                        col[idx] = np.nan
                    elif vset == "n/a":
                        col[idx] = 0.0
                    else:
                        col[idx] = float(len(vset))
                col_arrays.append(col)
                col_names.append(f"{fid}__count")
        else:
            val_index = {v: float(i) for i, v in enumerate(allowed)}
            col = np.empty(n_rows, dtype=np.float32)
            for idx, vset in enumerate(parsed):
                if vset is None:
                    col[idx] = np.nan
                elif vset == "n/a":
                    col[idx] = NA_CODE
                else:
                    first = next((v for v in allowed if v in vset), None)
                    col[idx] = np.nan if first is None else val_index[first]
            col_arrays.append(col)
            col_names.append(fid)

    X = np.column_stack(col_arrays).astype(np.float32) if col_arrays else np.zeros((n_rows, 0), dtype=np.float32)
    return X, col_names


# ---------------------------------------------------------------------------
# Frozen CPU XGBoost scorer
# ---------------------------------------------------------------------------

class FrozenStoryScopeXGBoost:
    """CPU-only wrapper around StoryScope's shipped `binary_narrative.json` booster."""

    def __init__(
        self,
        model_path: str | Path,
        taxonomy: StoryScopeTaxonomy,
        *,
        feature_set: str = "narrative",
        nthread: int = 4,
    ) -> None:
        self.model_path = Path(model_path)
        self.taxonomy = taxonomy
        self.feature_set = feature_set
        self.booster = xgb.Booster()
        self.booster.load_model(str(self.model_path))
        self.booster.set_param({"nthread": nthread, "device": "cpu"})
        self.expected_feature_names = list(self.booster.feature_names or [])

    def predict_p_human(self, rows: list[dict[str, Any]]) -> np.ndarray:
        """Predict p(human) in [0, 1] for one or more raw feature dicts."""
        X, col_names = encode_feature_rows(
            rows,
            self.taxonomy,
            feature_set=self.feature_set,
            mode="multi_hot",
        )
        if self.expected_feature_names and col_names != self.expected_feature_names:
            raise ValueError(
                "Encoded StoryScope feature columns do not match frozen XGBoost model: "
                f"encoded={len(col_names)} vs model={len(self.expected_feature_names)}"
            )
        dmat = xgb.DMatrix(X, feature_names=col_names)
        probs = self.booster.predict(dmat)
        return np.asarray(probs, dtype=np.float64)


# ---------------------------------------------------------------------------
# Dimension-batched extraction prompt & resumable per-story checkpointing
# ---------------------------------------------------------------------------

def build_dimension_messages(dimension: DimensionSpec, story_text: str) -> list[dict[str, str]]:
    """Build OpenAI chat messages for one NarraBench dimension (matches StoryScope Stage 5)."""
    feature_specs: list[str] = []
    for f in dimension.features:
        values_str = ", ".join(f.values)
        feature_specs.append(f"**{f.id}** [{f.type}]: {f.question}")
        feature_specs.append(f"  -> Values: {values_str}")
        if f.condition:
            feature_specs.append(f"  -> Condition: {f.condition}")
    features_block = "\n".join(feature_specs)

    max_chars = 280_000
    body = story_text if len(story_text) <= max_chars else (
        story_text[:max_chars] + "\n\n[... story truncated ...]"
    )

    system_msg = (
        f"You are a literary analyst specializing in {dimension.name.lower()}. "
        "Return a single strict JSON object mapping each requested feature ID to its "
        "exact allowed value(s). Never omit keys or output prose outside JSON."
    )
    user_msg = f"""Extract structured features about **{dimension.name}** from the story below.
Focus area: {dimension.description}

# FEATURES TO EXTRACT

Response format rules:
- For "binary" features: respond with exactly ONE value from the list
- For "categorical" features: respond with exactly ONE value from the list
- For "ordinal" features: respond with exactly ONE value from the list
- For "multi_select" features: respond with a JSON array of ALL applicable values
- For "scale" features: respond with an integer within the specified range
- ONLY use values from the provided lists
- If a feature has a condition that is not met, use "n/a"
- Never use null or omit a key — every feature must have a value

{features_block}

# STORY TO ANALYZE

<story>
{body}
</story>

# OUTPUT

Return a single JSON object with feature IDs as keys."""

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def _extract_core30_summary(
    story_feature_rows: list[dict[str, Any]],
    taxonomy: StoryScopeTaxonomy,
) -> list[dict[str, Any]]:
    """Summarize the 30 Table 16 core features across stories vs paper human/AI refs."""
    manifest = load_core30_manifest()
    out: list[dict[str, Any]] = []

    for item in manifest:
        fid = item["id"]
        spec = taxonomy.feature_map[fid]
        allowed = spec.values
        split_pipes = spec.type == "multi_select"
        parsed = [
            _to_canonical_value_set(row.get(fid), allowed, split_pipes=split_pipes)
            for row in story_feature_rows
        ]
        valid = [v for v in parsed if v is not None and v != "n/a"]

        entry_summaries: list[dict[str, Any]] = []
        for entry in item["entries"]:
            metric_kind = entry["metric"]
            target_val = entry["target_value"]
            observed: float | None = None

            if valid:
                if metric_kind == "prevalence" and target_val is not None:
                    canonical_target = (
                        target_val
                        if target_val in allowed
                        else _best_match(target_val, allowed)
                    )
                    hits = sum(
                        1 for vset in valid if isinstance(vset, frozenset) and canonical_target in vset
                    )
                    observed = hits / len(valid)
                elif metric_kind == "mean_1_to_5":
                    nums: list[float] = []
                    for vset in valid:
                        if not isinstance(vset, frozenset):
                            continue
                        first = next((v for v in allowed if v in vset), None)
                        if first is not None:
                            m = re.match(r"^(\d+)", first)
                            nums.append(float(m.group(1)) if m else float(allowed.index(first) + 1))
                    observed = float(np.mean(nums)) if nums else None
                elif metric_kind == "mean_ordinal_index":
                    val_index = {v: float(i) for i, v in enumerate(allowed)}
                    nums = []
                    for vset in valid:
                        if not isinstance(vset, frozenset):
                            continue
                        first = next((v for v in allowed if v in vset), None)
                        if first is not None:
                            nums.append(val_index[first])
                    observed = float(np.mean(nums)) if nums else None

            entry_summaries.append(
                {
                    "target_value": target_val,
                    "metric": metric_kind,
                    "observed": observed,
                    "human_ref": entry["human_ref"],
                    "ai_ref": entry["ai_ref"],
                    "paper_gap_human_minus_ai": entry["gap"],
                    "n_valid": len(valid),
                }
            )

        out.append(
            {
                "id": fid,
                "name": item["name"],
                "dimension": item["dimension"],
                "theme_group": item["theme_group"],
                "type": item["type"],
                "lean": item["lean"],
                "entries": entry_summaries,
            }
        )
    return out


class StoryScopeScorer:
    """Resumable StoryScope extractor + 30-core vector + frozen CPU XGBoost scorer."""

    def __init__(
        self,
        client: AnnotatorClient,
        *,
        assets_root: str | Path = DEFAULT_ASSETS_ROOT,
        mode: str = "narrative_265",
        download_assets: bool = False,
    ) -> None:
        if mode not in ("narrative_265", "full_304", "core30_only"):
            raise ValueError(
                f"Unknown StoryScope mode {mode!r}; use narrative_265, full_304, or core30_only"
            )
        self.client = client
        self.mode = mode
        self.assets = resolve_storyscope_assets(assets_root, download_if_missing=download_assets)
        self.taxonomy = StoryScopeTaxonomy.from_json(self.assets.taxonomy_path)
        self.core30_manifest = load_core30_manifest()
        self.core30_ids = {item["id"] for item in self.core30_manifest}
        self.xgb_model = (
            FrozenStoryScopeXGBoost(
                self.assets.binary_narrative_model_path,
                self.taxonomy,
                feature_set="narrative",
            )
            if mode in ("narrative_265", "full_304")
            else None
        )

    def _target_dimensions(self) -> list[DimensionSpec]:
        if self.mode == "core30_only":
            return self.taxonomy.get_dimensions(
                feature_set="narrative", only_feature_ids=self.core30_ids
            )
        if self.mode == "full_304":
            return self.taxonomy.get_dimensions(feature_set="full")
        return self.taxonomy.get_dimensions(feature_set="narrative")

    def score_story(
        self,
        story_id: str,
        story_text: str,
        *,
        checkpoint_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Extract features and score one story, checkpointing atomically after each dimension."""
        ckpt_path = checkpoint_path(
            checkpoint_dir, "storyscope", self.client, story_id, story_text, self.mode
        )

        state: dict[str, Any] = {
            "story_id": story_id,
            "mode": self.mode,
            "annotator_model": self.client.model,
            "word_count": len(story_text.split()),
            "completed_dimensions": [],
            "features": {},
            "status": "in_progress",
        }
        if ckpt_path is not None and ckpt_path.exists():
            loaded = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if loaded.get("story_id") == story_id and loaded.get("mode") == self.mode:
                state = loaded

        dims = self._target_dimensions()
        done_dims = set(state.get("completed_dimensions", []))
        features: dict[str, Any] = dict(state.get("features", {}))

        for dim in dims:
            if dim.key in done_dims:
                continue
            messages = build_dimension_messages(dim, story_text)
            raw_dim = self.client.complete_json(
                messages,
                task_tag=f"storyscope:{story_id}:{dim.key}",
                expected_schema={
                    "kind": "storyscope_dimension",
                    "dimension": dim.key,
                    "features": [
                        {"id": f.id, "type": f.type, "values": f.values} for f in dim.features
                    ],
                },
            )
            requested = {f.id: raw_dim.get(f.id) for f in dim.features}
            norm_dim = normalize_extracted_features(requested, self.taxonomy)
            for f in dim.features:
                raw = requested[f.id]
                value = norm_dim[f.id]
                if raw is not None and value == "n/a":
                    continue
                if f.type == "multi_select":
                    valid = raw == [] or bool(value)
                else:
                    valid = value in f.values
                if raw is None or not valid:
                    raise ValueError(f"{story_id}: missing or invalid {f.id}: {raw!r}")
            features.update(norm_dim)
            done_dims.add(dim.key)

            state["completed_dimensions"] = sorted(done_dims)
            state["features"] = features
            if ckpt_path is not None:
                atomic_write_json(ckpt_path, state)

        expected_ids = [f.id for d in dims for f in d.features]
        present_count = sum(1 for fid in expected_ids if fid in features)
        coverage = present_count / max(1, len(expected_ids))

        p_human: float | None = None
        if self.xgb_model is not None:
            p_human = float(self.xgb_model.predict_p_human([features])[0])

        core30_values = {fid: features.get(fid) for fid in sorted(self.core30_ids)}
        state.update(
            {
                "status": "completed",
                "feature_coverage": coverage,
                "n_features_expected": len(expected_ids),
                "n_features_present": present_count,
                "p_human_binary_narrative": p_human,
                "core30_values": core30_values,
            }
        )
        if ckpt_path is not None:
            atomic_write_json(ckpt_path, state)
        return state

    def score_batch(
        self,
        stories: list[dict[str, str]],
        *,
        checkpoint_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Score a list of `{"story_id": ..., "text": ...}` stories and aggregate."""
        per_story: list[dict[str, Any]] = []
        for item in stories:
            per_story.append(
                self.score_story(
                    item["story_id"],
                    item["text"],
                    checkpoint_dir=checkpoint_dir,
                )
            )

        p_humans = [
            s["p_human_binary_narrative"]
            for s in per_story
            if s.get("p_human_binary_narrative") is not None
        ]
        coverages = [float(s["feature_coverage"]) for s in per_story]
        word_counts = [float(s["word_count"]) for s in per_story]

        return {
            "diagnostic_only": True,
            "mode": self.mode,
            "annotator_model": self.client.model,
            "n_stories": len(per_story),
            "mean_word_count": float(np.mean(word_counts)) if word_counts else 0.0,
            "mean_feature_coverage": float(np.mean(coverages)) if coverages else 0.0,
            "p_human_summary": (
                {
                    "mean": float(np.mean(p_humans)),
                    "median": float(np.median(p_humans)),
                    "min": float(np.min(p_humans)),
                    "max": float(np.max(p_humans)),
                }
                if p_humans
                else None
            ),
            "core30_vector": _extract_core30_summary(
                [s["features"] for s in per_story],
                self.taxonomy,
            ),
            "stories": [
                {
                    "story_id": s["story_id"],
                    "word_count": s["word_count"],
                    "feature_coverage": s["feature_coverage"],
                    "p_human_binary_narrative": s["p_human_binary_narrative"],
                    "core30_values": s["core30_values"],
                }
                for s in per_story
            ],
        }
