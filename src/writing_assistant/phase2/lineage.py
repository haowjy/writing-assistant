from collections.abc import Mapping
import hashlib
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, field_serializer

EligibleLicenseTier = Literal["A_permissive", "A_sharealike", "B_noncommercial"]
LicenseTier = Literal["A_permissive", "A_sharealike", "B_noncommercial", "C_quarantine"]
PermittedUse = Literal[
    "local_research",
    "external_hosted_processing",
    "training",
    "redistribution",
    "commercial_release",
]
BuildTrack = Literal["v5-open", "v5-research"]
DOUBAO = "webnovelbench_doubao_candidate"


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class ArtifactLineage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_id: str
    source_id: str
    source_revision: str
    field_policy: dict[str, str]
    license_spdx_or_status: str
    license_tier: LicenseTier
    attribution_required: bool
    share_alike: bool
    permitted_uses: frozenset[PermittedUse]
    extractor_provenance: str | None = None
    parent_lineage_ids: tuple[str, ...] = ()

    @field_serializer("permitted_uses")
    def sorted_uses(self, uses):
        return sorted(uses)


class LineageViolationError(ValueError):
    pass


def _dataset(source: str, revision: str, license: str, tier: LicenseTier, policy: str):
    return ArtifactLineage(
        artifact_id=f"{source}@{revision}",
        source_id=source,
        source_revision=revision,
        field_policy={"identity": policy, "raw_text": "exclude from graph"},
        license_spdx_or_status=license,
        license_tier=tier,
        attribution_required=True,
        share_alike="-SA" in license,
        permitted_uses=frozenset()
        if tier == "C_quarantine"
        else frozenset({"local_research"}),
        extractor_provenance=DOUBAO if source == "zh/webnovelbench" else None,
    )


DATASET_LINEAGE_REGISTRY = {
    d.source_id: d
    for d in (
        _dataset(
            "en/lifechoice",
            "37266c38648c",
            "Apache-2.0",
            "A_permissive",
            "book, character; answers held out",
        ),
        _dataset(
            "en/arcane",
            "6076de00429c",
            "CC-BY-4.0 annotations only",
            "A_permissive",
            "novel, character, phases; exclude quoted passages and targets",
        ),
        _dataset(
            "zh/charactereval", "c3d44a6fc179", "MIT", "A_permissive", "novel, role"
        ),
        _dataset(
            "en/null-epoch-season-0-open",
            "90a8fbc490cb",
            "CC-BY-4.0",
            "A_permissive",
            "exclude from v5",
        ),
        _dataset(
            "en/tvtropes-june2012",
            "2012-06",
            "CC-BY-SA-3.0",
            "A_sharealike",
            "page, character headers",
        ),
        _dataset(
            "ja/jawiki-fiction-2025-06",
            "a1666a4d30c5+categories-2026-12-01",
            "CC-BY-SA-4.0",
            "A_sharealike",
            "title, category metadata",
        ),
        _dataset(
            "en/wikiplots",
            "22d975c92e1a",
            "CC-BY-SA Wikipedia; repo undeclared",
            "A_sharealike",
            "nonempty plot titles",
        ),
        _dataset(
            "ko/namuwiki-20210301",
            "5631a9bd17a0",
            "CC-BY-NC-SA-2.0",
            "B_noncommercial",
            "fiction titles, redirects",
        ),
        _dataset(
            "zh/moegirlpedia-clean-2025-10",
            "176c459b2003",
            "CC-BY-NC-SA-3.0",
            "B_noncommercial",
            "deduplicate titles",
        ),
        _dataset(
            "zh/moegirlpedia-raw-2026-12",
            "a95d8b93a236",
            "CC-BY-NC-SA-3.0",
            "B_noncommercial",
            "titles, character infobox",
        ),
        _dataset(
            "zh/moe-girl-wiki-moegirlpedia-wikitext",
            "ab2270200bdf",
            "CC-BY-NC-SA-3.0 source",
            "B_noncommercial",
            "deduplicate titles, character infobox",
        ),
        _dataset(
            "zh/webnovelbench",
            "65ad033cabf2",
            "CC-BY-NC-SA-4.0",
            "B_noncommercial",
            "chapter window title; candidates only",
        ),
        _dataset(
            "en/moviesum",
            "cd2fec677719",
            "CC-BY-NC-4.0",
            "B_noncommercial",
            "movie name, IMDb ID, year",
        ),
        _dataset(
            "ja/lightnovel-translation-arena",
            "b90bc201aa48",
            "CC-BY-NC-4.0",
            "B_noncommercial",
            "exclude translations",
        ),
        _dataset(
            "ja/pixiv-dic-202506",
            "b8a656c9dba5",
            "unknown",
            "C_quarantine",
            "exclude all",
        ),
        _dataset(
            "zh/50-chinese-novel-characters",
            "594ac9168984",
            "undeclared",
            "C_quarantine",
            "exclude all",
        ),
    )
}


def check_transitive_eligibility(
    lineage: ArtifactLineage,
    ancestors: Mapping[str, ArtifactLineage],
    build_track: BuildTrack,
) -> None:
    if build_track not in get_args(BuildTrack):
        raise LineageViolationError(build_track)
    visited = set()
    active = set()

    def visit(node):
        key = node.artifact_id
        if key in active:
            raise LineageViolationError(f"cycle: {key}")
        if key in visited:
            return
        active.add(key)
        canonical = DATASET_LINEAGE_REGISTRY.get(node.source_id, node)
        tiers = {node.license_tier, canonical.license_tier}
        if "C_quarantine" in tiers or (
            build_track == "v5-open"
            and (
                "B_noncommercial" in tiers
                or node.extractor_provenance == DOUBAO
                or "tvtropes-2023" in node.source_id.casefold()
                or "tvtropes-2023" in key.casefold()
            )
        ):
            raise LineageViolationError(f"{key} prohibited in {build_track}")
        for parent in node.parent_lineage_ids:
            if parent not in ancestors or ancestors[parent].artifact_id != parent:
                raise LineageViolationError(f"missing ancestor: {parent}")
            visit(ancestors[parent])
        active.remove(key)
        visited.add(key)

    visit(lineage)
    if build_track == "v5-research" and "commercial_release" in lineage.permitted_uses:
        raise LineageViolationError("research outputs are non-commercial")


def receipt(
    name: str,
    revision: str,
    sources: set[str],
    track: BuildTrack,
    *,
    graph_digest: str | None = None,
) -> dict:
    parents = [DATASET_LINEAGE_REGISTRY[s] for s in sorted(sources)]
    ancestors = {p.artifact_id: p for p in parents}
    if graph_digest:
        graph = receipt("identity_graph", graph_digest, sources, track)
        parent = ArtifactLineage.model_validate(graph["lineage"])
        ancestors[parent.artifact_id] = parent
        parents = [parent]
    artifact = ArtifactLineage(
        artifact_id=f"{name}:{track}:{revision}",
        source_id=name,
        source_revision=revision,
        field_policy={"keep": "identity metadata only"},
        license_spdx_or_status="non-commercial research"
        if track == "v5-research"
        else "research; release not cleared",
        license_tier=max(p.license_tier for p in parents),
        attribution_required=any(p.attribution_required for p in parents),
        share_alike=any(p.share_alike for p in parents),
        permitted_uses=frozenset.intersection(*(p.permitted_uses for p in parents)),
        parent_lineage_ids=tuple(p.artifact_id for p in parents),
    )
    check_transitive_eligibility(artifact, ancestors, track)
    return {
        "build_track": track,
        "lineage": artifact.model_dump(mode="json"),
        "ancestors": {
            p.artifact_id: p.model_dump(mode="json") for p in ancestors.values()
        },
    }
