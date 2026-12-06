import { useQuery } from "@tanstack/react-query"
import { Link, useNavigate, useRouterState } from "@tanstack/react-router"
import {
  ArrowLeft,
  ArrowLeftRight,
  Brain,
  ChevronRight,
  Eye,
  FolderOpen,
  MessageSquare,
  Scale,
} from "lucide-react"
import { useCallback, useEffect, useMemo, useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Toggle } from "@/components/ui/toggle"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import {
  rolloutQuery,
  type Episode,
  type World,
  type WorldFamily,
  type WorldRollout,
} from "@/lib/api"
import { fmt } from "@/lib/view"
import {
  compareSearch,
  overviewSearch,
  rolloutSearch,
  type CompareFileMode,
  type CompareTab,
  type WorldCompareSearch,
} from "@/router"
import { WorkspaceFilePicker } from "@/screens/world/file-tree"
import { DiffView } from "@/screens/world/diff-view"
import { MarkdownView } from "@/screens/world/markdown-view"
import { InspectorJudging, JudgeProfilePicker } from "@/screens/world/inspector-judging"
import { TaskTypePill } from "@/screens/world/task-type-pill"
import { TrajectoryTimeline } from "@/screens/world/timeline"
import {
  actorName,
  basename,
  computeUnifiedDiff,
  isTypingTarget,
  metricLabel,
  rolloutName,
  situationName,
  statusBadgeClass,
  statusDotClass,
  statusLabel,
} from "@/screens/world/utils"
import { BackToWorld, SelectionError, WorldTopBar } from "@/screens/world/world-topbar"

const FROM = "/worlds/$world" as const

const OPEN_OVERLAY_SELECTOR = [
  '[role="dialog"][data-state="open"]',
  '[role="alertdialog"][data-state="open"]',
  '[role="menu"][data-state="open"]',
  '[role="listbox"][data-state="open"]',
  '[data-slot="dialog-content"][data-state="open"]',
  '[data-slot="sheet-content"][data-state="open"]',
  '[data-slot="popover-content"][data-state="open"]',
  '[data-slot="select-content"][data-state="open"]',
  '[data-slot="dropdown-menu-content"][data-state="open"]',
].join(", ")

type RolloutStats = { turns: number; changed: number; judgeErr: number }

function compactRolloutChip(ep: Episode, family: WorldFamily): RolloutStats {
  const ws = family.workspace
  const changed = ws
    ? Object.keys(ws.final_files).filter((p) => ws.initial_files[p] !== ws.final_files[p]).length
    : 0
  const judgeErr = Object.values(family.rubric_scores ?? {}).filter((s) => s.error).length
  const turns = ep.turns.filter((t) => t.turn_idx !== null).length
  return { turns, changed, judgeErr }
}

function CompareScoreDiffBar({
  famA,
  famB,
  actorNames,
  activeRubric,
  onSelectRubric,
}: {
  famA: WorldFamily
  famB: WorldFamily
  actorNames: Record<string, string>
  activeRubric: string | null
  onSelectRubric: (rubric: string) => void
}) {
  const rows = useMemo(() => {
    const rubrics = [
      ...new Set([
        ...Object.keys(famA.rubric_scores ?? {}),
        ...Object.keys(famB.rubric_scores ?? {}),
      ]),
    ]
    const out: {
      key: string
      rubric: string
      label: string
      aVal: number | null
      bVal: number | null
      aErr: boolean
      bErr: boolean
    }[] = []
    for (const rubric of rubrics) {
      const scA = famA.rubric_scores?.[rubric]
      const scB = famB.rubric_scores?.[rubric]
      const metrics = [
        ...new Set([
          ...Object.keys(scA?.metrics ?? {}),
          ...Object.keys(scB?.metrics ?? {}),
        ]),
      ]
      if (metrics.length === 0) continue
      for (const metric of metrics) {
        out.push({
          key: `${rubric}:${metric}`,
          rubric,
          label: metricLabel(metric, actorNames),
          aVal: scA?.metrics?.[metric] ?? null,
          bVal: scB?.metrics?.[metric] ?? null,
          aErr: Boolean(scA?.error),
          bErr: Boolean(scB?.error),
        })
      }
    }
    return out
  }, [famA.rubric_scores, famB.rubric_scores, actorNames])

  if (rows.length === 0) return null

  return (
    <div className="flex flex-wrap items-center gap-2 border-b bg-muted/20 px-4 py-2 text-xs">
      <span className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
        Score diff (A → B)
      </span>
      {rows.map((row) => {
        const aTxt = row.aErr ? "err" : row.aVal !== null ? fmt(row.aVal, 2) : "–"
        const bTxt = row.bErr ? "err" : row.bVal !== null ? fmt(row.bVal, 2) : "–"
        const delta = row.aVal !== null && row.bVal !== null ? row.bVal - row.aVal : null
        const deltaEl =
          delta === null ? null : Math.abs(delta) < 0.005 ? (
            <span className="font-mono text-xs text-muted-foreground">=</span>
          ) : delta > 0 ? (
            <span className="font-mono text-xs font-semibold text-emerald-700 dark:text-emerald-400">
              +{fmt(delta, 2)}
            </span>
          ) : (
            <span className="font-mono text-xs font-semibold text-rose-700 dark:text-rose-400">
              {fmt(delta, 2)}
            </span>
          )
        return (
          <button
            key={row.key}
            type="button"
            onClick={() => onSelectRubric(row.rubric)}
            className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 tabular-nums transition-colors hover:bg-muted ${
              activeRubric === row.rubric ? "border-foreground/50 bg-muted" : "bg-background"
            }`}
          >
            <span className="font-medium text-foreground">{row.label}</span>
            <span className="font-mono text-xs text-muted-foreground">
              {aTxt} → {bTxt}
            </span>
            {deltaEl}
          </button>
        )
      })}
    </div>
  )
}

function CompareColumnHeader({
  side,
  label,
  status,
  stats,
  fileName,
  fileStatus,
}: {
  side: string
  label: string
  status: string
  stats: RolloutStats
  fileName?: string
  fileStatus?: "new" | "modified" | "unchanged"
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 border-b bg-muted/15 px-4 py-1.5 text-xs">
      <div className="flex min-w-0 items-center gap-1.5 font-mono font-semibold">
        <span className="truncate">
          {side} · {label}
          {fileName ? ` · ${fileName}` : ""}
        </span>
        {fileStatus && (
          <span
            className={`font-sans text-xs font-normal ${
              fileStatus === "new"
                ? "text-emerald-700 dark:text-emerald-400"
                : fileStatus === "modified"
                  ? "text-amber-700 dark:text-amber-400"
                  : "text-muted-foreground"
            }`}
          >
            {fileStatus}
          </span>
        )}
      </div>
      <div className="flex shrink-0 items-center gap-1.5 text-xs text-muted-foreground tabular-nums">
        <Badge variant="outline" className={`h-4.5 px-1.5 font-sans text-xs font-normal ${statusBadgeClass(status)}`}>
          {statusLabel(status)}
        </Badge>
        <span>
          {stats.turns} {stats.turns === 1 ? "turn" : "turns"}
        </span>
        <span aria-hidden="true">·</span>
        <span>
          {stats.changed} {stats.changed === 1 ? "file" : "files"}
        </span>
        {stats.judgeErr > 0 && (
          <>
            <span aria-hidden="true">·</span>
            <span className="text-destructive">
              {stats.judgeErr} {stats.judgeErr === 1 ? "judge failure" : "judge failures"}
            </span>
          </>
        )}
      </div>
    </div>
  )
}

export function WorldCompare({
  worldName,
  world,
  search,
  judges,
}: {
  worldName: string
  world?: World
  search: WorldCompareSearch
  judges?: string
}) {
  const navigate = useNavigate({ from: FROM })
  const epA = search.ep
  const epB = search.compare
  const compareFrom = useRouterState({ select: (s) => s.location.state.compareFrom })
  const [initialEpA] = useState(epA)
  const backEp = compareFrom ?? initialEpA

  const qA = useQuery(rolloutQuery(worldName, epA, judges))
  const qB = useQuery(rolloutQuery(worldName, epB, judges))

  const { situation, siblings } = useMemo(() => {
    const sit = world?.situations.find((s) =>
      s.groups.some((g) => g.rollouts.some((r) => r.ep_id === epA || r.ep_id === epB)),
    )
    const list: WorldRollout[] = sit ? sit.groups.flatMap((g) => g.rollouts) : []
    return { situation: sit, siblings: list }
  }, [world, epA, epB])

  const roleplaySituation = (situation?.kind ?? qA.data?.kind) === "roleplay"
  const defaultTab: CompareTab = roleplaySituation ? "conversation" : "kb"
  const tab: CompareTab = search.tab ?? defaultTab
  const [showThinking, setShowThinking] = useState(false)
  const [highlightedRubric, setHighlightedRubric] = useState<string | null>(null)

  const labelA = rolloutName(situation, epA, { withModel: true })
  const labelB = rolloutName(situation, epB, { withModel: true })
  const backLabel = rolloutName(situation, backEp, { withModel: true })
  const title = situation ? situationName(situation, world) : "Compare"

  const updateCompare = useCallback(
    (
      patch: Partial<{
        ep: string
        compare: string
        tab: CompareTab | undefined
        file: string | undefined
        mode: CompareFileMode | undefined
        actor: string | undefined
        judges: string | undefined
      }>,
      opts?: { replace?: boolean },
    ) => {
      const nextA = patch.ep ?? epA
      const nextB = patch.compare ?? epB
      if (nextA === nextB) return
      const nextSearch = compareSearch({
        ep: nextA,
        compare: nextB,
        tab: "tab" in patch ? patch.tab : search.tab,
        file: "file" in patch ? patch.file : search.file,
        mode: "mode" in patch ? patch.mode : search.mode,
        actor: "actor" in patch ? patch.actor : search.actor,
        judges: "judges" in patch ? patch.judges : judges,
      })
      void navigate({
        to: FROM,
        params: { world: worldName },
        search: nextSearch,
        state: compareFrom ? { compareFrom } : undefined,
        replace: opts?.replace,
      })
    },
    [navigate, worldName, epA, epB, search.tab, search.file, search.mode, search.actor, judges, compareFrom],
  )

  const goOverview = useCallback(() => {
    void navigate({
      to: FROM,
      params: { world: worldName },
      search: overviewSearch(judges),
    })
  }, [navigate, worldName, judges])

  const backEpFailed = Boolean((backEp === epA && qA.error) || (backEp === epB && qB.error))

  const goBackToRollout = useCallback(() => {
    if (backEpFailed) {
      goOverview()
      return
    }
    void navigate({
      to: FROM,
      params: { world: worldName },
      search: rolloutSearch({ ep: backEp, judges }),
    })
  }, [backEpFailed, goOverview, navigate, worldName, backEp, judges])

  // Esc in Compare returns to the rollout you came from (unless an overlay or input handles it).
  useEffect(() => {
    let escapeConsumedByOverlay = false
    const onKeyCapture = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        escapeConsumedByOverlay = Boolean(document.querySelector(OPEN_OVERLAY_SELECTOR))
      }
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return
      const wasOverlay = escapeConsumedByOverlay
      escapeConsumedByOverlay = false
      if (
        wasOverlay ||
        e.defaultPrevented ||
        Boolean(document.querySelector(OPEN_OVERLAY_SELECTOR)) ||
        isTypingTarget(e.target)
      ) {
        return
      }
      e.preventDefault()
      goBackToRollout()
    }
    window.addEventListener("keydown", onKeyCapture, true)
    window.addEventListener("keydown", onKey)
    return () => {
      window.removeEventListener("keydown", onKeyCapture, true)
      window.removeEventListener("keydown", onKey)
    }
  }, [goBackToRollout])

  const famA = qA.data
  const famB = qB.data
  const episodeA = famA?.episodes[0]
  const episodeB = famB?.episodes[0]

  const allPaths = useMemo(() => {
    if (!famA?.workspace || !famB?.workspace) return []
    const changed = new Set<string>()
    for (const ws of [famA.workspace, famB.workspace]) {
      for (const p of Object.keys(ws.final_files)) {
        if (ws.initial_files[p] !== ws.final_files[p]) changed.add(p)
      }
    }
    if (changed.size > 0) return [...changed].sort()
    return [...new Set([...Object.keys(famA.workspace.final_files), ...Object.keys(famB.workspace.final_files)])].sort()
  }, [famA, famB])

  const activePath = search.file && allPaths.includes(search.file) ? search.file : (allPaths[0] ?? null)
  // Default to readable prose when comparing new files or manuscript drafts; diff for edited notes/outlines.
  const defaultFileMode: CompareFileMode =
    activePath &&
    (activePath.startsWith("manuscript/") ||
      (!famA?.workspace?.initial_files[activePath] && !famB?.workspace?.initial_files[activePath]))
      ? "read"
      : "diff"
  const fileMode: CompareFileMode = search.mode ?? defaultFileMode

  const statsA = episodeA && famA ? compactRolloutChip(episodeA, famA) : null
  const statsB = episodeB && famB ? compactRolloutChip(episodeB, famB) : null

  const allActors = useMemo(() => {
    const seen = new Set<string>()
    for (const ep of [episodeA, episodeB]) {
      if (!ep) continue
      for (const a of Object.keys(ep.actors)) seen.add(a)
    }
    return [...seen]
  }, [episodeA, episodeB])

  const mergedActorNames = useMemo(
    () => ({ ...(episodeB?.actor_names ?? {}), ...(episodeA?.actor_names ?? {}) }),
    [episodeA?.actor_names, episodeB?.actor_names],
  )

  const showActorLens = roleplaySituation && allActors.length > 1
  const activeActorLens = search.actor && allActors.includes(search.actor) ? search.actor : undefined

  return (
    <div className="flex h-full min-w-0 flex-col overflow-hidden bg-background">
      <WorldTopBar
        left={
          <>
            <BackToWorld world={worldName} />
            <ChevronRight className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
            {situation && <TaskTypePill situation={situation} />}
            <span className="truncate text-sm font-medium text-foreground">{title}</span>
            <ChevronRight className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
            <span className="shrink-0 text-xs text-muted-foreground">Compare</span>

            <div className="flex min-w-0 flex-wrap items-center gap-1">
              <Select value={epA} onValueChange={(next) => updateCompare({ ep: next })}>
                <SelectTrigger size="sm" className="h-7 w-auto max-w-full font-mono text-xs" aria-label="Left rollout A">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {siblings.map((r) => (
                    <SelectItem
                      key={r.ep_id}
                      value={r.ep_id}
                      disabled={r.ep_id === epB}
                      className="font-mono text-xs"
                    >
                      <span className="flex items-center gap-1.5">
                        <span className={`size-1.5 rounded-full ${statusDotClass(r.status)}`} />
                        <span>A: {rolloutName(situation, r.ep_id, { withModel: true })}</span>
                        <span className="text-muted-foreground">{statusLabel(r.status)}</span>
                      </span>
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>

              <Button
                variant="ghost"
                size="icon-xs"
                className="size-7"
                onClick={() => updateCompare({ ep: epB, compare: epA }, { replace: true })}
                aria-label="Swap rollouts A and B"
              >
                <ArrowLeftRight className="size-3.5" />
              </Button>

              <Select value={epB} onValueChange={(next) => updateCompare({ compare: next })}>
                <SelectTrigger size="sm" className="h-7 w-auto max-w-full font-mono text-xs" aria-label="Right rollout B">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {siblings.map((r) => (
                    <SelectItem
                      key={r.ep_id}
                      value={r.ep_id}
                      disabled={r.ep_id === epA}
                      className="font-mono text-xs"
                    >
                      <span className="flex items-center gap-1.5">
                        <span className={`size-1.5 rounded-full ${statusDotClass(r.status)}`} />
                        <span>B: {rolloutName(situation, r.ep_id, { withModel: true })}</span>
                        <span className="text-muted-foreground">{statusLabel(r.status)}</span>
                      </span>
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </>
        }
        right={
          !backEpFailed && (
            <Button variant="outline" size="xs" className="h-7 gap-1 px-2 text-xs" asChild>
              <Link
                to={FROM}
                params={{ world: worldName }}
                search={rolloutSearch({ ep: backEp, judges })}
              >
                <ArrowLeft className="size-3" />
                Back to {backLabel}
              </Link>
            </Button>
          )
        }
      />

      {qA.error || qB.error ? (
        <SelectionError
          title="Rollout not found"
          detail={String((qA.error ?? qB.error)?.message)}
          onBack={goOverview}
        />
      ) : qA.isPending || qB.isPending || !famA || !famB || !episodeA || !episodeB ? (
        <div className="grid flex-1 grid-cols-2 gap-4 p-5">
          <Skeleton className="h-full" />
          <Skeleton className="h-full" />
        </div>
      ) : (
        <Tabs
          value={tab}
          onValueChange={(v) => updateCompare({ tab: v as CompareTab })}
          className="flex min-h-0 flex-1 flex-col gap-0"
        >
          {/* Compact 1-line mode bar */}
          <div className="flex flex-wrap items-center gap-3 border-b bg-muted/20 px-4 py-1.5">
            <TabsList variant="line" className="h-7 gap-1 border-0 p-0">
              <TabsTrigger value="kb" className="h-7 gap-1.5 px-2.5 text-sm">
                <FolderOpen className="size-3.5" aria-hidden="true" />
                Workspace
              </TabsTrigger>
              <TabsTrigger value="conversation" className="h-7 gap-1.5 px-2.5 text-sm">
                <MessageSquare className="size-3.5" aria-hidden="true" />
                Conversation
              </TabsTrigger>
              <TabsTrigger value="judging" className="h-7 gap-1.5 px-2.5 text-sm">
                <Scale className="size-3.5" aria-hidden="true" />
                Findings
              </TabsTrigger>
            </TabsList>

            <div className="ml-auto flex items-center gap-2">
              {tab === "kb" && allPaths.length > 0 && (
                <>
                  <WorkspaceFilePicker
                    label="Compare file"
                    files={allPaths.map((path) => ({ path }))}
                    activePath={activePath}
                    onSelect={(path) => updateCompare({ file: path })}
                    metadata={({ path }) => {
                      const left = famA.workspace?.final_files[path]
                      const right = famB.workspace?.final_files[path]
                      return left !== right ? { label: "differs" } : { text: left }
                    }}
                  />
                  <ToggleGroup
                    type="single"
                    variant="outline"
                    size="sm"
                    spacing={0}
                    value={fileMode}
                    onValueChange={(v) => v && updateCompare({ mode: v as CompareFileMode })}
                    aria-label="Compare file view"
                  >
                    <ToggleGroupItem value="diff" className="h-7 px-2 text-xs">
                      Diff vs start
                    </ToggleGroupItem>
                    <ToggleGroupItem value="read" className="h-7 px-2 text-xs">
                      Read
                    </ToggleGroupItem>
                  </ToggleGroup>
                </>
              )}
              {tab === "conversation" && (
                <>
                  {showActorLens && (
                    <div className="flex items-center gap-1">
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <span className="inline-flex cursor-help items-center p-0.5 text-muted-foreground">
                            <Eye className="size-3.5" aria-hidden="true" />
                          </span>
                        </TooltipTrigger>
                        <TooltipContent side="top">
                          Filter both transcripts to what this actor could perceive.
                        </TooltipContent>
                      </Tooltip>
                      <Select
                        value={activeActorLens ?? "__all__"}
                        onValueChange={(v) => updateCompare({ actor: v === "__all__" ? undefined : v })}
                      >
                        <SelectTrigger
                          size="sm"
                          className="h-7 w-36 text-xs"
                          aria-label="View conversation as actor"
                        >
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent align="end">
                          <SelectItem value="__all__" className="text-xs">
                            All actors
                          </SelectItem>
                          {allActors.map((a) => (
                            <SelectItem key={a} value={a} className="text-xs">
                              {actorName(a, mergedActorNames)}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                    </div>
                  )}
                  <Toggle
                    variant="outline"
                    size="sm"
                    className="h-7 gap-1 px-2 text-xs"
                    pressed={showThinking}
                    onPressedChange={setShowThinking}
                    aria-label="Show thinking inline"
                  >
                    <Brain className="size-3.5" aria-hidden="true" />
                    Thinking
                  </Toggle>
                </>
              )}
            </div>
          </div>

          {/* 2-column comparison body */}
          <TabsContent value="kb" className="mt-0 min-h-0 flex-1 overflow-hidden">
            {!activePath || !famA.workspace || !famB.workspace ? (
              <div className="p-6 text-xs text-muted-foreground">No workspace files to compare.</div>
            ) : (
              <div className="grid h-full grid-cols-1 divide-y overflow-hidden lg:grid-cols-2 lg:divide-x lg:divide-y-0">
                {[
                  { side: "A", label: labelA, ws: famA.workspace, ep: episodeA, stats: statsA! },
                  { side: "B", label: labelB, ws: famB.workspace, ep: episodeB, stats: statsB! },
                ].map(({ side, label, ws, ep, stats }) => {
                  const isNew = !(activePath in ws.initial_files)
                  const init = ws.initial_files[activePath] ?? ""
                  const final = ws.final_files[activePath] ?? ""
                  const changed = isNew || init !== final
                  const fileStatus = isNew ? "new" : changed ? "modified" : "unchanged"
                  return (
                    <div key={side} className="flex min-h-0 flex-col overflow-hidden">
                      <CompareColumnHeader
                        side={side}
                        label={label}
                        status={ep.status}
                        stats={stats}
                        fileName={basename(activePath)}
                        fileStatus={fileStatus}
                      />
                      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3.5">
                        {fileMode === "diff" && changed ? (
                          <DiffView lines={computeUnifiedDiff(init, final, 3)} />
                        ) : (
                          <MarkdownView content={final} />
                        )}
                      </div>
                    </div>
                  )
                })}
              </div>
            )}
          </TabsContent>

          {(["conversation", "judging"] as const).map((pane) => {
            const compareProfiles = famA.profiles ?? world?.profiles ?? []
            return (
            <TabsContent key={pane} value={pane} className="mt-0 flex min-h-0 flex-1 flex-col overflow-hidden">
              {pane === "judging" && compareProfiles.length > 1 && (
                <div className="border-b px-4 py-1.5">
                  <JudgeProfilePicker
                    profile={famA.profile}
                    profiles={compareProfiles}
                    onSelect={(p) => updateCompare({ judges: p })}
                  />
                </div>
              )}
              {pane === "judging" && (
                <CompareScoreDiffBar
                  famA={famA}
                  famB={famB}
                  actorNames={{ ...episodeA.actor_names, ...episodeB.actor_names }}
                  activeRubric={highlightedRubric}
                  onSelectRubric={(r) => setHighlightedRubric(r)}
                />
              )}
              <div className="grid min-h-0 flex-1 grid-cols-1 divide-y overflow-hidden lg:grid-cols-2 lg:divide-x lg:divide-y-0">
                {[
                  { side: "A", label: labelA, id: epA, fam: famA, ep: episodeA, stats: statsA! },
                  { side: "B", label: labelB, id: epB, fam: famB, ep: episodeB, stats: statsB! },
                ].map(({ side, label, id, fam, ep, stats }) => (
                  <div key={side} className="flex min-h-0 flex-col overflow-hidden">
                    <CompareColumnHeader side={side} label={label} status={ep.status} stats={stats} />
                    <div className="min-h-0 flex-1 overflow-y-auto">
                      {pane === "conversation" ? (
                        <TrajectoryTimeline
                          family={fam}
                          episode={ep}
                          actorLens={activeActorLens}
                          showThinking={showThinking}
                          compact
                        />
                      ) : (
                        <InspectorJudging
                          worldName={worldName}
                          epId={id}
                          family={fam}
                          episode={ep}
                          highlightedFindingId={null}
                          highlightedRubric={highlightedRubric}
                          onJumpToTurn={() => updateCompare({ tab: "conversation" })}
                          onSelectFile={(path) => updateCompare({ tab: "kb", file: path })}
                        />
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </TabsContent>
            )
          })}
        </Tabs>
      )}
    </div>
  )
}
