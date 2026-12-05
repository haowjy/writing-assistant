import { useQuery } from "@tanstack/react-query"
import { Link, useNavigate } from "@tanstack/react-router"
import {
  AlertCircle,
  AlertTriangle,
  GitCommitVertical,
  ArrowLeft,
  ChevronDown,
  ChevronsDownUp,
  ChevronsUpDown,
  Columns2,
  FileText,
  FolderOpen,
} from "lucide-react"
import { Fragment, useMemo, useState } from "react"
import { useDefaultLayout } from "react-resizable-panels"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable"
import { Skeleton } from "@/components/ui/skeleton"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import {
  errorsQuery,
  latestErrors,
  worldQuery,
  worldsQuery,
  type World,
  type WorldGroup,
  type WorldRollout,
  type WorldSituation,
  type WorldState,
} from "@/lib/api"
import { fmt, readable } from "@/lib/view"
import type { WorldSearch } from "@/router"
import { RubricDialog } from "@/screens/world/rubric-dialog"
import { TaskTypePill } from "@/screens/world/task-type-pill"
import {
  actorName,
  metricValueClass,
  rolloutHasJudgeError,
  rolloutLabel,
  rubricExcerpt,
  situationHeadline,
  stateLabel,
  statusDotClass,
  statusLabel,
  unscoredLabel,
  unscoredProblems,
} from "@/screens/world/utils"
import { narrow, useMedia } from "@/screens/world/split"
import { WorkspacePanel } from "@/screens/world/workspace-panel"
import { WorldTopBar } from "@/screens/world/world-topbar"
import { WorldSwitcher } from "@/screens/world/world-switcher"

const FROM = "/worlds/$world" as const

type StatusFilter = "all" | "cutoff" | "judge_err"

type CapabilityColumn = {
  id: string
  label: string
  rubric: string
}

type CapabilityCell = {
  mean: number | null
  min: number | null
  max: number | null
  judged: number
  expected: number
  judgeErrors: number
  breakdown: { label: string; mean: number; n: number; total: number }[]
  unscored: { reason: string; count: number }[]
}

function matchesFilter(r: WorldRollout, filter: StatusFilter): boolean {
  if (filter === "all") return true
  if (filter === "cutoff") return r.status !== "completed"
  if (filter === "judge_err") return rolloutHasJudgeError(r)
  return true
}

function parseCapability(metric: string): { id: string; actor: string | null } {
  const parts = metric.split(".")
  const start = parts[0] === "output" || parts[0] === "thinking" ? 1 : 0
  const id = parts[start] || metric
  const actor = parts[start + 1] ?? null
  return { id, actor }
}

function capabilityId(metric: string): string {
  return parseCapability(metric).id
}

function capabilityLabel(id: string): string {
  if (id === "voice_consistency") return "Voice"
  if (id === "writing_decision") return "Writing decision"
  return readable(id)
}

function collectCapabilities(situations: WorldSituation[]): CapabilityColumn[] {
  const seen = new Map<string, CapabilityColumn>()
  for (const sit of situations) {
    for (const group of sit.groups) {
      for (const [rubric, metrics] of Object.entries(group.metric_stats ?? {})) {
        for (const metric of Object.keys(metrics)) {
          const id = capabilityId(metric)
          if (!seen.has(id)) {
            seen.set(id, { id, label: capabilityLabel(id), rubric })
          }
        }
      }
      for (const r of group.rollouts) {
        for (const [rubric, sc] of Object.entries(r.scores ?? {})) {
          for (const metric of Object.keys(sc.metrics ?? {})) {
            const id = capabilityId(metric)
            if (!seen.has(id)) {
              seen.set(id, { id, label: capabilityLabel(id), rubric })
            }
          }
        }
      }
    }
  }
  return [...seen.values()]
}

function summarizeGroupCapability(
  group: WorldGroup,
  capId: string,
  actorNames: Record<string, string>,
): CapabilityCell | null {
  const totalRollouts = group.rollouts.length
  if (totalRollouts === 0) return null

  const matchingRubrics = new Set<string>()
  const breakdown: CapabilityCell["breakdown"] = []
  let sum = 0
  let judged = 0
  let expected = 0
  let min = Infinity
  let max = -Infinity

  for (const [rubric, metrics] of Object.entries(group.metric_stats ?? {})) {
    for (const [metric, stat] of Object.entries(metrics)) {
      const parsed = parseCapability(metric)
      if (parsed.id !== capId) continue
      matchingRubrics.add(rubric)
      const subLabel = parsed.actor ? actorName(parsed.actor, actorNames) : capabilityLabel(capId)
      breakdown.push({ label: subLabel, mean: stat.mean, n: stat.n, total: totalRollouts })
      sum += stat.mean * stat.n
      judged += stat.n
      expected += totalRollouts
      if (stat.min < min) min = stat.min
      if (stat.max > max) max = stat.max
    }
  }

  let judgeErrors = 0
  const unscoredCounts = new Map<string, number>()
  for (const r of group.rollouts) {
    for (const [rubric, sc] of Object.entries(r.scores ?? {})) {
      const hasMetric = Object.keys(sc.metrics ?? {}).some((m) => capabilityId(m) === capId)
      const hasUnscored = Object.keys(sc.unscored ?? {}).some((m) => capabilityId(m) === capId)
      if (hasMetric || hasUnscored || matchingRubrics.has(rubric)) {
        matchingRubrics.add(rubric)
        if (sc.error) judgeErrors += 1
        for (const [metric, reasons] of Object.entries(sc.unscored ?? {})) {
          if (capabilityId(metric) !== capId) continue
          for (const [reason, count] of Object.entries(reasons ?? {})) {
            if (count > 0) {
              unscoredCounts.set(reason, (unscoredCounts.get(reason) ?? 0) + count)
            }
          }
        }
      }
    }
  }

  if (matchingRubrics.size === 0 && breakdown.length === 0) return null
  if (expected === 0) expected = totalRollouts

  return {
    mean: judged > 0 ? sum / judged : null,
    min: judged > 0 && Number.isFinite(min) ? min : null,
    max: judged > 0 && Number.isFinite(max) ? max : null,
    judged,
    expected,
    judgeErrors,
    breakdown,
    unscored: [...unscoredCounts.entries()].map(([reason, count]) => ({ reason, count })),
  }
}

/** What a rollout row says after its number: how it ended, how long it ran, what it wrote. */
function rolloutFacts(r: WorldRollout): string[] {
  const facts: string[] = []
  if (r.status !== "completed") facts.push(r.failure ? `${statusLabel(r.status)}: ${r.failure}` : statusLabel(r.status))
  if (r.turns > 0) facts.push(`${r.turns} ${r.turns === 1 ? "turn" : "turns"}`)
  if (r.words > 0) facts.push(`${r.words.toLocaleString()} words`)
  if (r.files_changed.length > 0) facts.push(`${r.files_changed.length} ${r.files_changed.length === 1 ? "file" : "files"} changed`)
  return facts
}

/** One rollout's score on a capability: the mean over its actors, or why there is none. */
function RolloutScore({ r, capId }: { r: WorldRollout; capId: string }) {
  const values: number[] = []
  let problem: string | null = null
  for (const sc of Object.values(r.scores ?? {})) {
    for (const [metric, v] of Object.entries(sc.metrics ?? {})) if (capabilityId(metric) === capId) values.push(v)
    for (const [metric, reasons] of Object.entries(sc.unscored ?? {})) {
      if (capabilityId(metric) === capId) problem ??= unscoredProblems(reasons)[0] ?? null
    }
  }
  if (values.length) {
    const mean = values.reduce((x, y) => x + y, 0) / values.length
    return <span className={`font-mono text-xs ${metricValueClass(mean)}`}>{fmt(mean, 2)}</span>
  }
  if (problem) return <span className="text-xs text-destructive">{unscoredLabel(problem)}</span>
  return <span className="font-mono text-xs text-muted-foreground/45">–</span>
}

function CapabilityScoreCell({ cell }: { cell: CapabilityCell | null }) {
  if (!cell) {
    return <span className="font-mono text-xs text-muted-foreground/45">–</span>
  }
  if (cell.mean === null) {
    if (cell.judgeErrors > 0 || cell.unscored.length > 0) {
      const label =
        cell.unscored.length > 0 && cell.judgeErrors === 0
          ? unscoredLabel(cell.unscored[0].reason)
          : "Judge error"
      return (
        <Badge
          variant="outline"
          className="h-5 border-destructive/40 bg-destructive/10 px-1.5 font-normal text-xs text-destructive"
        >
          {label}
        </Badge>
      )
    }
    return <span className="font-mono text-xs text-muted-foreground/45">–</span>
  }

  const partial = cell.judged < cell.expected
  const valueClass = partial ? "text-amber-700 dark:text-amber-400" : metricValueClass(cell.mean)

  return (
    <HoverCard openDelay={120} closeDelay={80}>
      <HoverCardTrigger asChild>
        <span className={`inline-flex cursor-help items-center justify-end gap-1 font-mono text-xs font-medium tabular-nums ${valueClass}`}>
          {partial && <AlertTriangle className="size-3 shrink-0" aria-hidden="true" />}
          <span>{fmt(cell.mean, 2)}</span>
        </span>
      </HoverCardTrigger>
      <HoverCardContent align="end" className="w-64 space-y-2 text-xs">
        <div className="flex items-baseline justify-between gap-2">
          <span className="font-medium text-foreground">Group average</span>
          <span className="font-mono text-muted-foreground tabular-nums">
            {cell.judged}/{cell.expected} judged
          </span>
        </div>
        {cell.min !== null && cell.max !== null && (
          <div className="text-muted-foreground tabular-nums">
            Range: {fmt(cell.min, 2)}–{fmt(cell.max, 2)}
          </div>
        )}
        {cell.breakdown.length > 1 && (
          <dl className="space-y-1 border-t pt-1.5">
            {cell.breakdown.map((b) => (
              <div key={b.label} className="flex items-center justify-between gap-2 tabular-nums">
                <dt className="text-muted-foreground">{b.label}</dt>
                <dd className="font-mono text-foreground">
                  {fmt(b.mean, 2)} <span className="text-muted-foreground">({b.n}/{b.total})</span>
                </dd>
              </div>
            ))}
          </dl>
        )}
        {cell.unscored.length > 0 && (
          <div className="space-y-0.5 border-t pt-1.5 text-amber-700 dark:text-amber-400">
            {cell.unscored.map((u) => (
              <div key={u.reason}>
                {u.count} {unscoredLabel(u.reason).toLowerCase()}
              </div>
            ))}
          </div>
        )}
      </HoverCardContent>
    </HoverCard>
  )
}

const SPLIT_INFO: Record<string, string> = {
  train: "Training split: rollouts here are training data.",
  dev: "Dev split: used to iterate and choose between ideas.",
  test: "Held-out test split: never used to choose anything.",
  local_dev: "Personal text: never synced, exported or sent to a non-local endpoint.",
}

export function WorldOverview({
  worldName,
  search,
  judges,
}: {
  worldName: string
  search: WorldSearch
  judges?: string
}) {
  const navigate = useNavigate({ from: FROM })
  const { data: worlds = [] } = useQuery(worldsQuery)
  const { data, isPending, error } = useQuery(worldQuery(worldName, judges))

  const summaryWorld = useMemo(() => worlds.find((w) => w.name === worldName) ?? null, [worlds, worldName])
  const { data: errors } = useQuery(errorsQuery({ world: worldName }, !data))
  const worldErrors = latestErrors(errors)

  // which situations on the timeline show their per-model table
  const [openSits, setOpenSits] = useState<Set<string>>(() => new Set())
  const [filter, setFilter] = useState<StatusFilter>("all")
  const [rubricOpen, setRubricOpen] = useState<string | null>(null)


  const filterCounts = useMemo(() => {
    let all = 0
    let cutoff = 0
    let judgeErr = 0
    for (const s of data?.situations ?? []) {
      for (const g of s.groups) {
        for (const r of g.rollouts) {
          all += 1
          if (r.status !== "completed") cutoff += 1
          if (rolloutHasJudgeError(r)) judgeErr += 1
        }
      }
    }
    return { all, cutoff, judgeErr }
  }, [data])

  const modelSummaries = useMemo(() => {
    const byModel = new Map<
      string,
      {
        endpoint: string
        groups: { sit: WorldSituation; group: WorldGroup }[]
        completed: number
        total: number
        cutoff: number
        judgeErrors: number
      }
    >()
    for (const sit of data?.situations ?? []) {
      if (sit.kind === "build_world") continue
      for (const group of sit.groups) {
        const key = group.endpoint || "Unknown model"
        let entry = byModel.get(key)
        if (!entry) {
          entry = { endpoint: key, groups: [], completed: 0, total: 0, cutoff: 0, judgeErrors: 0 }
          byModel.set(key, entry)
        }
        entry.groups.push({ sit, group })
        for (const r of group.rollouts) {
          entry.total += 1
          if (r.status === "completed") entry.completed += 1
          else entry.cutoff += 1
          if (rolloutHasJudgeError(r)) entry.judgeErrors += 1
        }
      }
    }
    return [...byModel.values()]
  }, [data])

  const sharedEndpoint = modelSummaries.length === 1 ? modelSummaries[0].endpoint : null


  const openCompare = (a: string, b: string) => {
    navigate({
      to: FROM,
      params: { world: worldName },
      search: (prev) => ({ judges: prev.judges, ep: a, compare: b }),
    })
  }

  // the right half always shows a workspace: the one asked for, else the built world's, else the first
  const workspaceAt = search.ws ?? data?.build_rollout ?? data?.states.find((st) => st.kind === "root")?.ep_id
  const showWorkspace = (at: string) => {
    navigate({ to: FROM, params: { world: worldName }, search: (prev) => ({ judges: prev.judges, ws: at }) })
  }
  const stacked = useMedia(narrow)
  const split = useDefaultLayout({ id: stacked ? "rollout-split-stacked" : "rollout-split", storage: localStorage, panelIds: ["rollout-conversation", "rollout-right"] })

  const openRollout = (epId: string) => {
    navigate({
      to: FROM,
      params: { world: worldName },
      search: (prev) => ({ judges: prev.judges, ep: epId }),
    })
  }


  const failed = Boolean(error) || Boolean(data && !data.root && data.situations.length === 0 &&
    (data.status === "error" || summaryWorld?.status === "error"))

  return (
    <div className="flex h-full min-h-0 flex-col">
      <WorldTopBar
        left={
          <>
            {data && data.situations.length > 0 && (() => {
              const allOpen = data.situations.every((x) => openSits.has(x.name))
              return (
                <Tooltip>
                  <TooltipTrigger asChild>
                    <Button variant="ghost" size="icon-xs" className="size-7 shrink-0 text-muted-foreground"
                      aria-label={allOpen ? "Collapse every situation" : "Expand every situation"}
                      onClick={() => setOpenSits(allOpen ? new Set() : new Set(data.situations.map((x) => x.name)))}>
                      {allOpen ? <ChevronsDownUp className="size-4" /> : <ChevronsUpDown className="size-4" />}
                    </Button>
                  </TooltipTrigger>
                  <TooltipContent>{allOpen ? "Collapse every situation" : "Expand every situation"}</TooltipContent>
                </Tooltip>
              )
            })()}
            {worlds.length > 1 && worlds.some((w) => w.name === worldName) ? (
              <WorldSwitcher worlds={worlds} current={worldName} onSelect={(v) => navigate({ to: FROM, params: { world: v } })} />
            ) : (
              <span className="truncate px-1 text-sm font-semibold tracking-tight text-foreground">
                {worldName}
              </span>
            )}

            {data?.split && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <Badge variant="outline" className="h-5 cursor-help px-1.5 font-mono text-xs font-normal">
                    {data.split}
                  </Badge>
                </TooltipTrigger>
                <TooltipContent>{SPLIT_INFO[data.split] ?? `Split ${data.split}.`}</TooltipContent>
              </Tooltip>
            )}

          </>
        }
        right={
          <>
            {filterCounts.all > 0 && (
              <ToggleGroup
                type="single"
                variant="outline"
                size="sm"
                spacing={0}
                value={filter}
                onValueChange={(v) => v && setFilter(v as StatusFilter)}
                aria-label="Filter situations"
              >
                <ToggleGroupItem value="all" className="h-7 px-2 text-xs tabular-nums">
                  All {filterCounts.all}
                </ToggleGroupItem>
                <ToggleGroupItem value="cutoff" className="h-7 px-2 text-xs tabular-nums">
                  Cut off {filterCounts.cutoff}
                </ToggleGroupItem>
                <ToggleGroupItem value="judge_err" className="h-7 px-2 text-xs tabular-nums">
                  Judge failures {filterCounts.judgeErr}
                </ToggleGroupItem>
              </ToggleGroup>
            )}
            {sharedEndpoint && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <span className="mr-1 hidden cursor-help border-b border-dotted border-muted-foreground/40 text-xs text-muted-foreground md:inline-block">
                    Model under test: <span className="font-mono text-foreground">{sharedEndpoint}</span>
                  </span>
                </TooltipTrigger>
                <TooltipContent>Played the subject actor(s) in every rollout.</TooltipContent>
              </Tooltip>
            )}
            {data && data.profiles.length > 1 && (
              <Select
                value={data.profile || data.profiles[0]}
                onValueChange={(p) =>
                  navigate({
                    to: FROM,
                    params: { world: worldName },
                    search: (prev) => ({ ...prev, judges: p }),
                  })
                }
              >
                <SelectTrigger size="sm" className="h-7 w-auto font-mono text-xs" aria-label="Judge profile">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {data.profiles.map((p) => (
                    <SelectItem key={p} value={p} className="font-mono text-xs">
                      {p}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
          </>
        }
      />

      <div className="flex min-h-0 flex-1">

        {failed || !data ? (
        <main className="min-h-0 min-w-0 flex-1 overflow-y-auto">
          <div className="mx-auto flex w-full max-w-[1380px] flex-col gap-5 px-4 py-4">
            {failed ? (
              <div className="space-y-4 rounded-lg border border-destructive/35 bg-card p-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="flex items-start gap-2.5">
                    <AlertCircle className="mt-0.5 size-4 shrink-0 text-destructive" aria-hidden="true" />
                    <div className="space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <h1 className="text-sm font-semibold text-foreground">{worldName}</h1>
                        <Badge
                          variant="outline"
                          className="h-4.5 border-destructive/35 bg-destructive/10 px-1.5 font-mono text-xs text-destructive"
                        >
                          {(data?.status ?? summaryWorld?.status) === "error" ? "build error" : "load error"}
                        </Badge>
                        {(data?.endpoint ?? summaryWorld?.endpoint) && (
                          <span className="font-mono text-xs text-muted-foreground">
                            {data?.endpoint ?? summaryWorld?.endpoint}
                          </span>
                        )}
                        {(data?.mode ?? summaryWorld?.mode) && (
                          <span className="font-mono text-xs text-muted-foreground">
                            {data?.mode ?? summaryWorld?.mode}
                          </span>
                        )}
                      </div>
                      <p className="text-xs text-muted-foreground">
                        This world did not produce a loadable state. The recorded error log is shown below.
                      </p>
                    </div>
                  </div>
                  <Button variant="outline" size="xs" asChild>
                    <Link to="/">
                      <ArrowLeft className="size-3" aria-hidden="true" />
                      Back to Dashboard
                    </Link>
                  </Button>
                </div>

                {(data?.error || summaryWorld?.error || error?.message) && (
                  <pre className="max-h-96 overflow-auto rounded-md border bg-muted/35 p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap wrap-anywhere text-destructive">
                    {data?.error || summaryWorld?.error || String(error?.message)}
                  </pre>
                )}

                {((data?.errors && data.errors.length > 0) || worldErrors.length > 0) && (
                  <div className="space-y-2 border-t pt-3">
                    <h2 className="text-xs font-medium text-muted-foreground">
                      Recorded errors ({(data?.errors?.length ? data.errors : worldErrors).length})
                    </h2>
                    <div className="divide-y rounded-md border">
                      {(data?.errors?.length ? data.errors : worldErrors).map((e) => (
                        <div key={e.id} className="space-y-1.5 p-3 text-xs">
                          <div className="flex flex-wrap items-center gap-2">
                            <Badge variant="outline" className="h-4 px-1.5 font-mono text-xs">
                              {e.source}
                            </Badge>
                            <span className="font-mono text-xs text-muted-foreground">{e.kind}</span>
                            <span className="text-foreground">{e.summary}</span>
                          </div>
                          {e.detail && (
                            <pre className="max-h-56 overflow-auto rounded border bg-muted/35 p-2 font-mono text-xs leading-relaxed whitespace-pre-wrap wrap-anywhere text-muted-foreground">
                              {e.detail}
                            </pre>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : isPending || !data ? (
              <div className="space-y-4">
                <Skeleton className="h-9 w-80" />
                <Skeleton className="h-28 w-full" />
                <Skeleton className="h-56 w-full" />
              </div>
            ) : (
              <>
                {summaryWorld && summaryWorld.status !== "ok" && (
                  <div
                    role="status"
                    className={`flex flex-wrap items-center gap-2 rounded-md border px-3 py-2 text-xs ${
                      summaryWorld.status === "error"
                        ? "border-destructive/35 bg-destructive/8 text-destructive"
                        : "border-amber-500/35 bg-amber-500/10 text-amber-800 dark:text-amber-300"
                    }`}
                  >
                    <AlertCircle className="size-3.5 shrink-0" aria-hidden="true" />
                    <span className="font-medium">
                      {summaryWorld.status === "error" ? "World error:" : "Gate failed:"}
                    </span>
                    {summaryWorld.gate?.failed_checks?.length ? (
                      <span className="font-mono text-xs">
                        {summaryWorld.gate.failed_checks.join(", ")}
                      </span>
                    ) : (
                      <span className="min-w-0 flex-1 truncate">{summaryWorld.error || "Check failed"}</span>
                    )}
                  </div>
                )}
                <WorldTimeline
                    world={data}
                    gate={summaryWorld?.gate ?? null}
                    filter={filter}
                    open={openSits}
                    onToggle={(name) => setOpenSits((prev) => {
                      const next = new Set(prev)
                      if (next.has(name)) next.delete(name)
                      else next.add(name)
                      return next
                    })}
                    onToggleState={(names) => setOpenSits((prev) => {
                      const next = new Set(prev)
                      const all = names.every((n) => next.has(n))
                      for (const n of names) if (all) next.delete(n); else next.add(n)
                      return next
                    })}
                    onOpenRollout={openRollout}
                    onCompare={openCompare}
                    openWorkspace={workspaceAt}
                    onOpenWorkspace={showWorkspace}
                    onOpenRubric={setRubricOpen}
                  />

              </>
            )}
          </div>
        </main>
        ) : (
          <ResizablePanelGroup orientation={stacked ? "vertical" : "horizontal"} className="min-w-0 flex-1 bg-muted px-2 pt-1"
            defaultLayout={split.defaultLayout} onLayoutChanged={split.onLayoutChanged}>
            {/* Left: the world as it grew; the same panel id as a rollout's left half, so the divider stays put */}
            <ResizablePanel id="rollout-conversation" defaultSize="50%" minSize={stacked ? "20%" : "18rem"}>
              <section aria-label="Timeline" className="flex h-full min-h-0 flex-col">
                <div className="flex h-9 shrink-0 items-end pl-1">
                  <div className="relative z-10 -mb-px flex h-8 items-center gap-1.5 rounded-t-md border border-b-transparent bg-background px-3 text-sm font-medium">
                    <GitCommitVertical className="size-3.5 text-muted-foreground" aria-hidden="true" />
                    Timeline
                    <span className="text-xs font-normal text-muted-foreground tabular-nums">{filterCounts.all} {filterCounts.all === 1 ? "rollout" : "rollouts"}</span>
                  </div>
                </div>
                <div className="min-h-0 flex-1">
        <main className="h-full min-h-0 overflow-y-auto rounded-t-lg border border-b-0 bg-background">
          <div className="flex w-full flex-col gap-5 px-4 py-4">
            {failed ? (
              <div className="space-y-4 rounded-lg border border-destructive/35 bg-card p-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="flex items-start gap-2.5">
                    <AlertCircle className="mt-0.5 size-4 shrink-0 text-destructive" aria-hidden="true" />
                    <div className="space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <h1 className="text-sm font-semibold text-foreground">{worldName}</h1>
                        <Badge
                          variant="outline"
                          className="h-4.5 border-destructive/35 bg-destructive/10 px-1.5 font-mono text-xs text-destructive"
                        >
                          {(data?.status ?? summaryWorld?.status) === "error" ? "build error" : "load error"}
                        </Badge>
                        {(data?.endpoint ?? summaryWorld?.endpoint) && (
                          <span className="font-mono text-xs text-muted-foreground">
                            {data?.endpoint ?? summaryWorld?.endpoint}
                          </span>
                        )}
                        {(data?.mode ?? summaryWorld?.mode) && (
                          <span className="font-mono text-xs text-muted-foreground">
                            {data?.mode ?? summaryWorld?.mode}
                          </span>
                        )}
                      </div>
                      <p className="text-xs text-muted-foreground">
                        This world did not produce a loadable state. The recorded error log is shown below.
                      </p>
                    </div>
                  </div>
                  <Button variant="outline" size="xs" asChild>
                    <Link to="/">
                      <ArrowLeft className="size-3" aria-hidden="true" />
                      Back to Dashboard
                    </Link>
                  </Button>
                </div>

                {(data?.error || summaryWorld?.error || error?.message) && (
                  <pre className="max-h-96 overflow-auto rounded-md border bg-muted/35 p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap wrap-anywhere text-destructive">
                    {data?.error || summaryWorld?.error || String(error?.message)}
                  </pre>
                )}

                {((data?.errors && data.errors.length > 0) || worldErrors.length > 0) && (
                  <div className="space-y-2 border-t pt-3">
                    <h2 className="text-xs font-medium text-muted-foreground">
                      Recorded errors ({(data?.errors?.length ? data.errors : worldErrors).length})
                    </h2>
                    <div className="divide-y rounded-md border">
                      {(data?.errors?.length ? data.errors : worldErrors).map((e) => (
                        <div key={e.id} className="space-y-1.5 p-3 text-xs">
                          <div className="flex flex-wrap items-center gap-2">
                            <Badge variant="outline" className="h-4 px-1.5 font-mono text-xs">
                              {e.source}
                            </Badge>
                            <span className="font-mono text-xs text-muted-foreground">{e.kind}</span>
                            <span className="text-foreground">{e.summary}</span>
                          </div>
                          {e.detail && (
                            <pre className="max-h-56 overflow-auto rounded border bg-muted/35 p-2 font-mono text-xs leading-relaxed whitespace-pre-wrap wrap-anywhere text-muted-foreground">
                              {e.detail}
                            </pre>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : isPending || !data ? (
              <div className="space-y-4">
                <Skeleton className="h-9 w-80" />
                <Skeleton className="h-28 w-full" />
                <Skeleton className="h-56 w-full" />
              </div>
            ) : (
              <>
                {summaryWorld && summaryWorld.status !== "ok" && (
                  <div
                    role="status"
                    className={`flex flex-wrap items-center gap-2 rounded-md border px-3 py-2 text-xs ${
                      summaryWorld.status === "error"
                        ? "border-destructive/35 bg-destructive/8 text-destructive"
                        : "border-amber-500/35 bg-amber-500/10 text-amber-800 dark:text-amber-300"
                    }`}
                  >
                    <AlertCircle className="size-3.5 shrink-0" aria-hidden="true" />
                    <span className="font-medium">
                      {summaryWorld.status === "error" ? "World error:" : "Gate failed:"}
                    </span>
                    {summaryWorld.gate?.failed_checks?.length ? (
                      <span className="font-mono text-xs">
                        {summaryWorld.gate.failed_checks.join(", ")}
                      </span>
                    ) : (
                      <span className="min-w-0 flex-1 truncate">{summaryWorld.error || "Check failed"}</span>
                    )}
                  </div>
                )}
                <WorldTimeline
                    world={data}
                    gate={summaryWorld?.gate ?? null}
                    filter={filter}
                    open={openSits}
                    onToggle={(name) => setOpenSits((prev) => {
                      const next = new Set(prev)
                      if (next.has(name)) next.delete(name)
                      else next.add(name)
                      return next
                    })}
                    onToggleState={(names) => setOpenSits((prev) => {
                      const next = new Set(prev)
                      const all = names.every((n) => next.has(n))
                      for (const n of names) if (all) next.delete(n); else next.add(n)
                      return next
                    })}
                    onOpenRollout={openRollout}
                    onCompare={openCompare}
                    openWorkspace={workspaceAt}
                    onOpenWorkspace={showWorkspace}
                    onOpenRubric={setRubricOpen}
                  />

              </>
            )}
          </div>
        </main>
                </div>
              </section>
            </ResizablePanel>
            <ResizableHandle className="w-2 bg-transparent aria-[orientation=horizontal]:h-2" />
            <ResizablePanel id="rollout-right" minSize={stacked ? "20%" : "18rem"}>
              {workspaceAt ? <WorkspacePanel world={data} at={workspaceAt} onOpenRollout={openRollout} />
                : <p className="p-4 text-sm text-muted-foreground">This world has no workspace yet.</p>}
            </ResizablePanel>
          </ResizablePanelGroup>
        )}
      </div>

      <RubricDialog
        rubric={rubricOpen}
        docs={data?.rubric_docs}
        onClose={() => setRubricOpen(null)}
      />
    </div>
  )
}

/** A group's rollouts as clickable marks coloured by how each ended; past eight, only the
 *  completed count and the outliers. */
/** A rubric column's name: hover shows the rubric's gist, click opens the whole rubric. */
function RubricHeader({ cap, doc, onOpen }: {
  cap: CapabilityColumn
  doc?: { title: string; markdown: string }
  onOpen: () => void
}) {
  return (
    <HoverCard openDelay={120} closeDelay={80}>
      <HoverCardTrigger asChild>
        <button type="button" onClick={doc ? onOpen : undefined}
          className="cursor-pointer border-b border-dotted border-muted-foreground/40 text-xs font-medium text-foreground hover:text-foreground/80">
          {cap.label}
        </button>
      </HoverCardTrigger>
      {doc && (
        <HoverCardContent align="end" className="w-72 space-y-1.5 text-xs">
          <div className="font-semibold text-foreground">{doc.title}</div>
          <p className="text-muted-foreground">{rubricExcerpt(doc.markdown, cap.id)}</p>
          <p className="text-xs text-muted-foreground">Click to read the whole rubric.</p>
        </HoverCardContent>
      )}
    </HoverCard>
  )
}

/** States in tree order: each state, then the states that continue from it. */
function statesInOrder(states: WorldState[]): WorldState[] {
  const kids = new Map<string | null, WorldState[]>()
  for (const st of states) kids.set(st.parent_state, [...(kids.get(st.parent_state) ?? []), st])
  const ids = new Set(states.map((st) => st.ep_id))
  const out: WorldState[] = []
  const walk = (st: WorldState) => { out.push(st); for (const k of kids.get(st.ep_id) ?? []) walk(k) }
  for (const st of states) if (!st.parent_state || !ids.has(st.parent_state)) walk(st)
  return out
}

/** A group's rubric scores averaged into one 0–1 number, null when nothing was scored. */
function groupAverage(group: WorldGroup, sit: WorldSituation): number | null {
  const means = collectCapabilities([sit])
    .map((cap) => summarizeGroupCapability(group, cap.id, sit.actor_names)?.mean)
    .filter((m): m is number => m != null)
  return means.length ? means.reduce((a, b) => a + b, 0) / means.length : null
}

/** The world as it grew: each state down a line, each situation on it summarized in one row
 *  that opens to its per-model table. The build is the initial state's situation. */
function WorldTimeline({ world, gate, filter, open, onToggle, onToggleState, onOpenRollout, onCompare, openWorkspace, onOpenWorkspace, onOpenRubric }: {
  world: World
  open: Set<string>
  onToggle: (situation: string) => void
  /** open every given situation, or close them all when all are open */
  onToggleState: (situations: string[]) => void
  gate: { passed: boolean; failed_checks: string[] } | null
  filter: StatusFilter
  onOpenRollout: (epId: string) => void
  onCompare: (a: string, b: string) => void
  /** the state or situation whose workspace panel is open */
  openWorkspace?: string
  onOpenWorkspace: (at: string) => void
  onOpenRubric: (rubric: string) => void
}) {
  const states = statesInOrder(world.states)
  const byName = new Map(world.situations.map((sit) => [sit.name, sit]))
  return (
    <ol className="relative space-y-6 before:absolute before:top-2 before:bottom-2 before:left-[5px] before:w-px before:bg-border">
      {states.map((st) => {
        const sits = st.situations.map((n) => byName.get(n)).filter((x): x is WorldSituation => !!x)
        const built = world.states.find((c) => c.parent_state === st.ep_id && c.ep_id === world.build_rollout)
        return (
          <li key={st.ep_id} className="relative pl-6" style={{ marginLeft: `${st.depth * 1.5}rem` }}>
            <span aria-hidden="true" className="absolute top-3 left-0 size-[11px] rounded-full border-2 border-background bg-foreground/70" />
            <div role="button" tabIndex={sits.length ? 0 : -1} aria-expanded={sits.length > 0 && sits.every((x) => open.has(x.name))}
              onClick={() => sits.length && onToggleState(sits.map((x) => x.name))}
              onKeyDown={(e) => { if (e.target === e.currentTarget && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); onToggleState(sits.map((x) => x.name)) } }}
              className={`mb-2 flex flex-wrap items-center gap-x-3 gap-y-1 rounded-md px-2 py-1.5 ${sits.length ? "cursor-pointer hover:bg-muted/60" : ""}`}>
              <h2 className="text-base font-semibold text-foreground">{stateLabel(st, world)}</h2>
              <Button variant={openWorkspace === st.ep_id ? "secondary" : "outline"} size="sm" className="h-8 gap-1.5 px-3 tabular-nums"
                disabled={st.files_count === 0} aria-pressed={openWorkspace === st.ep_id}
                onClick={(e) => { e.stopPropagation(); onOpenWorkspace(st.ep_id) }}>
                <FolderOpen className="size-4" aria-hidden="true" />
                {st.files_count === 0 ? "Workspace empty" : <>Workspace <span className="text-muted-foreground">{st.files_count} {st.files_count === 1 ? "file" : "files"}</span></>}
              </Button>
              <span className="text-xs text-muted-foreground">
                {st.kind === "root" && !world.build_rollout ? "written by hand · " : ""}
                {sits.length} {sits.length === 1 ? "situation" : "situations"}
              </span>
            </div>
            {sits.length === 0 ? (
              <p className="text-sm text-muted-foreground">No situations placed here yet.</p>
            ) : (
              <ul className="divide-y overflow-hidden rounded-lg border bg-card">
                {sits.map((sit) => (
                  <SituationRow key={sit.name} sit={sit} world={world} filter={filter} gate={sit.kind === "build_world" ? gate : null}
                    builtFiles={sit.kind === "build_world" ? built?.files_count ?? null : null}
                    open={open.has(sit.name)} onToggle={() => onToggle(sit.name)}
                    onOpenRollout={onOpenRollout} onCompare={onCompare} onOpenStartKb={onOpenWorkspace} onOpenRubric={onOpenRubric} />
                ))}
              </ul>
            )}
          </li>
        )
      })}
    </ol>
  )
}

function SituationRow({ sit, world, filter, gate, builtFiles, open, onToggle, onOpenRollout, onCompare, onOpenStartKb, onOpenRubric }: {
  sit: WorldSituation
  world: World
  filter: StatusFilter
  gate: { passed: boolean; failed_checks: string[] } | null
  builtFiles: number | null
  open: boolean
  onToggle: () => void
  onOpenRollout: (epId: string) => void
  onCompare: (a: string, b: string) => void
  onOpenStartKb: (situation: string) => void
  onOpenRubric: (rubric: string) => void
}) {
  const headline = situationHeadline(sit)
  const brief = headline.body && headline.body !== headline.shortTitle ? headline.body : ""
  const rollouts = sit.groups.flatMap((g) => g.rollouts)
  const cutoff = rollouts.filter((r) => r.status !== "completed").length
  const judgeErrors = rollouts.filter(rolloutHasJudgeError).length
  const caps = collectCapabilities([sit])
  return (
    <li>
      <div role="button" tabIndex={0} aria-expanded={open} onClick={onToggle}
        onKeyDown={(e) => { if (e.target === e.currentTarget && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); onToggle() } }}
        className="flex min-w-0 cursor-pointer flex-wrap items-center gap-x-2 gap-y-1.5 px-3 py-3 hover:bg-muted/50 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring">
        <span className="flex min-w-48 flex-1 items-center gap-2">
          <ChevronDown className={`size-3.5 shrink-0 text-muted-foreground transition-transform ${open ? "" : "-rotate-90"}`} aria-hidden="true" />
          <span className="truncate text-sm font-medium text-foreground">{headline.shortTitle}</span>
        </span>
        <div onClick={(e) => e.stopPropagation()} className="shrink-0"><TaskTypePill situation={sit} /></div>
        <span className="flex min-w-0 flex-wrap items-center gap-x-2 text-xs text-muted-foreground tabular-nums">
          {rollouts.length === 0 ? "not run yet" : sit.kind === "build_world" ? (
            <>
              <span className="font-mono">{sit.groups[0]?.endpoint}</span>
              {gate && (gate.passed
                ? <span className="text-emerald-700 dark:text-emerald-400">gate passed</span>
                : <span className="text-red-700 dark:text-red-400">gate failed: {gate.failed_checks.join(", ")}</span>)}
              {builtFiles != null && <span>{builtFiles} files written</span>}
            </>
          ) : (
            <>
              <span>{rollouts.length} rollouts</span>
              {sit.groups.map((g) => {
                const avg = groupAverage(g, sit)
                return (
                  <span key={`${g.group}:${g.endpoint}`} className="font-mono">
                    {g.endpoint} ×{g.rollouts.length}{avg != null && <span className="text-foreground"> {avg.toFixed(2)}</span>}
                  </span>
                )
              })}
              {cutoff > 0 && <span className="text-amber-700 dark:text-amber-400">{cutoff} cut off</span>}
              {judgeErrors > 0 && <span className="text-destructive">{judgeErrors} judge {judgeErrors === 1 ? "failure" : "failures"}</span>}
            </>
          )}
        </span>
      </div>
      {open && (
        <div className="space-y-2 border-t bg-muted/20 pb-2">
          {(brief || sit.extra_files.length > 0) && (
            <div className="flex items-start gap-2 px-4 pt-2.5">
              {brief && <p className="max-w-[100ch] text-sm text-muted-foreground">{brief}</p>}
              {sit.extra_files.length > 0 && (
                <Button variant="ghost" size="xs" className="h-5 shrink-0 gap-1 px-1.5 font-mono text-xs text-muted-foreground"
                  onClick={() => onOpenStartKb(sit.name)} title={`Extra files on top of this state: ${sit.extra_files.join(", ")}`}>
                  <FileText className="size-3" aria-hidden="true" />+{sit.extra_files.length}
                </Button>
              )}
            </div>
          )}
          {sit.groups.length > 0 && (
            <Table className="tabular-nums">
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead className="h-8 pl-4 text-xs">Model and its rollouts</TableHead>
                  {caps.map((cap) => (
                    <TableHead key={cap.id} className="h-8 w-32 text-right text-xs">
                      <RubricHeader cap={cap} doc={world.rubric_docs?.[cap.rubric]} onOpen={() => onOpenRubric(cap.rubric)} />
                    </TableHead>
                  ))}
                  <TableHead className="h-8 w-24 pr-4"><span className="sr-only">Actions</span></TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {sit.groups.map((group) => (
                  <Fragment key={`${group.group}:${group.endpoint ?? ""}`}>
                    <TableRow className="hover:bg-transparent">
                      <TableCell className="pl-4 font-mono text-sm font-medium text-foreground">
                        {group.endpoint ?? "Unknown model"}
                        <span className="ml-2 font-sans text-xs font-normal text-muted-foreground">average of {group.rollouts.length}</span>
                      </TableCell>
                      {caps.map((cap) => (
                        <TableCell key={cap.id} className="text-right">
                          <CapabilityScoreCell cell={summarizeGroupCapability(group, cap.id, sit.actor_names)} />
                        </TableCell>
                      ))}
                      <TableCell className="pr-4 text-right">
                        {group.rollouts.length >= 2 && (
                          <Button variant="outline" size="xs" className="h-6 gap-1 px-2 text-xs"
                            onClick={() => onCompare(group.rollouts[0].ep_id, group.rollouts[1].ep_id)}>
                            <Columns2 className="size-3" aria-hidden="true" />Compare
                          </Button>
                        )}
                      </TableCell>
                    </TableRow>
                    {group.rollouts.map((r, idx) => (
                      <TableRow key={r.ep_id} onClick={() => onOpenRollout(r.ep_id)}
                        className={`cursor-pointer border-0 ${filter !== "all" && !matchesFilter(r, filter) ? "opacity-40" : ""}`}>
                        <TableCell className="py-1.5 pl-8">
                          <button type="button" className="flex min-w-0 items-center gap-2 text-left text-sm hover:underline focus-visible:outline-2 focus-visible:outline-ring"
                            onClick={(e) => { e.stopPropagation(); onOpenRollout(r.ep_id) }}>
                            <span className={`size-1.5 shrink-0 rounded-full ${statusDotClass(r.status)}`} aria-hidden="true" />
                            <span className="font-mono font-medium text-foreground">{rolloutLabel(r.ep_id, idx)}</span>
                            <span className="truncate text-xs text-muted-foreground">{rolloutFacts(r).join(" · ")}</span>
                          </button>
                        </TableCell>
                        {caps.map((cap) => (
                          <TableCell key={cap.id} className="py-1.5 text-right"><RolloutScore r={r} capId={cap.id} /></TableCell>
                        ))}
                        <TableCell className="py-1.5 pr-4 text-right text-xs text-muted-foreground">Open →</TableCell>
                      </TableRow>
                    ))}
                  </Fragment>
                ))}
              </TableBody>
            </Table>
          )}
        </div>
      )}
    </li>
  )
}
