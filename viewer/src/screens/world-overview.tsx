import { useQuery } from "@tanstack/react-query"
import { Link, useNavigate } from "@tanstack/react-router"
import {
  AlertCircle,
  AlertTriangle,
  ArrowLeft,
  ChevronDown,
  Columns2,
  FileText,
  GitBranch,
} from "lucide-react"
import { useMemo, useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty"
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import {
  summaryQuery,
  worldQuery,
  worldsQuery,
  type WorldGroup,
  type WorldRollout,
  type WorldSituation,
} from "@/lib/api"
import { fmt, readable } from "@/lib/view"
import type { WorldSearch, WorldViewTab } from "@/router"
import { KBExplorer } from "@/screens/world/kb-explorer"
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
  stateLineage,
  statusDotClass,
  statusLabel,
  unscoredLabel,
  unscoredProblems,
} from "@/screens/world/utils"
import { WorldStateRail } from "@/screens/world/world-graph"
import { WorldTopBar } from "@/screens/world/world-topbar"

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

function summarizeModelCapability(
  groups: { sit: WorldSituation; group: WorldGroup }[],
  capId: string,
): CapabilityCell | null {
  let sum = 0
  let judged = 0
  let expected = 0
  let judgeErrors = 0
  let min = Infinity
  let max = -Infinity
  let any = false
  const unscoredCounts = new Map<string, number>()

  for (const { sit, group } of groups) {
    const cell = summarizeGroupCapability(group, capId, sit.actor_names)
    if (!cell) continue
    any = true
    if (cell.mean !== null) {
      sum += cell.mean * cell.judged
      judged += cell.judged
      if (cell.min !== null && cell.min < min) min = cell.min
      if (cell.max !== null && cell.max > max) max = cell.max
    }
    expected += cell.expected
    judgeErrors += cell.judgeErrors
    for (const u of cell.unscored) {
      unscoredCounts.set(u.reason, (unscoredCounts.get(u.reason) ?? 0) + u.count)
    }
  }

  if (!any) return null
  return {
    mean: judged > 0 ? sum / judged : null,
    min: judged > 0 && Number.isFinite(min) ? min : null,
    max: judged > 0 && Number.isFinite(max) ? max : null,
    judged,
    expected,
    judgeErrors,
    breakdown: [],
    unscored: [...unscoredCounts.entries()].map(([reason, count]) => ({ reason, count })),
  }
}

function rolloutTooltipText(r: WorldRollout, idx: number): string {
  const parts = [`${rolloutLabel(r.ep_id, idx)} · ${statusLabel(r.status)}`]
  if (r.failure) parts.push(r.failure)
  if (r.files_changed.length > 0) {
    parts.push(`${r.files_changed.length} ${r.files_changed.length === 1 ? "file" : "files"} · ${r.words} words`)
  } else if (r.turns > 0) {
    parts.push(`${r.turns} ${r.turns === 1 ? "turn" : "turns"}`)
  }
  const unsReasons = new Set<string>()
  for (const sc of Object.values(r.scores ?? {})) {
    for (const reasons of Object.values(sc.unscored ?? {})) {
      for (const reason of unscoredProblems(reasons)) unsReasons.add(reason)
    }
  }
  if (unsReasons.size > 0) parts.push([...unsReasons].map((reason) => unscoredLabel(reason)).join(", "))
  else if (rolloutHasJudgeError(r)) parts.push("Judge error")
  return parts.join(" · ")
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
          className="h-5 border-destructive/40 bg-destructive/10 px-1.5 font-normal text-[11px] text-destructive"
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
  const { data: summary } = useQuery(summaryQuery)
  const { data, isPending, error } = useQuery(worldQuery(worldName, judges))

  const summaryWorld = useMemo(
    () => summary?.worlds.find((w) => w.name === worldName) ?? null,
    [summary?.worlds, worldName],
  )
  const worldErrors = useMemo(
    () => (summary?.errors ?? []).filter((e) => e.world === worldName),
    [summary?.errors, worldName],
  )

  const [railOpen, setRailOpen] = useState(false)
  const [filter, setFilter] = useState<StatusFilter>("all")
  const [rubricOpen, setRubricOpen] = useState<string | null>(null)

  const states = useMemo(() => data?.states ?? [], [data])

  const activeState = useMemo(() => {
    if (!states.length) return null
    if (search.state) {
      const exact = states.find((s) => s.ep_id === search.state)
      if (exact) return exact
    }
    return states[0]
  }, [states, search.state])

  const activeStateId = activeState?.ep_id ?? data?.root?.ep_id ?? undefined

  const lineage = useMemo(
    () => stateLineage(activeStateId, states),
    [activeStateId, states],
  )

  const activeSituations = useMemo(() => {
    if (!data) return []
    if (!activeStateId || states.length <= 1) return data.situations
    return data.situations.filter((s) => s.parent_ep === activeStateId)
  }, [data, activeStateId, states.length])

  const viewingStartKbSituation = useMemo(
    () => (search.kb ? data?.situations.find((s) => s.name === search.kb) ?? null : null),
    [data, search.kb],
  )

  const activeTab: WorldViewTab = search.kb ? "kb" : search.wtab ?? "situations"

  const filterCounts = useMemo(() => {
    let all = 0
    let cutoff = 0
    let judgeErr = 0
    for (const s of activeSituations) {
      for (const g of s.groups) {
        for (const r of g.rollouts) {
          all += 1
          if (r.status !== "completed") cutoff += 1
          if (rolloutHasJudgeError(r)) judgeErr += 1
        }
      }
    }
    return { all, cutoff, judgeErr }
  }, [activeSituations])

  const capabilities = useMemo(() => collectCapabilities(activeSituations), [activeSituations])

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
    for (const sit of activeSituations) {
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
  }, [activeSituations])

  const multiModel = modelSummaries.length > 1
  const sharedEndpoint = modelSummaries.length === 1 ? modelSummaries[0].endpoint : null

  const situationRows = useMemo(() => {
    const rows: { sit: WorldSituation; group: WorldGroup | null; key: string }[] = []
    for (const sit of activeSituations) {
      if (sit.groups.length === 0) {
        if (filter === "all") rows.push({ sit, group: null, key: sit.name })
        continue
      }
      for (const group of sit.groups) {
        const matching = group.rollouts.filter((r) => matchesFilter(r, filter))
        if (filter !== "all" && matching.length === 0) continue
        rows.push({ sit, group, key: `${sit.name}:${group.group}:${group.endpoint ?? ""}` })
      }
    }
    return rows
  }, [activeSituations, filter])

  const openCompare = (a: string, b: string) => {
    navigate({
      to: FROM,
      params: { world: worldName },
      search: (prev) => ({ judges: prev.judges, ep: a, compare: b }),
    })
  }

  const selectState = (epId: string) => {
    navigate({
      to: FROM,
      params: { world: worldName },
      search: (prev) => ({
        judges: prev.judges,
        state: epId,
        wtab: prev.wtab,
      }),
    })
  }

  const selectTab = (tab: WorldViewTab) => {
    navigate({
      to: FROM,
      params: { world: worldName },
      search: (prev) => ({
        judges: prev.judges,
        state: prev.state,
        wtab: tab === "situations" ? undefined : tab,
        kb: undefined,
      }),
    })
  }

  const openSituationStartKb = (sitName: string) => {
    navigate({
      to: FROM,
      params: { world: worldName },
      search: (prev) => ({
        judges: prev.judges,
        state: prev.state,
        wtab: "kb",
        kb: sitName,
      }),
    })
  }

  const openRollout = (epId: string) => {
    navigate({
      to: FROM,
      params: { world: worldName },
      search: (prev) => ({ judges: prev.judges, ep: epId }),
    })
  }

  const stateFileCount = activeState?.files_count ?? data?.root?.files.length ?? 0

  const lineageText = useMemo(() => {
    if (!data || lineage.length === 0) return "Initial state"
    return lineage
      .map((st) => (st.kind === "root" ? "Initial state" : stateLabel(st, data)))
      .join(" › ")
  }, [data, lineage])

  return (
    <div className="flex min-h-full flex-col">
      <WorldTopBar
        left={
          <>
            {worlds.length > 1 && worlds.some((w) => w.name === worldName) ? (
              <Select
                value={worldName}
                onValueChange={(v) => navigate({ to: FROM, params: { world: v } })}
              >
                <SelectTrigger
                  size="sm"
                  className="h-7 w-auto gap-1.5 border-transparent px-2 text-sm font-semibold hover:bg-muted"
                  aria-label="Active world"
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {worlds.map((w) => (
                    <SelectItem key={w.name} value={w.name} className="text-xs">
                      {w.name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            ) : (
              <span className="truncate px-1 text-sm font-semibold tracking-tight text-foreground">
                {worldName}
              </span>
            )}

            {data?.split && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <Badge variant="outline" className="h-5 cursor-help px-1.5 font-mono text-[10px] font-normal">
                    {data.split}
                  </Badge>
                </TooltipTrigger>
                <TooltipContent>
                  {data.split === "dev"
                    ? "Development split used for iteration, not held-out evaluation."
                    : "Evaluation split for this world."}
                </TooltipContent>
              </Tooltip>
            )}

            {data && states.length > 0 && activeState && (
              <>
                <span className="text-muted-foreground/50 select-none" aria-hidden="true">
                  /
                </span>

                {states.length > 1 ? (
                  <DropdownMenu>
                    <DropdownMenuTrigger asChild>
                      <Button
                        variant="ghost"
                        size="xs"
                        className="h-7 max-w-72 gap-1 px-2 text-xs font-medium text-foreground"
                        aria-label="Switch world state"
                      >
                        <span className="truncate">{lineageText}</span>
                        <ChevronDown className="size-3 shrink-0 text-muted-foreground" aria-hidden="true" />
                      </Button>
                    </DropdownMenuTrigger>
                    <DropdownMenuContent align="start" className="w-72">
                      <DropdownMenuLabel>World states</DropdownMenuLabel>
                      <DropdownMenuSeparator />
                      {states.map((st) => {
                        const isCur = st.ep_id === activeState.ep_id
                        const name = st.kind === "root" ? "Initial state" : stateLabel(st, data)
                        return (
                          <DropdownMenuItem
                            key={st.ep_id}
                            onSelect={() => selectState(st.ep_id)}
                            className={`text-xs ${isCur ? "bg-accent font-medium" : ""}`}
                          >
                            <span className="truncate" style={{ paddingLeft: st.depth * 10 }}>
                              {st.depth > 0 ? "↳ " : ""}
                              {name}
                            </span>
                            <span className="ml-auto shrink-0 font-mono text-[11px] text-muted-foreground tabular-nums">
                              {st.files_count} {st.files_count === 1 ? "file" : "files"} · {st.situations.length}{" "}
                              {st.situations.length === 1 ? "situation" : "situations"}
                            </span>
                          </DropdownMenuItem>
                        )
                      })}
                    </DropdownMenuContent>
                  </DropdownMenu>
                ) : (
                  <Tooltip>
                    <TooltipTrigger asChild>
                      <span className="max-w-72 cursor-help truncate px-1 text-xs font-medium text-foreground">
                        {lineageText}
                      </span>
                    </TooltipTrigger>
                    <TooltipContent>A saved KB checkpoint that situations branch from.</TooltipContent>
                  </Tooltip>
                )}

                {states.length > 1 && (
                  <Button
                    variant={railOpen ? "secondary" : "outline"}
                    size="xs"
                    className="h-7 gap-1.5 px-2 text-xs tabular-nums"
                    onClick={() => setRailOpen((o) => !o)}
                    aria-expanded={railOpen}
                  >
                    <GitBranch className="size-3" aria-hidden="true" />
                    <span>{states.length} states</span>
                  </Button>
                )}
              </>
            )}
          </>
        }
        right={
          <>
            {sharedEndpoint && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <span className="mr-1 hidden cursor-help border-b border-dotted border-muted-foreground/40 text-xs text-muted-foreground md:inline-block">
                    Model under test: <span className="font-mono text-foreground">{sharedEndpoint}</span>
                  </span>
                </TooltipTrigger>
                <TooltipContent>Played the subject actor(s) in every rollout at this state.</TooltipContent>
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
        {railOpen && data && activeStateId && (
          <WorldStateRail
            world={data}
            activeStateId={activeStateId}
            onSelectState={selectState}
            onClose={() => setRailOpen(false)}
          />
        )}

        <main className="min-w-0 flex-1">
          <div className="mx-auto flex w-full max-w-[1380px] flex-col gap-5 px-4 py-4">
            {error || (data && !data.root && data.situations.length === 0 && (data.status === "error" || summaryWorld?.status === "error")) ? (
              <div className="space-y-4 rounded-lg border border-destructive/35 bg-card p-5">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="flex items-start gap-2.5">
                    <AlertCircle className="mt-0.5 size-4 shrink-0 text-destructive" aria-hidden="true" />
                    <div className="space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <h1 className="text-sm font-semibold text-foreground">{worldName}</h1>
                        <Badge
                          variant="outline"
                          className="h-4.5 border-destructive/35 bg-destructive/10 px-1.5 font-mono text-[10px] text-destructive"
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
                            <Badge variant="outline" className="h-4 px-1.5 font-mono text-[10px]">
                              {e.source}
                            </Badge>
                            <span className="font-mono text-[11px] text-muted-foreground">{e.kind}</span>
                            <span className="text-foreground">{e.summary}</span>
                          </div>
                          {e.detail && (
                            <pre className="max-h-56 overflow-auto rounded border bg-muted/35 p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-anywhere text-muted-foreground">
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
                      <span className="font-mono text-[11px]">
                        {summaryWorld.gate.failed_checks.join(", ")}
                      </span>
                    ) : (
                      <span className="min-w-0 flex-1 truncate">{summaryWorld.error || "Check failed"}</span>
                    )}
                  </div>
                )}
                {/* State-level tabs + compact right-aligned filter */}
                <div className="flex flex-wrap items-center justify-between gap-3 border-b">
                  <Tabs value={activeTab} onValueChange={(v) => selectTab(v as WorldViewTab)}>
                    <TabsList variant="line" aria-label="World state sections" className="h-9">
                      <TabsTrigger value="situations" className="px-3 text-xs">
                        Situations ({activeSituations.length})
                      </TabsTrigger>
                      <TabsTrigger value="kb" className="px-3 text-xs">
                        KB at this state ({stateFileCount} {stateFileCount === 1 ? "file" : "files"})
                      </TabsTrigger>
                    </TabsList>
                  </Tabs>

                  {activeTab === "situations" && filterCounts.all > 0 && (
                    <div className="pb-1.5">
                      <ToggleGroup
                        type="single"
                        variant="outline"
                        size="sm"
                        spacing={0}
                        value={filter}
                        onValueChange={(v) => v && setFilter(v as StatusFilter)}
                        aria-label="Filter situations"
                      >
                        <ToggleGroupItem value="all" className="h-6 px-2 text-xs tabular-nums">
                          All {filterCounts.all}
                        </ToggleGroupItem>
                        <ToggleGroupItem value="cutoff" className="h-6 px-2 text-xs tabular-nums">
                          Cut off {filterCounts.cutoff}
                        </ToggleGroupItem>
                        <ToggleGroupItem value="judge_err" className="h-6 px-2 text-xs tabular-nums">
                          Judge failures {filterCounts.judgeErr}
                        </ToggleGroupItem>
                      </ToggleGroup>
                    </div>
                  )}
                </div>

                {activeTab === "situations" ? (
                  activeSituations.length === 0 ? (
                    <Empty className="border">
                      <EmptyHeader>
                        <EmptyTitle>No situations at this state</EmptyTitle>
                        <EmptyDescription>
                          Run <code className="font-mono">wa-bench situate --world {data.name}</code> to place a
                          situation at this KB state.
                        </EmptyDescription>
                      </EmptyHeader>
                    </Empty>
                  ) : (
                    <>
                      {/* High-level Model Summary across all situations at this state */}
                      {modelSummaries.length > 0 && (
                        <section className="overflow-hidden rounded-lg border bg-card">
                          <div className="border-b bg-muted/20 px-4 py-2 text-[11px] font-medium tracking-wide text-muted-foreground uppercase">
                            Overview across {activeSituations.length}{" "}
                            {activeSituations.length === 1 ? "situation" : "situations"}
                          </div>
                          <Table className="tabular-nums">
                            <TableHeader>
                              <TableRow className="hover:bg-transparent">
                                <TableHead className="pl-4 text-xs">Model</TableHead>
                                <TableHead className="text-xs">Rollouts</TableHead>
                                {capabilities.length > 0 ? (
                                  capabilities.map((cap) => (
                                    <TableHead key={cap.id} className="w-32 pr-4 text-right text-xs">
                                      <button
                                        type="button"
                                        onClick={
                                          data.rubric_docs?.[cap.rubric]
                                            ? () => setRubricOpen(cap.rubric)
                                            : undefined
                                        }
                                        className="cursor-pointer border-b border-dotted border-muted-foreground/40 text-xs font-medium text-foreground hover:text-foreground/80"
                                      >
                                        {cap.label}
                                      </button>
                                    </TableHead>
                                  ))
                                ) : (
                                  <TableHead className="pr-4 text-right text-xs">Judging</TableHead>
                                )}
                              </TableRow>
                            </TableHeader>
                            <TableBody>
                              {modelSummaries.map((m) => (
                                <TableRow key={m.endpoint} className="hover:bg-transparent">
                                  <TableCell className="pl-4 font-mono text-xs font-semibold text-foreground">
                                    {m.endpoint}
                                  </TableCell>
                                  <TableCell className="text-xs text-muted-foreground">
                                    <span className="font-medium text-foreground">
                                      {m.completed}/{m.total}
                                    </span>{" "}
                                    completed
                                    {m.cutoff > 0 && (
                                      <span className="ml-1.5 text-amber-700 dark:text-amber-400">
                                        · {m.cutoff} cut off
                                      </span>
                                    )}
                                    {m.judgeErrors > 0 && (
                                      <span className="ml-1.5 text-destructive">
                                        · {m.judgeErrors} judge {m.judgeErrors === 1 ? "failure" : "failures"}
                                      </span>
                                    )}
                                  </TableCell>
                                  {capabilities.length > 0 ? (
                                    capabilities.map((cap) => (
                                      <TableCell key={cap.id} className="pr-4 text-right">
                                        <CapabilityScoreCell
                                          cell={summarizeModelCapability(m.groups, cap.id)}
                                        />
                                      </TableCell>
                                    ))
                                  ) : (
                                    <TableCell className="pr-4 text-right text-xs text-muted-foreground">
                                      Not judged yet
                                    </TableCell>
                                  )}
                                </TableRow>
                              ))}
                            </TableBody>
                          </Table>
                        </section>
                      )}

                      {/* Compact 1-row-per-situation table — click a row to open #0 directly */}
                      <section className="overflow-hidden rounded-lg border bg-card">
                        {situationRows.length === 0 ? (
                          <div className="px-4 py-6 text-center text-xs text-muted-foreground">
                            No situations match this filter.
                          </div>
                        ) : (
                          <Table className="tabular-nums">
                            <TableHeader>
                              <TableRow className="hover:bg-transparent">
                                <TableHead className="pl-4 text-xs">Situation</TableHead>
                                {multiModel && <TableHead className="text-xs">Model</TableHead>}
                                <TableHead className="text-xs">Rollouts</TableHead>
                                {capabilities.map((cap) => {
                                  const doc = data.rubric_docs?.[cap.rubric]
                                  return (
                                    <TableHead key={cap.id} className="w-32 text-right text-xs">
                                      <HoverCard openDelay={120} closeDelay={80}>
                                        <HoverCardTrigger asChild>
                                          <button
                                            type="button"
                                            onClick={doc ? () => setRubricOpen(cap.rubric) : undefined}
                                            className="cursor-pointer border-b border-dotted border-muted-foreground/40 text-xs font-medium text-foreground hover:text-foreground/80"
                                          >
                                            {cap.label}
                                          </button>
                                        </HoverCardTrigger>
                                        {doc && (
                                          <HoverCardContent align="end" className="w-72 space-y-1.5 text-xs">
                                            <div className="font-semibold text-foreground">{doc.title}</div>
                                            <p className="text-muted-foreground">{rubricExcerpt(doc.markdown, cap.id)}</p>
                                            <p className="text-[11px] text-muted-foreground">
                                              Click header to read full rubric.
                                            </p>
                                          </HoverCardContent>
                                        )}
                                      </HoverCard>
                                    </TableHead>
                                  )
                                })}
                                <TableHead className="w-24 pr-4 text-right text-xs">
                                  <span className="sr-only">Actions</span>
                                </TableHead>
                              </TableRow>
                            </TableHeader>
                            <TableBody>
                              {situationRows.map(({ sit, group, key }) => {
                                const headline = situationHeadline(sit)
                                const rollouts = group?.rollouts ?? []
                                const firstTarget =
                                  rollouts.find((r) => matchesFilter(r, filter)) ?? rollouts[0] ?? null
                                return (
                                  <TableRow
                                    key={key}
                                    onClick={firstTarget ? () => openRollout(firstTarget.ep_id) : undefined}
                                    className={firstTarget ? "cursor-pointer" : undefined}
                                  >
                                    <TableCell className="max-w-lg pl-4">
                                      <div className="flex min-w-0 items-center gap-2">
                                        <div className="shrink-0" onClick={(e) => e.stopPropagation()}>
                                          <TaskTypePill situation={sit} />
                                        </div>
                                        <span className="truncate text-xs font-medium text-foreground">
                                          {headline.shortTitle}
                                        </span>
                                        {sit.extra_files.length > 0 && (
                                          <Tooltip>
                                            <TooltipTrigger asChild>
                                              <Button
                                                variant="ghost"
                                                size="xs"
                                                className="h-5 shrink-0 gap-1 px-1.5 font-mono text-[10px] text-muted-foreground"
                                                onClick={(e) => {
                                                  e.stopPropagation()
                                                  openSituationStartKb(sit.name)
                                                }}
                                              >
                                                <FileText className="size-3" aria-hidden="true" />
                                                +{sit.extra_files.length}
                                              </Button>
                                            </TooltipTrigger>
                                            <TooltipContent>
                                              Extra files added on top of this state: {sit.extra_files.join(", ")}
                                            </TooltipContent>
                                          </Tooltip>
                                        )}
                                      </div>
                                    </TableCell>

                                    {multiModel && (
                                      <TableCell className="font-mono text-xs text-muted-foreground">
                                        {group?.endpoint ?? "–"}
                                      </TableCell>
                                    )}

                                    <TableCell onClick={(e) => e.stopPropagation()}>
                                      {rollouts.length === 0 ? (
                                        <span className="text-xs text-muted-foreground">Not run yet</span>
                                      ) : rollouts.length > 8 ? (
                                        (() => {
                                          const completed = rollouts.filter((r) => r.status === "completed").length
                                          const outliers = rollouts
                                            .map((r, idx) => ({ r, idx }))
                                            .filter(({ r }) => r.status !== "completed" || rolloutHasJudgeError(r))
                                            .slice(0, 6)
                                          return (
                                            <div className="flex flex-wrap items-center gap-1.5 text-xs">
                                              <span className="font-mono text-muted-foreground tabular-nums">
                                                {completed}/{rollouts.length} ok
                                              </span>
                                              {outliers.map(({ r, idx }) => (
                                                <Tooltip key={r.ep_id}>
                                                  <TooltipTrigger asChild>
                                                    <button
                                                      type="button"
                                                      onClick={() => openRollout(r.ep_id)}
                                                      className={`inline-flex h-6 items-center gap-1 rounded border bg-background px-1.5 font-mono text-[11px] transition-colors hover:bg-muted ${
                                                        rolloutHasJudgeError(r) ? "border-destructive/50" : "border-border"
                                                      }`}
                                                    >
                                                      <span className={`size-1.5 rounded-full ${statusDotClass(r.status)}`} />
                                                      <span>{rolloutLabel(r.ep_id, idx)}</span>
                                                    </button>
                                                  </TooltipTrigger>
                                                  <TooltipContent>{rolloutTooltipText(r, idx)}</TooltipContent>
                                                </Tooltip>
                                              ))}
                                            </div>
                                          )
                                        })()
                                      ) : (
                                        <div className="flex flex-wrap items-center gap-1">
                                          {rollouts.map((r, idx) => {
                                            const dimmed = filter !== "all" && !matchesFilter(r, filter)
                                            const hasErr = rolloutHasJudgeError(r)
                                            return (
                                              <Tooltip key={r.ep_id}>
                                                <TooltipTrigger asChild>
                                                  <button
                                                    type="button"
                                                    onClick={() => openRollout(r.ep_id)}
                                                    className={`inline-flex h-6 items-center gap-1 rounded border bg-background px-1.5 font-mono text-[11px] transition-colors hover:bg-muted ${
                                                      dimmed ? "opacity-35" : ""
                                                    } ${hasErr ? "border-destructive/50" : "border-border"}`}
                                                  >
                                                    <span className={`size-1.5 rounded-full ${statusDotClass(r.status)}`} />
                                                    <span>{rolloutLabel(r.ep_id, idx)}</span>
                                                  </button>
                                                </TooltipTrigger>
                                                <TooltipContent>{rolloutTooltipText(r, idx)}</TooltipContent>
                                              </Tooltip>
                                            )
                                          })}
                                        </div>
                                      )}
                                    </TableCell>

                                    {capabilities.map((cap) => (
                                      <TableCell key={cap.id} className="text-right">
                                        <CapabilityScoreCell
                                          cell={
                                            group
                                              ? summarizeGroupCapability(group, cap.id, sit.actor_names)
                                              : null
                                          }
                                        />
                                      </TableCell>
                                    ))}

                                    <TableCell
                                      className="pr-4 text-right"
                                      onClick={(e) => e.stopPropagation()}
                                    >
                                      {rollouts.length >= 2 && (
                                        <Button
                                          variant="outline"
                                          size="xs"
                                          className="h-6 gap-1 px-2 text-xs"
                                          onClick={() => openCompare(rollouts[0].ep_id, rollouts[1].ep_id)}
                                        >
                                          <Columns2 className="size-3" aria-hidden="true" />
                                          Compare
                                        </Button>
                                      )}
                                    </TableCell>
                                  </TableRow>
                                )
                              })}
                            </TableBody>
                          </Table>
                        )}
                      </section>
                    </>
                  )
                ) : (
                  <div className="space-y-3">
                    {viewingStartKbSituation && (
                      <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border bg-muted/30 px-3 py-2 text-xs">
                        <span>
                          Viewing starting KB for{" "}
                          <span className="font-medium text-foreground">
                            {situationHeadline(viewingStartKbSituation).shortTitle}
                          </span>{" "}
                          ({viewingStartKbSituation.extra_files.length} extra{" "}
                          {viewingStartKbSituation.extra_files.length === 1 ? "file" : "files"}).
                        </span>
                        <Button
                          variant="ghost"
                          size="xs"
                          className="h-6 gap-1 text-xs"
                          onClick={() => selectTab("kb")}
                        >
                          <ArrowLeft className="size-3" aria-hidden="true" />
                          State KB
                        </Button>
                      </div>
                    )}
                    <KBExplorer
                      worldName={worldName}
                      at={viewingStartKbSituation?.name ?? activeStateId}
                    />
                  </div>
                )}
              </>
            )}
          </div>
        </main>
      </div>

      <RubricDialog
        rubric={rubricOpen}
        docs={data?.rubric_docs}
        onClose={() => setRubricOpen(null)}
      />
    </div>
  )
}
