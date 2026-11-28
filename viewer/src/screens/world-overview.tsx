import { useQuery } from "@tanstack/react-query"
import { Link, useNavigate } from "@tanstack/react-router"
import {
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
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import {
  Table,
  TableBody,
  TableCell,
  TableFooter,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import {
  worldQuery,
  worldsQuery,
  type WorldGroup,
  type WorldRollout,
  type WorldSituation,
} from "@/lib/api"
import { fmt } from "@/lib/view"
import type { WorldSearch, WorldViewTab } from "@/router"
import { KBExplorer } from "@/screens/world/kb-explorer"
import { TaskTypePill } from "@/screens/world/task-type-pill"
import {
  actorName,
  formatMetricColHeader,
  groupMetricColumns,
  metricValueClass,
  rolloutHasJudgeError,
  rolloutLabel,
  shortErrorBadge,
  situationHeadline,
  stateLabel,
  stateLineage,
  statusBadgeClass,
} from "@/screens/world/utils"
import { WorldStateRail } from "@/screens/world/world-graph"
import { WorldTopBar } from "@/screens/world/world-topbar"

const FROM = "/world/$world" as const

type StatusFilter = "all" | "cutoff" | "judge_err"

function matchesFilter(r: WorldRollout, filter: StatusFilter): boolean {
  if (filter === "all") return true
  if (filter === "cutoff") return r.status !== "completed"
  if (filter === "judge_err") return rolloutHasJudgeError(r)
  return true
}

function groupSummaryParts(group: WorldGroup, showRound: boolean): {
  endpoint: string | null
  round: string | null
  completed: string
  judgeErr: string | null
} {
  const total = group.size ?? group.rollouts.length
  const judgeErrRollouts = group.rollouts.filter(rolloutHasJudgeError).length
  const round =
    showRound && group.round !== null && group.round !== undefined && group.round !== ""
      ? `Round ${String(group.round).replace(/^r/i, "")}`
      : null
  return {
    endpoint: group.endpoint || null,
    round,
    completed: `${group.stats.completed}/${total} completed`,
    judgeErr:
      judgeErrRollouts > 0
        ? `${judgeErrRollouts} ${judgeErrRollouts === 1 ? "judge error" : "judge errors"}`
        : null,
  }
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

  const [railOpen, setRailOpen] = useState(false)
  const [filter, setFilter] = useState<StatusFilter>("all")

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
    <div className="flex min-h-screen flex-col">
      <WorldTopBar
        showLegacyLink
        left={
          <>
            {worlds.length > 1 ? (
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
                      <span>{w.name}</span>
                      <span className="ml-2 font-mono text-muted-foreground tabular-nums">
                        {w.rollouts}
                      </span>
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            ) : (
              <span className="truncate text-sm font-semibold tracking-tight text-foreground">
                {worldName}
              </span>
            )}

            {data?.split && (
              <Badge variant="outline" className="h-5 px-1.5 font-mono text-[10px] font-normal">
                {data.split}
              </Badge>
            )}

            {data && states.length > 0 && activeState && (
              <>
                <span className="text-muted-foreground/50 select-none" aria-hidden="true">
                  /
                </span>

                {/* Clean lineage breadcrumb + quick state switcher */}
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
                            <span
                              className="truncate"
                              style={{ paddingLeft: st.depth * 10 }}
                            >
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
                  <span className="px-1 font-mono text-xs text-muted-foreground">
                    {lineageText}
                  </span>
                )}

                <Button
                  variant={railOpen ? "secondary" : "outline"}
                  size="xs"
                  className="h-7 gap-1.5 px-2 text-xs tabular-nums"
                  onClick={() => setRailOpen((o) => !o)}
                  aria-expanded={railOpen}
                >
                  <GitBranch className="size-3" aria-hidden="true" />
                  <span>
                    {states.length} {states.length === 1 ? "state" : "states"}
                  </span>
                </Button>
              </>
            )}
          </>
        }
        right={
          <>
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

      {/* Main body: optional docked vertical Metro-Line rail on left + active state workspace */}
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
          <div className="mx-auto flex w-full max-w-[1380px] flex-col gap-4 px-4 py-4">
            {error ? (
              <div className="rounded-md border border-destructive/30 bg-destructive/10 p-4 text-sm text-destructive">
                {String(error.message)}
              </div>
            ) : isPending || !data ? (
              <div className="space-y-4">
                <Skeleton className="h-9 w-80" />
                <Skeleton className="h-56 w-full" />
                <Skeleton className="h-56 w-full" />
              </div>
            ) : (
              <>
                {/* State-level tabs + compact right-aligned filter */}
                <div className="flex flex-wrap items-center justify-between gap-3 border-b">
                  <div role="tablist" aria-label="World state sections" className="flex items-center gap-1">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={activeTab === "situations"}
                      onClick={() => selectTab("situations")}
                      className={`relative px-3 py-2 text-xs font-medium transition-colors ${
                        activeTab === "situations"
                          ? "text-foreground after:absolute after:inset-x-0 after:bottom-0 after:h-0.5 after:bg-foreground"
                          : "text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      Situations ({activeSituations.length})
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={activeTab === "kb"}
                      onClick={() => selectTab("kb")}
                      className={`relative px-3 py-2 text-xs font-medium transition-colors ${
                        activeTab === "kb"
                          ? "text-foreground after:absolute after:inset-x-0 after:bottom-0 after:h-0.5 after:bg-foreground"
                          : "text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      KB at this state ({stateFileCount} {stateFileCount === 1 ? "file" : "files"})
                    </button>
                  </div>

                  {activeTab === "situations" && filterCounts.all > 0 && (
                    <div className="pb-1.5">
                      <ToggleGroup
                        type="single"
                        variant="outline"
                        size="sm"
                        spacing={0}
                        value={filter}
                        onValueChange={(v) => v && setFilter(v as StatusFilter)}
                        aria-label="Filter rollouts"
                      >
                        <ToggleGroupItem value="all" className="h-6 px-2 text-xs tabular-nums">
                          All {filterCounts.all}
                        </ToggleGroupItem>
                        <ToggleGroupItem value="cutoff" className="h-6 px-2 text-xs tabular-nums">
                          Cut off {filterCounts.cutoff}
                        </ToggleGroupItem>
                        <ToggleGroupItem value="judge_err" className="h-6 px-2 text-xs tabular-nums">
                          Judge errors {filterCounts.judgeErr}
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
                          situation here.
                        </EmptyDescription>
                      </EmptyHeader>
                    </Empty>
                  ) : (
                    <div className="space-y-5">
                      {activeSituations.map((situation) => (
                        <SituationBlock
                          key={situation.name}
                          worldName={worldName}
                          situation={situation}
                          filter={filter}
                          onOpenRollout={openRollout}
                          onOpenCompare={openCompare}
                          onOpenStartKb={() => openSituationStartKb(situation.name)}
                        />
                      ))}
                    </div>
                  )
                ) : (
                  <div className="space-y-3">
                    {viewingStartKbSituation && (
                      <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border bg-muted/30 px-3 py-1.5 text-xs">
                        <div className="flex items-center gap-2">
                          <FileText className="size-3.5 text-muted-foreground" aria-hidden="true" />
                          <span className="font-medium text-foreground">
                            Start KB · {situationHeadline(viewingStartKbSituation).shortTitle}
                          </span>
                          {viewingStartKbSituation.extra_files.length > 0 && (
                            <Badge variant="secondary" className="h-4 px-1.5 font-mono text-[10px]">
                              +{viewingStartKbSituation.extra_files.length}{" "}
                              {viewingStartKbSituation.extra_files.length === 1 ? "file" : "files"}
                            </Badge>
                          )}
                        </div>
                        <Button
                          variant="ghost"
                          size="xs"
                          className="h-6 text-xs"
                          onClick={() => selectTab("kb")}
                        >
                          <ArrowLeft className="size-3" aria-hidden="true" />
                          Back to state KB
                        </Button>
                      </div>
                    )}

                    <KBExplorer worldName={worldName} at={search.kb || activeStateId} />
                  </div>
                )}
              </>
            )}
          </div>
        </main>
      </div>
    </div>
  )
}

function GroupSummaryMeta({ group, showRound }: { group: WorldGroup; showRound: boolean }) {
  const parts = groupSummaryParts(group, showRound)
  return (
    <span className="inline-flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-muted-foreground tabular-nums">
      {parts.endpoint && (
        <Tooltip>
          <TooltipTrigger asChild>
            <span className="cursor-help border-b border-dotted border-muted-foreground/40">
              Model under test: <span className="font-mono text-foreground/90">{parts.endpoint}</span>
            </span>
          </TooltipTrigger>
          <TooltipContent className="max-w-64 flex-col items-start gap-0.5 p-2 text-left leading-relaxed">
            <div className="font-semibold">Model under test</div>
            <p className="text-[11px] opacity-90">
              Played the subject actor(s) in every rollout of this group.
            </p>
          </TooltipContent>
        </Tooltip>
      )}
      {parts.round && (
        <>
          <span aria-hidden="true">·</span>
          <span>{parts.round}</span>
        </>
      )}
      <span aria-hidden="true">·</span>
      <span>{parts.completed}</span>
      {parts.judgeErr && (
        <>
          <span aria-hidden="true">·</span>
          <span className="text-destructive">{parts.judgeErr}</span>
        </>
      )}
    </span>
  )
}

function SituationBlock({
  worldName,
  situation,
  filter,
  onOpenRollout,
  onOpenCompare,
  onOpenStartKb,
}: {
  worldName: string
  situation: WorldSituation
  filter: StatusFilter
  onOpenRollout: (epId: string) => void
  onOpenCompare: (a: string, b: string) => void
  onOpenStartKb: () => void
}) {
  const [expandedBrief, setExpandedBrief] = useState(false)
  const { title, body, bodyLabel } = situationHeadline(situation)
  const isLongBody = body.length > 520 || body.split("\n").length > 4
  const extraCount = situation.extra_files?.length ?? 0
  const singleGroup = situation.groups.length === 1 ? situation.groups[0] : null
  const multipleRounds = new Set(situation.groups.map((g) => g.round).filter((r) => r !== null && r !== undefined)).size > 1
  const allRollouts = situation.groups.flatMap((g) => g.rollouts)

  return (
    <section className="overflow-hidden rounded-lg border bg-card">
      <div className="space-y-2 px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          {/* Task Type front & center first, right beside the specific Situation headline (when distinct) */}
          <TaskTypePill situation={situation} />

          {title && <h2 className="text-sm font-semibold tracking-tight text-foreground">{title}</h2>}

          {extraCount > 0 && (
            <Badge variant="secondary" className="h-5 px-1.5 font-mono text-[10px] font-normal">
              +{extraCount} {extraCount === 1 ? "file" : "files"}
            </Badge>
          )}

          <div className="ml-auto flex flex-wrap items-center gap-2.5">
            {singleGroup && <GroupSummaryMeta group={singleGroup} showRound={multipleRounds} />}
            {extraCount > 0 && (
              <Button variant="outline" size="xs" className="h-6 text-xs" onClick={onOpenStartKb}>
                Start KB
              </Button>
            )}
            {allRollouts.length >= 2 && (
              <Button
                variant="outline"
                size="xs"
                className="h-6 gap-1 text-xs"
                onClick={() => onOpenCompare(allRollouts[0].ep_id, allRollouts[1].ep_id)}
              >
                <Columns2 className="size-3" aria-hidden="true" />
                Compare
              </Button>
            )}
          </div>
        </div>

        {body && (
          <div className="text-xs leading-relaxed text-muted-foreground">
            <p className={isLongBody && !expandedBrief ? "line-clamp-4 whitespace-pre-line" : "whitespace-pre-line"}>
              <span className="mr-1.5 font-medium text-foreground/75">{bodyLabel}:</span>
              {body}
            </p>
            {isLongBody && (
              <button
                type="button"
                onClick={() => setExpandedBrief((v) => !v)}
                className="mt-0.5 text-[11px] font-medium text-foreground/75 hover:text-foreground"
              >
                {expandedBrief ? "Show less" : "Show full prompt"}
              </button>
            )}
          </div>
        )}
      </div>

      {situation.groups.length === 0 ? (
        <div className="border-t px-4 py-4 text-xs text-muted-foreground">
          No rollouts recorded. Run <code className="font-mono">wa-bench run --world {worldName}</code>.
        </div>
      ) : (
        <div className="divide-y border-t">
          {situation.groups.map((group) => (
            <GroupTable
              key={group.group}
              worldName={worldName}
              group={group}
              actorNames={situation.actor_names}
              showGroupSubheader={situation.groups.length > 1}
              showRound={multipleRounds}
              filter={filter}
              onOpenRollout={onOpenRollout}
            />
          ))}
        </div>
      )}
    </section>
  )
}

function GroupTable({
  worldName,
  group,
  actorNames,
  showGroupSubheader,
  showRound,
  filter,
  onOpenRollout,
}: {
  worldName: string
  group: WorldGroup
  actorNames: Record<string, string>
  showGroupSubheader: boolean
  showRound: boolean
  filter: StatusFilter
  onOpenRollout: (epId: string) => void
}) {
  const columns = useMemo(() => groupMetricColumns(group), [group])

  // Build actor super-header groups when multiple actors are scored side-by-side (e.g. Clerk | Courier).
  const actorGroups = useMemo(() => {
    const uniqueActors = new Set(columns.map((c) => c.actor).filter(Boolean))
    if (uniqueActors.size < 2) return null
    const spans: { actor: string | null; count: number }[] = []
    for (const c of columns) {
      const last = spans.at(-1)
      if (last && last.actor === c.actor) {
        last.count += 1
      } else {
        spans.push({ actor: c.actor, count: 1 })
      }
    }
    return spans
  }, [columns])

  const groupBoundaryIdx = useMemo(() => {
    const set = new Set<number>()
    if (!actorGroups) return set
    let offset = 0
    for (const span of actorGroups) {
      set.add(offset)
      offset += span.count
    }
    return set
  }, [actorGroups])

  const visibleRows = useMemo(
    () =>
      group.rollouts
        .map((r, idx) => ({ r, idx }))
        .filter(({ r }) => matchesFilter(r, filter)),
    [group.rollouts, filter],
  )

  return (
    <div>
      {showGroupSubheader && (
        <div className="flex items-center justify-between border-b bg-muted/25 px-4 py-1.5">
          <GroupSummaryMeta group={group} showRound={showRound} />
        </div>
      )}

      {visibleRows.length === 0 ? (
        <div className="px-4 py-4 text-xs text-muted-foreground">
          No rollouts match this filter.
        </div>
      ) : (
        <Table className="tabular-nums">
          <TableHeader>
            {actorGroups && (
              <TableRow className="border-b-0 bg-muted/20 hover:bg-muted/20">
                <TableHead colSpan={3} className="h-6 py-0" />
                {actorGroups.map((span, idx) => (
                  <TableHead
                    key={`${span.actor ?? "other"}-${idx}`}
                    colSpan={span.count}
                    className="h-6 border-l border-border/60 px-2 py-0.5 text-center text-[11px] font-semibold tracking-tight text-foreground"
                  >
                    {span.actor ? actorName(span.actor, actorNames) : "Overall"}
                  </TableHead>
                ))}
              </TableRow>
            )}
            <TableRow className="hover:bg-transparent">
              <TableHead className="w-16 pl-4 pr-2">Rollout</TableHead>
              <TableHead className="px-2">Status</TableHead>
              <TableHead className="w-14 px-2 text-right">Edits</TableHead>
              {columns.map((col, colIdx) => {
                const hdr = formatMetricColHeader(col, actorNames, Boolean(actorGroups))
                const isGroupStart = groupBoundaryIdx.has(colIdx)
                return (
                  <TableHead
                    key={col.key}
                    className={`${columns.length >= 5 ? "w-20 px-2" : "w-32 px-2.5"} ${
                      isGroupStart ? "border-l border-border/60" : ""
                    } text-right align-bottom`}
                  >
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <button
                          type="button"
                          className="ml-auto inline-flex cursor-help flex-col items-end leading-tight text-right focus-visible:outline-none"
                        >
                          <span className="border-b border-dotted border-muted-foreground/50 text-[11px] font-medium text-foreground">
                            {hdr.top}
                          </span>
                          {hdr.sub && (
                            <span className="text-[10px] font-normal text-muted-foreground">{hdr.sub}</span>
                          )}
                        </button>
                      </TooltipTrigger>
                      <TooltipContent
                        side="top"
                        className="max-w-72 flex-col items-start gap-1 p-2.5 text-left leading-relaxed"
                      >
                        <div className="font-semibold">{hdr.fullTitle}</div>
                        <div className="text-[10px] opacity-75">{hdr.scope}</div>
                        <p className="text-[11px] opacity-90">{hdr.description}</p>
                      </TooltipContent>
                    </Tooltip>
                  </TableHead>
                )
              })}
            </TableRow>
          </TableHeader>
          <TableBody>
            {visibleRows.map(({ r, idx }) => {
              const label = rolloutLabel(r.ep_id, idx)
              return (
                <TableRow
                  key={r.ep_id}
                  onClick={() => onOpenRollout(r.ep_id)}
                  className="cursor-pointer"
                >
                  <TableCell className="pl-4 pr-2 font-mono text-xs font-semibold">
                    <Link
                      from={FROM}
                      to={FROM}
                      params={{ world: worldName }}
                      search={(prev) => ({ judges: prev.judges, ep: r.ep_id })}
                      onClick={(e) => e.stopPropagation()}
                      className="text-foreground hover:underline"
                    >
                      {label}
                    </Link>
                  </TableCell>
                  <TableCell className={columns.length >= 5 ? "max-w-sm px-2" : "max-w-md px-2"}>
                    {r.status === "completed" ? (
                      <span className="text-xs text-muted-foreground">
                        Completed
                        {r.tool_errors > 0 && (
                          <span className="ml-1.5 text-amber-700 dark:text-amber-400">
                            · {r.tool_errors} {r.tool_errors === 1 ? "tool error" : "tool errors"}
                          </span>
                        )}
                      </span>
                    ) : (
                      <div className="flex min-w-0 items-center gap-2">
                        <Badge
                          variant="outline"
                          className={`h-5 shrink-0 px-1.5 text-[11px] font-normal ${statusBadgeClass(r.status)}`}
                        >
                          {r.status}
                        </Badge>
                        {r.failure && (
                          <span title={r.failure} className="truncate text-xs text-muted-foreground">
                            {r.failure}
                          </span>
                        )}
                      </div>
                    )}
                  </TableCell>
                  <TableCell className="px-2 text-right font-mono text-xs">
                    {r.files_changed.length > 0 ? (
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <span className="text-foreground">{r.files_changed.length}</span>
                        </TooltipTrigger>
                        <TooltipContent className="font-mono text-xs">
                          {r.files_changed.join("\n")}
                        </TooltipContent>
                      </Tooltip>
                    ) : (
                      <span className="text-muted-foreground/60">0</span>
                    )}
                  </TableCell>
                  {columns.map((col, colIdx) => {
                    const sc = r.scores[col.rubric]
                    const cellPad = `${columns.length >= 5 ? "px-2" : "px-2.5"}${groupBoundaryIdx.has(colIdx) ? " border-l border-border/60" : ""}`
                    if (!sc) {
                      return (
                        <TableCell key={col.key} className={`${cellPad} text-right font-mono text-xs text-muted-foreground`}>
                          –
                        </TableCell>
                      )
                    }
                    if (sc.error) {
                      return (
                        <TableCell key={col.key} className={`${cellPad} text-right`}>
                          <Tooltip>
                            <TooltipTrigger asChild>
                              <Badge variant="destructive" className="h-4 px-1.5 font-mono text-[10px]">
                                {shortErrorBadge(sc.not_scored)}
                              </Badge>
                            </TooltipTrigger>
                            <TooltipContent className="max-w-sm break-words font-mono text-xs">
                              {sc.not_scored || "Judge error"}
                            </TooltipContent>
                          </Tooltip>
                        </TableCell>
                      )
                    }
                    if (!col.metric) {
                      return (
                        <TableCell key={col.key} className={`${cellPad} text-right font-mono text-xs text-muted-foreground`}>
                          {sc.not_scored ? "unscored" : "–"}
                        </TableCell>
                      )
                    }
                    const val = sc.metrics[col.metric]
                    if (val === undefined) {
                      return (
                        <TableCell key={col.key} className={`${cellPad} text-right font-mono text-xs text-muted-foreground`}>
                          –
                        </TableCell>
                      )
                    }
                    return (
                      <TableCell key={col.key} className={`${cellPad} text-right font-mono text-xs ${metricValueClass(val)}`}>
                        {fmt(val, 2)}
                      </TableCell>
                    )
                  })}
                </TableRow>
              )
            })}
          </TableBody>
          {group.rollouts.length > 0 && columns.length > 0 && (
            <TableFooter>
              <TableRow className="text-xs hover:bg-transparent">
                <TableCell colSpan={3} className="pl-4 font-normal text-muted-foreground">
                  <Tooltip>
                    <TooltipTrigger asChild>
                      <span className="cursor-help border-b border-dotted border-muted-foreground/50">
                        Group average
                      </span>
                    </TooltipTrigger>
                    <TooltipContent className="max-w-72 flex-col items-start gap-1 p-2.5 text-left leading-relaxed">
                      <div className="font-semibold">Group average (0.00–1.00)</div>
                      <p className="text-[11px] opacity-90">
                        Mean score across scored rollouts in this group (1.00 = 2/2 pass, 0.50 = 1/2 partial, 0.00 = 0/2 fail). Rollouts with judge errors are excluded.
                      </p>
                    </TooltipContent>
                  </Tooltip>
                </TableCell>
                {columns.map((col, colIdx) => {
                  const stat = col.metric ? group.metric_stats[col.rubric]?.[col.metric] : undefined
                  const cellPad = `${columns.length >= 5 ? "px-2" : "px-2.5"}${groupBoundaryIdx.has(colIdx) ? " border-l border-border/60" : ""}`
                  if (!stat) {
                    return (
                      <TableCell key={col.key} className={`${cellPad} text-right font-mono text-muted-foreground`}>
                        –
                      </TableCell>
                    )
                  }
                  const total = group.rollouts.length
                  const partial = stat.n < total
                  const hasSpread = Math.abs(stat.max - stat.min) > 1e-6
                  return (
                    <TableCell key={col.key} className={`${cellPad} text-right font-mono text-xs`}>
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <div className="ml-auto inline-flex cursor-help flex-col items-end leading-tight">
                            <span className="font-medium text-foreground">{fmt(stat.mean, 2)}</span>
                            {(hasSpread || partial) && (
                              <span className="text-[10px] text-muted-foreground">
                                {hasSpread ? `${fmt(stat.min, 2)}–${fmt(stat.max, 2)}` : `n=${stat.n}/${total}`}
                              </span>
                            )}
                          </div>
                        </TooltipTrigger>
                        <TooltipContent className="flex-col items-start gap-0.5 p-2 text-left text-[11px]">
                          <div>
                            Mean {fmt(stat.mean, 2)} · range {fmt(stat.min, 2)}–{fmt(stat.max, 2)}
                          </div>
                          <div className="opacity-80">
                            Scored {stat.n} of {total} {total === 1 ? "rollout" : "rollouts"}
                          </div>
                        </TooltipContent>
                      </Tooltip>
                    </TableCell>
                  )
                })}
              </TableRow>
            </TableFooter>
          )}
        </Table>
      )}
    </div>
  )
}
