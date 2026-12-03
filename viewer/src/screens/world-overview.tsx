import { useQuery } from "@tanstack/react-query"
import { Link, useNavigate } from "@tanstack/react-router"
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  ChevronDown,
  Columns2,
  FileText,
  GitBranch,
} from "lucide-react"
import { useMemo, useState, type ReactNode } from "react"

import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from "@/components/ui/accordion"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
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
  TableFooter,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import {
  worldQuery,
  worldsQuery,
  type RubricDoc,
  type WorldGroup,
  type WorldRollout,
  type WorldRolloutScore,
  type WorldSituation,
} from "@/lib/api"
import { fmt, readable } from "@/lib/view"
import type { WorldSearch, WorldViewTab } from "@/router"
import { KBExplorer } from "@/screens/world/kb-explorer"
import { RubricDialog } from "@/screens/world/rubric-dialog"
import { TaskTypePill } from "@/screens/world/task-type-pill"
import {
  actorName,
  actorWithRole,
  formatMetricColHeader,
  groupMetricColumns,
  type GroupMetricColumn,
  metricValueClass,
  pointsText,
  rubricExcerpt,
  rolloutHasJudgeError,
  rolloutLabel,
  unscoredLabel,
  unscoredProblems,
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
        ? `${judgeErrRollouts} ${judgeErrRollouts === 1 ? "judge failure" : "judge failures"}`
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

  const sharedEndpoint = useMemo(() => {
    const endpoints = new Set<string>()
    let hasMissing = false
    for (const s of activeSituations) {
      for (const g of s.groups) {
        if (g.endpoint) endpoints.add(g.endpoint)
        else hasMissing = true
      }
    }
    return !hasMissing && endpoints.size === 1 ? [...endpoints][0] : null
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

                {/* Clean lineage breadcrumb + quick state switcher when > 1 state */}
                {states.length > 1 ? (
                  <DropdownMenu>
                    <Tooltip>
                      <TooltipTrigger asChild>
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
                      </TooltipTrigger>
                      <TooltipContent>A saved KB checkpoint that situations branch from.</TooltipContent>
                    </Tooltip>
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
                  <span className="mr-1 cursor-help border-b border-dotted border-muted-foreground/40 text-xs text-muted-foreground">
                    Model under test: <span className="font-mono text-foreground">{sharedEndpoint}</span>
                  </span>
                </TooltipTrigger>
                <TooltipContent>Played the subject actor(s) in every rollout at this state.</TooltipContent>
              </Tooltip>
            )}
            {data && data.profiles.length > 1 && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <div>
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
                  </div>
                </TooltipTrigger>
                <TooltipContent>Named set of judge models and rubrics run over these rollouts.</TooltipContent>
              </Tooltip>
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
                        aria-label="Filter rollouts"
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
                          rubricDocs={data.rubric_docs}
                          filter={filter}
                          showEndpoint={!sharedEndpoint}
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

function GroupSummaryMeta({
  group,
  showRound,
  showEndpoint,
}: {
  group: WorldGroup
  showRound: boolean
  showEndpoint: boolean
}) {
  const parts = groupSummaryParts(group, showRound)
  const items: ReactNode[] = []
  if (showEndpoint && parts.endpoint) {
    items.push(
      <Tooltip key="endpoint">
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
      </Tooltip>,
    )
  }
  if (parts.round) items.push(<span key="round">{parts.round}</span>)
  items.push(<span key="completed">{parts.completed}</span>)
  if (parts.judgeErr) {
    items.push(
      <span key="judge-err" className="text-destructive">
        {parts.judgeErr}
      </span>,
    )
  }

  return (
    <span className="inline-flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-muted-foreground tabular-nums">
      {items.map((item, i) => (
        <span key={i} className="inline-flex items-center gap-x-2">
          {i > 0 && <span aria-hidden="true">·</span>}
          {item}
        </span>
      ))}
    </span>
  )
}

function SituationBlock({
  worldName,
  situation,
  rubricDocs,
  filter,
  showEndpoint,
  onOpenRollout,
  onOpenCompare,
  onOpenStartKb,
}: {
  worldName: string
  situation: WorldSituation
  rubricDocs?: Record<string, RubricDoc>
  filter: StatusFilter
  showEndpoint: boolean
  onOpenRollout: (epId: string) => void
  onOpenCompare: (a: string, b: string) => void
  onOpenStartKb: () => void
}) {
  const { title, body, bodyLabel } = situationHeadline(situation)
  const headerText = title || body.replace(/\s+/g, " ")
  const extraCount = situation.extra_files?.length ?? 0
  const singleGroup = situation.groups.length === 1 ? situation.groups[0] : null
  const multipleRounds = new Set(situation.groups.map((g) => g.round).filter((r) => r !== null && r !== undefined)).size > 1
  const allRollouts = situation.groups.flatMap((g) => g.rollouts)
  const canCompare = allRollouts.length >= 2
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const validSelected = selectedIds.filter((id) => allRollouts.some((r) => r.ep_id === id))

  const toggleSelect = (epId: string) => {
    setSelectedIds((prev) => {
      const cur = prev.filter((id) => allRollouts.some((r) => r.ep_id === id))
      if (cur.includes(epId)) return cur.filter((id) => id !== epId)
      if (cur.length >= 2) return [cur[1], epId]
      return [...cur, epId]
    })
  }

  const handleCompare = () => {
    if (validSelected.length === 2) {
      onOpenCompare(validSelected[0], validSelected[1])
      return
    }
    if (validSelected.length === 1) {
      const other = allRollouts.find((r) => r.ep_id !== validSelected[0])
      if (other) {
        onOpenCompare(validSelected[0], other.ep_id)
        return
      }
    }
    onOpenCompare(allRollouts[0].ep_id, allRollouts[1].ep_id)
  }

  return (
    <section className="overflow-hidden rounded-lg border bg-card">
      <div className="space-y-2 px-4 py-2.5">
        <div className="flex items-center gap-2">
          <div className="shrink-0">
            <TaskTypePill situation={situation} />
          </div>

          {headerText && (
            <h2 className="min-w-0 truncate text-xs font-medium text-foreground">{headerText}</h2>
          )}

          {extraCount > 0 && (
            <Tooltip>
              <TooltipTrigger asChild>
                <Button
                  variant="secondary"
                  size="xs"
                  className="h-5 shrink-0 gap-1 px-1.5 font-mono text-[10px] font-normal"
                  onClick={onOpenStartKb}
                >
                  +{extraCount} {extraCount === 1 ? "file" : "files"}
                </Button>
              </TooltipTrigger>
              <TooltipContent className="max-w-xs">
                Extra starting files added to this situation: {situation.extra_files.join(", ")}.
              </TooltipContent>
            </Tooltip>
          )}

          <div className="ml-auto flex shrink-0 items-center gap-2.5">
            {singleGroup && (
              <GroupSummaryMeta group={singleGroup} showRound={multipleRounds} showEndpoint={showEndpoint} />
            )}
            {canCompare && (
              <Button
                variant={validSelected.length === 2 ? "secondary" : "outline"}
                size="xs"
                className="h-6 gap-1 text-xs tabular-nums"
                onClick={handleCompare}
              >
                <Columns2 className="size-3" aria-hidden="true" />
                {validSelected.length === 2 ? "Compare (2)" : "Compare"}
              </Button>
            )}
          </div>
        </div>

        <SituationSetup situation={situation} body={body} bodyLabel={bodyLabel} />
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
              roleplay={situation.kind === "roleplay"}
              rubricDocs={rubricDocs}
              showGroupSubheader={situation.groups.length > 1}
              showRound={multipleRounds}
              showEndpoint={showEndpoint}
              filter={filter}
              canCompare={canCompare}
              selectedIds={validSelected}
              onToggleSelect={toggleSelect}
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
  roleplay,
  rubricDocs,
  showGroupSubheader,
  showRound,
  showEndpoint,
  filter,
  canCompare,
  selectedIds,
  onToggleSelect,
  onOpenRollout,
}: {
  worldName: string
  group: WorldGroup
  actorNames: Record<string, string>
  roleplay: boolean
  rubricDocs?: Record<string, RubricDoc>
  showGroupSubheader: boolean
  showRound: boolean
  showEndpoint: boolean
  filter: StatusFilter
  canCompare: boolean
  selectedIds: string[]
  onToggleSelect: (epId: string) => void
  onOpenRollout: (epId: string) => void
}) {
  const leadingCols = canCompare ? 4 : 3
  const columns = useMemo(() => groupMetricColumns(group), [group])
  const [rubricOpen, setRubricOpen] = useState<string | null>(null)

  const firstColIdxByRubric = useMemo(() => {
    const map = new Map<string, number>()
    columns.forEach((col, i) => {
      if (!map.has(col.rubric)) map.set(col.rubric, i)
    })
    return map
  }, [columns])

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

  const headers = useMemo(
    () => columns.map((col) => formatMetricColHeader(col, actorNames, Boolean(actorGroups))),
    [columns, actorNames, actorGroups],
  )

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
          <GroupSummaryMeta group={group} showRound={showRound} showEndpoint={showEndpoint} />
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
                <TableHead colSpan={leadingCols} className="h-6 py-0" />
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
              {canCompare && (
                <TableHead className="w-9 pl-4 pr-1">
                  <span className="sr-only">Select to compare</span>
                </TableHead>
              )}
              <TableHead className={canCompare ? "w-14 px-2" : "w-16 pl-4 pr-2"}>Rollout</TableHead>
              <TableHead className="px-2">Status</TableHead>
              <TableHead className="px-2 text-right">Output</TableHead>
              {columns.map((col, colIdx) => {
                const hdr = headers[colIdx]
                const doc = rubricDocs?.[col.rubric]
                const isGroupStart = groupBoundaryIdx.has(colIdx)
                return (
                  <TableHead
                    key={col.key}
                    className={`${columns.length >= 5 ? "w-20 px-2" : "w-32 px-2.5"} ${
                      isGroupStart ? "border-l border-border/60" : ""
                    } text-right align-bottom`}
                  >
                    <HoverCard openDelay={120} closeDelay={80}>
                      <HoverCardTrigger asChild>
                        <button
                          type="button"
                          onClick={doc ? () => setRubricOpen(col.rubric) : undefined}
                          className="ml-auto inline-flex cursor-help flex-col items-end text-right leading-tight focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
                        >
                          <span className="border-b border-dotted border-muted-foreground/50 text-[11px] font-medium text-foreground">
                            {hdr.top}
                          </span>
                          {hdr.sub && (
                            <span className="text-[10px] font-normal text-muted-foreground">{hdr.sub}</span>
                          )}
                        </button>
                      </HoverCardTrigger>
                      <HoverCardContent
                        side="top"
                        className={`w-80 space-y-1.5 p-3 text-left text-xs leading-relaxed ${rubricOpen ? "hidden" : ""}`}
                      >
                        <div className="font-semibold text-foreground">{hdr.fullTitle}</div>
                        <div className="text-[11px] text-muted-foreground">{hdr.scope}</div>
                        <p className="text-foreground/85">
                          {doc ? rubricExcerpt(doc.markdown, col.criterion) : hdr.description}
                        </p>
                        {doc && (
                          <Button
                            variant="link"
                            size="xs"
                            className="h-auto px-0 text-xs"
                            onClick={() => setRubricOpen(col.rubric)}
                          >
                            View full rubric
                          </Button>
                        )}
                      </HoverCardContent>
                    </HoverCard>
                  </TableHead>
                )
              })}
            </TableRow>
          </TableHeader>
          <TableBody>
            {visibleRows.map(({ r, idx }) => {
              const label = rolloutLabel(r.ep_id, idx)
              const isSelected = selectedIds.includes(r.ep_id)
              return (
                <TableRow
                  key={r.ep_id}
                  data-state={isSelected ? "selected" : undefined}
                  onClick={() => onOpenRollout(r.ep_id)}
                  className="cursor-pointer"
                >
                  {canCompare && (
                    <TableCell
                      className="w-9 pl-4 pr-1"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <Checkbox
                        checked={isSelected}
                        onCheckedChange={() => onToggleSelect(r.ep_id)}
                        onClick={(e) => e.stopPropagation()}
                        aria-label={`Select ${label} to compare`}
                      />
                    </TableCell>
                  )}
                  <TableCell className={`${canCompare ? "px-2" : "pl-4 pr-2"} font-mono text-xs font-semibold`}>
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
                        {r.ended_by === "turn_budget" ? (
                          <Tooltip>
                            <TooltipTrigger asChild>
                              <span className="cursor-help">Completed (turn limit)</span>
                            </TooltipTrigger>
                            <TooltipContent>
                              The scene reached its configured turn limit and ended normally.
                            </TooltipContent>
                          </Tooltip>
                        ) : (
                          "Completed"
                        )}
                        {r.tool_errors > 0 && (
                          <Tooltip>
                            <TooltipTrigger asChild>
                              <span className="ml-1.5 cursor-help text-amber-700 dark:text-amber-400">
                                · {r.tool_errors} {r.tool_errors === 1 ? "tool error" : "tool errors"}
                              </span>
                            </TooltipTrigger>
                            <TooltipContent>
                              Tool calls that failed during this rollout; the model kept going.
                            </TooltipContent>
                          </Tooltip>
                        )}
                      </span>
                    ) : (
                      <div className="flex min-w-0 items-center gap-2">
                        <Tooltip>
                          <TooltipTrigger asChild>
                            <Badge
                              variant="outline"
                              className={`h-5 shrink-0 cursor-help px-1.5 text-[11px] font-normal ${statusBadgeClass(r.status)}`}
                            >
                              {r.status === "truncated" ? "Cut off" : r.status === "failed" ? "Failed" : r.status}
                            </Badge>
                          </TooltipTrigger>
                          <TooltipContent>
                            {r.status === "truncated"
                              ? "A model call hit its output token limit or returned an invalid tool call."
                              : "The rollout stopped early due to an error."}
                          </TooltipContent>
                        </Tooltip>
                        {r.failure && (
                          <Tooltip>
                            <TooltipTrigger asChild>
                              <span className="truncate text-xs text-muted-foreground">{r.failure}</span>
                            </TooltipTrigger>
                            <TooltipContent className="max-w-sm font-mono text-[11px]">{r.failure}</TooltipContent>
                          </Tooltip>
                        )}
                      </div>
                    )}
                  </TableCell>
                  <TableCell className="px-2 text-right text-xs whitespace-nowrap">
                    <OutputSummary rollout={r} roleplay={roleplay} />
                  </TableCell>
                  {columns.map((col, colIdx) => {
                    const sc = r.scores[col.rubric]
                    const cellPad = `${columns.length >= 5 ? "px-2" : "px-2.5"}${groupBoundaryIdx.has(colIdx) ? " border-l border-border/60" : ""}`
                    const val = col.metric ? sc?.metrics[col.metric] : undefined
                    const stat = col.metric ? group.metric_stats[col.rubric]?.[col.metric] : undefined
                    const uniformPass = Boolean(
                      stat && stat.n === group.rollouts.length && stat.min >= 1 && stat.max >= 1,
                    )
                    if (sc?.error && firstColIdxByRubric.get(col.rubric) !== colIdx) {
                      return (
                        <TableCell key={col.key} className={`${cellPad} text-right font-mono text-xs text-muted-foreground`}>
                          –
                        </TableCell>
                      )
                    }
                    if (sc && (sc.error || val !== undefined || (col.metric && sc.unscored[col.metric]))) {
                      return (
                        <TableCell key={col.key} className={`${cellPad} text-right font-mono text-xs`}>
                          <ScoreCard
                            worldName={worldName}
                            epId={r.ep_id}
                            col={col}
                            sc={sc}
                            value={val}
                            muted={uniformPass && !sc.error && val !== undefined && val >= 1}
                            criterion={headers[colIdx].top}
                            actor={col.actor ? actorName(col.actor, actorNames) : null}
                            onReadRubric={rubricDocs?.[col.rubric] ? () => setRubricOpen(col.rubric) : undefined}
                            dialogOpen={rubricOpen !== null}
                          />
                        </TableCell>
                      )
                    }
                    return (
                      <TableCell key={col.key} className={`${cellPad} text-right font-mono text-xs text-muted-foreground`}>
                        {sc?.not_scored ? "unscored" : "–"}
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
                <TableCell colSpan={leadingCols} className="pl-4 font-normal text-muted-foreground">
                  <Tooltip>
                    <TooltipTrigger asChild>
                      <span className="cursor-help border-b border-dotted border-muted-foreground/50">
                        Group average
                      </span>
                    </TooltipTrigger>
                    <TooltipContent className="max-w-72 flex-col items-start gap-1 p-2.5 text-left leading-relaxed">
                      <div className="font-semibold">Group average (0.00–1.00)</div>
                      <p className="text-[11px] opacity-90">
                        Mean score across scored rollouts in this group (1.00 = 2/2 pass, 0.50 = 1/2 partial, 0.00 = 0/2 fail). Scores the judge failed to give are left out. Uniform 1.00 rows are dimmed.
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
                  return (
                    <TableCell key={col.key} className={`${cellPad} text-right font-mono text-xs`}>
                      <Tooltip>
                        <TooltipTrigger asChild>
                          <div className="ml-auto inline-flex cursor-help flex-col items-end leading-tight">
                            <span className={`inline-flex items-center gap-1 font-medium ${partial ? "text-amber-700 dark:text-amber-400" : "text-foreground"}`}>
                              {partial && <AlertTriangle className="size-3" aria-label={`${stat.n} of ${total} rollouts judged`} />}
                              {fmt(stat.mean, 2)}
                            </span>
                          </div>
                        </TooltipTrigger>
                        <TooltipContent className="flex-col items-start gap-0.5 p-2 text-left text-[11px]">
                          <div>
                            Mean {fmt(stat.mean, 2)} · range {fmt(stat.min, 2)}–{fmt(stat.max, 2)}
                          </div>
                          <div className={partial ? "font-medium text-amber-300" : "opacity-80"}>
                            {stat.n} of {total} {total === 1 ? "rollout" : "rollouts"} judged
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

      <RubricDialog rubric={rubricOpen} docs={rubricDocs} onClose={() => setRubricOpen(null)} />
    </div>
  )
}

/** What a rollout produced: saved files for writing tasks, conversation turns for roleplay. */
function OutputSummary({ rollout: r, roleplay }: { rollout: WorldRollout; roleplay: boolean }) {
  const files = r.files_changed.length
  if (files > 0) {
    return (
      <Tooltip>
        <TooltipTrigger asChild>
          <span className="cursor-help text-foreground tabular-nums">
            {files} {files === 1 ? "file" : "files"} · {r.words} words
          </span>
        </TooltipTrigger>
        <TooltipContent className="flex-col items-start font-mono text-xs">
          {r.files_changed.map((path) => (
            <div key={path}>{path}</div>
          ))}
        </TooltipContent>
      </Tooltip>
    )
  }
  if (!roleplay) return <span className="text-muted-foreground/70">0 edits</span>
  const turns = `${r.turns} ${r.turns === 1 ? "turn" : "turns"}`
  if (r.turns === 0) return <span className="text-muted-foreground/70">{turns}</span>
  return (
    <span className="text-foreground tabular-nums">
      {turns}
      {r.private_lines ? (
        <Tooltip>
          <TooltipTrigger asChild>
            <span className="cursor-help text-muted-foreground">
              {" "}
              · {r.private_lines} {r.private_lines === 1 ? "private line" : "private lines"}
            </span>
          </TooltipTrigger>
          <TooltipContent>Message sent only to named actors, hidden from others.</TooltipContent>
        </Tooltip>
      ) : null}
    </span>
  )
}

/** A score in the overview table: hover for the raw points and the judge's note; click opens the
 * rollout's Judging tab at this rubric. */
function ScoreCard({
  worldName,
  epId,
  col,
  sc,
  value,
  muted = false,
  criterion,
  actor,
  onReadRubric,
  dialogOpen,
}: {
  worldName: string
  epId: string
  col: GroupMetricColumn
  sc: WorldRolloutScore
  value: number | undefined
  muted?: boolean
  criterion: string
  actor: string | null
  onReadRubric?: () => void
  /** the rubric dialog is up: keep this card from drawing over it */
  dialogOpen: boolean
}) {
  const toJudging = (prev: { judges?: string }) => ({ judges: prev.judges, ep: epId, tab: "judging" as const, rubric: col.rubric })
  const points = col.metric && value !== undefined ? pointsText(sc, col.metric, value) : null
  const note = col.metric ? sc.points?.[col.metric]?.note : null
  const reasons = Object.entries((col.metric && sc.unscored[col.metric]) || {})
  const problems = unscoredProblems(Object.fromEntries(reasons))
  const rubricTitle = readable(col.rubric)
  const title = criterion === rubricTitle ? rubricTitle : `${rubricTitle} · ${criterion}`

  return (
    <HoverCard openDelay={150} closeDelay={80}>
      <HoverCardTrigger asChild>
        <Link
          from={FROM}
          to={FROM}
          params={{ world: worldName }}
          search={toJudging}
          onClick={(e) => e.stopPropagation()}
          className={`rounded-sm hover:underline focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none ${
            value !== undefined ? (muted ? "font-normal text-foreground/75" : metricValueClass(value)) : ""
          }`}
        >
          {sc.error ? (
            <Badge variant="destructive" className="h-4 px-1.5 font-sans text-[10px] font-medium">
              Judge error
            </Badge>
          ) : value === undefined ? (
            <span className={`font-sans ${problems.length ? "text-amber-700 dark:text-amber-400" : "text-muted-foreground"}`}>
              {unscoredLabel(problems[0] ?? reasons[0][0])}
            </span>
          ) : (
            <>
              {fmt(value, 2)}
              {problems.length > 0 && (
                <span className="ml-1 inline-block size-1.5 rounded-full bg-amber-500 align-middle" aria-label="some items unscored" />
              )}
            </>
          )}
        </Link>
      </HoverCardTrigger>
      {/* the card is portalled but its clicks still bubble to the row, which would open the rollout */}
      <HoverCardContent
        align="end"
        className={`w-72 space-y-2 p-3 text-left font-sans text-xs ${dialogOpen ? "hidden" : ""}`}
        onClick={(e) => e.stopPropagation()}
      >
        <div>
          <div className="font-semibold text-foreground">{title}</div>
          {actor && <div className="text-[11px] text-muted-foreground">{actor}</div>}
        </div>
        {sc.error ? (
          <pre className="max-h-32 overflow-auto font-mono text-[11px] leading-relaxed whitespace-pre-wrap text-destructive wrap-break-word">
            {sc.not_scored || "Judge error"}
          </pre>
        ) : value === undefined ? null : (
          <div className="flex items-baseline gap-2 tabular-nums">
            <span className={`font-mono text-base font-semibold ${metricValueClass(value)}`}>
              {points?.points ?? fmt(value, 2)}
            </span>
            {points?.across && <span className="text-foreground/85">{points.across}</span>}
            {points && <span className="ml-auto font-mono text-muted-foreground">{fmt(value, 2)}</span>}
          </div>
        )}
        {reasons.length > 0 && (
          <ul className="space-y-0.5">
            {reasons.map(([reason, n]) => (
              <li key={reason} className={unscoredProblems({ [reason]: n }).length ? "text-amber-700 dark:text-amber-400" : "text-muted-foreground"}>
                Not scored: {unscoredLabel(reason)}
                {n > 1 ? ` (${n} items)` : ""}
              </li>
            ))}
          </ul>
        )}
        {note && <p className="line-clamp-4 leading-relaxed text-foreground/85">{note}</p>}
        {muted && (
          <p className="text-[11px] text-muted-foreground">Dimmed because every rollout in this group passed.</p>
        )}
        <div className="flex items-center gap-3 border-t pt-2">
          <Link
            from={FROM}
            to={FROM}
            params={{ world: worldName }}
            search={toJudging}
            className="inline-flex items-center gap-1 font-medium text-foreground hover:underline"
          >
            Open in Judging
            <ArrowRight className="size-3" aria-hidden="true" />
          </Link>
          {onReadRubric && (
            <Button variant="link" size="xs" className="h-auto px-0 text-xs" onClick={onReadRubric}>
              Read rubric
            </Button>
          )}
        </div>
      </HoverCardContent>
    </HoverCard>
  )
}

const CAST_LABEL: Record<string, string> = { subject: "Model under test", scripted: "Scripted" }

/** Who is in the scene before it starts: prompt/opening line, each actor, who plays them, and what only they can read. */
function SituationSetup({
  situation,
  body,
  bodyLabel,
}: {
  situation: WorldSituation
  body: string
  bodyLabel: string
}) {
  const actors = situation.actors_info
  if (actors.length === 0 && !body) return null

  const names = { ...situation.actor_names }
  for (const a of actors) if (a.name) names[a.id] = a.name
  const modelPlayed = actors.filter((a) => a.cast === "subject").length
  const restrictedEntries = Object.entries(situation.file_acl)
  const restricted = restrictedEntries.length
  const closedFiles = restrictedEntries.filter(([, readers]) => readers.length === 0).map(([path]) => path)
  const summaryParts: ReactNode[] = []
  if (actors.length > 0) {
    summaryParts.push(
      <span key="actors">
        {actors.length} {actors.length === 1 ? "actor" : "actors"}
      </span>,
    )
  }
  if (modelPlayed > 0) {
    summaryParts.push(<span key="model">{modelPlayed} played by the model under test</span>)
  }
  if (restricted > 0) {
    summaryParts.push(
      <Tooltip key="restricted">
        <TooltipTrigger asChild>
          <span className="cursor-help border-b border-dotted border-muted-foreground/50">
            {restricted} restricted {restricted === 1 ? "file" : "files"}
          </span>
        </TooltipTrigger>
        <TooltipContent>Only listed actors may read restricted files.</TooltipContent>
      </Tooltip>,
    )
  }

  return (
    <Accordion type="single" collapsible className="rounded-md border bg-muted/20 px-3">
      <AccordionItem value="setup">
        <AccordionTrigger className="py-1.5 text-xs font-normal hover:no-underline">
          <span>
            <span className="font-medium text-foreground">Setup</span>
            {summaryParts.length > 0 && (
              <span className="ml-1.5 text-muted-foreground">
                {summaryParts.map((part, i) => (
                  <span key={i}>
                    {i > 0 && " · "}
                    {part}
                  </span>
                ))}
              </span>
            )}
          </span>
        </AccordionTrigger>
        <AccordionContent className="space-y-3 pb-3">
          {body && (
            <div className="space-y-1 text-xs">
              <div className="font-medium text-foreground">{bodyLabel}</div>
              <p className="leading-relaxed whitespace-pre-line text-muted-foreground">{body}</p>
            </div>
          )}
          {actors.length > 0 && (
            <ul className={`grid gap-x-6 gap-y-3 text-xs sm:grid-cols-2 ${body ? "border-t pt-3" : ""}`}>
              {actors.map((a) => (
                <li key={a.id} className="min-w-0 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-medium text-foreground">{actorWithRole(a.id, names)}</span>
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <Badge
                          variant={a.cast === "subject" ? "secondary" : "outline"}
                          className="h-4.5 cursor-help px-1.5 text-[10px] font-normal"
                        >
                          {CAST_LABEL[a.cast] ?? a.cast}
                        </Badge>
                      </TooltipTrigger>
                      <TooltipContent>
                        {a.cast === "scripted"
                          ? "Fixed lines played by the harness, not a model."
                          : "Played by the model being evaluated."}
                      </TooltipContent>
                    </Tooltip>
                  </div>
                  {a.reads.length > 0 && (
                    <div className="text-muted-foreground">
                      Can read <span className="font-mono text-foreground/85">{a.reads.join(", ")}</span>
                    </div>
                  )}
                  {a.heard_by && (
                    <div className="text-muted-foreground">
                      Heard by{" "}
                      {a.heard_by.length > 0 ? a.heard_by.map((h) => actorName(h, names)).join(", ") : "no one"}
                    </div>
                  )}
                  {a.brief && (
                    <p className="leading-relaxed whitespace-pre-wrap text-muted-foreground">{a.brief}</p>
                  )}
                </li>
              ))}
            </ul>
          )}
          {closedFiles.length > 0 && (
            <div className="border-t pt-2 text-xs text-muted-foreground">
              Restricted (no actor can read):{" "}
              <span className="font-mono text-foreground/85">{closedFiles.join(", ")}</span>
            </div>
          )}
        </AccordionContent>
      </AccordionItem>
    </Accordion>
  )
}
