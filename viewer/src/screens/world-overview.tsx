import { useQuery } from "@tanstack/react-query"
import { Link, useNavigate } from "@tanstack/react-router"
import {
  AlertTriangle,
  Brain,
  ChevronDown,
  Columns2,
  FileCode2,
  GitBranch,
  LockKeyhole,
  X,
} from "lucide-react"
import { useMemo, useState } from "react"

import { PageHeader } from "@/components/frame"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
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
  type World,
  type WorldGroup,
  type WorldRollout,
  type WorldSituation,
} from "@/lib/api"
import { fmt, readable } from "@/lib/view"
import {
  finishReasonBadgeClass,
  formatTokensCompact,
  groupMetricColumns,
  metricValueClass,
  rolloutHasJudgeError,
  rolloutLabel,
  seatWithRole,
  statusBadgeClass,
  taskTitle,
} from "@/screens/world/utils"

type StatusFilter = "all" | "completed" | "incomplete" | "judge_errors"

function matchesFilter(r: WorldRollout, filter: StatusFilter): boolean {
  if (filter === "all") return true
  if (filter === "completed") return r.status === "completed"
  if (filter === "incomplete") return r.status !== "completed"
  if (filter === "judge_errors") return rolloutHasJudgeError(r)
  return true
}

export function WorldOverview({ worldName, judges }: { worldName: string; judges?: string }) {
  const navigate = useNavigate({ from: "/world/$world" })
  const { data, isPending, error } = useQuery(worldQuery(worldName, judges))
  const [filter, setFilter] = useState<StatusFilter>("all")
  const [compareIds, setCompareIds] = useState<string[]>([])

  const toggleCompare = (epId: string) => {
    setCompareIds((prev) => {
      if (prev.includes(epId)) return prev.filter((id) => id !== epId)
      if (prev.length >= 2) return [prev[1], epId]
      return [...prev, epId]
    })
  }

  const openCompare = (a: string, b: string) => {
    navigate({
      to: "/world/$world",
      params: { world: worldName },
      search: (prev) => ({ judges: prev.judges, ep: a, compare: b }),
    })
  }

  const summary = useMemo(() => {
    if (!data) return null
    let completed = 0
    let total = 0
    let inputTokens = 0
    let outputTokens = 0
    let toolErrors = 0
    let judgeErrors = 0
    let incomplete = 0
    for (const s of data.situations) {
      for (const g of s.groups) {
        total += g.rollouts.length
        completed += g.stats.completed
        incomplete += g.stats.truncated + g.stats.failed
        inputTokens += g.stats.input_tokens
        outputTokens += g.stats.output_tokens
        toolErrors += g.stats.tool_errors
        judgeErrors += g.stats.judge_errors
      }
    }
    return {
      situations: data.situations.length,
      completed,
      total,
      incomplete,
      inputTokens,
      outputTokens,
      toolErrors,
      judgeErrors,
    }
  }, [data])

  const header = (
    <PageHeader
      crumbs={[
        {
          label: (
            <span className="inline-flex items-center gap-2">
              <span>{worldName}</span>
              {data?.split && (
                <Badge variant="outline" className="font-mono text-[11px] font-normal">
                  {data.split}
                </Badge>
              )}
            </span>
          ),
        },
      ]}
    >
      {data && data.profiles.length > 1 && (
        <Select
          value={data.profile || data.profiles[0]}
          onValueChange={(p) =>
            navigate({
              to: "/world/$world",
              params: { world: worldName },
              search: (prev) => ({ ...prev, judges: p }),
            })
          }
        >
          <SelectTrigger size="sm" className="w-40 font-mono text-xs" aria-label="Judge profile">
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

      {compareIds.length > 0 && (
        <div className="flex items-center gap-1">
          <Button
            size="sm"
            variant={compareIds.length === 2 ? "default" : "outline"}
            disabled={compareIds.length !== 2}
            onClick={() => compareIds.length === 2 && openCompare(compareIds[0], compareIds[1])}
          >
            <Columns2 className="size-3.5" />
            Compare ({compareIds.length}/2)
          </Button>
          <Button
            size="icon-sm"
            variant="ghost"
            onClick={() => setCompareIds([])}
            aria-label="Clear compare selection"
          >
            <X className="size-3.5" />
          </Button>
        </div>
      )}
    </PageHeader>
  )

  return (
    <>
      {header}
      <div className="mx-auto w-full max-w-7xl space-y-6 px-5 py-6">
        {error ? (
          <div className="rounded-md border border-destructive/30 bg-destructive/10 p-4 text-sm text-destructive">
            {String(error.message)}
          </div>
        ) : isPending || !data || !summary ? (
          <div className="space-y-4">
            <Skeleton className="h-12 w-full" />
            <Skeleton className="h-72 w-full" />
          </div>
        ) : (
          <>
            <SummaryToolbar
              data={data}
              summary={summary}
              filter={filter}
              onFilter={setFilter}
            />

            {data.situations.length === 0 ? (
              <Empty className="border">
                <EmptyHeader>
                  <EmptyTitle>No situations in {data.name}</EmptyTitle>
                  <EmptyDescription>
                    Run <code className="font-mono">wa-bench situate --world {data.name}</code> to create a situation
                    at a starting position.
                  </EmptyDescription>
                </EmptyHeader>
              </Empty>
            ) : (
              <div className="space-y-8">
                {data.situations.map((situation) => (
                  <SituationSection
                    key={situation.name}
                    worldName={worldName}
                    situation={situation}
                    filter={filter}
                    compareIds={compareIds}
                    onToggleCompare={toggleCompare}
                    onCompare={openCompare}
                  />
                ))}
              </div>
            )}
          </>
        )}
      </div>
    </>
  )
}

function SummaryToolbar({
  data,
  summary,
  filter,
  onFilter,
}: {
  data: World
  summary: {
    situations: number
    completed: number
    total: number
    incomplete: number
    inputTokens: number
    outputTokens: number
    toolErrors: number
    judgeErrors: number
  }
  filter: StatusFilter
  onFilter: (f: StatusFilter) => void
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-4 border-b pb-4">
      <dl className="flex flex-wrap items-baseline gap-x-6 gap-y-2 text-sm tabular-nums">
        <div className="flex items-baseline gap-1.5">
          <dd className="font-semibold text-foreground">{summary.situations}</dd>
          <dt className="text-xs text-muted-foreground">
            {summary.situations === 1 ? "situation" : "situations"}
          </dt>
        </div>
        <div className="flex items-baseline gap-1.5">
          <dd className="font-semibold text-foreground">
            {summary.completed}/{summary.total}
          </dd>
          <dt className="text-xs text-muted-foreground">completed</dt>
        </div>
        <div className="flex items-baseline gap-1.5">
          <dd className="font-mono text-xs font-medium text-foreground">
            {formatTokensCompact(summary.inputTokens)} / {formatTokensCompact(summary.outputTokens)}
          </dd>
          <dt className="text-xs text-muted-foreground">in / out tok</dt>
        </div>
        <div className="flex items-baseline gap-1.5">
          <dd className={`font-semibold ${summary.toolErrors > 0 ? "text-destructive" : "text-foreground"}`}>
            {summary.toolErrors}
          </dd>
          <dt className="text-xs text-muted-foreground">tool errors</dt>
        </div>
        <div className="flex items-baseline gap-1.5">
          <dd className={`font-semibold ${summary.judgeErrors > 0 ? "text-destructive" : "text-foreground"}`}>
            {summary.judgeErrors}
          </dd>
          <dt className="text-xs text-muted-foreground">judge errors</dt>
        </div>
        {data.profile && (
          <div className="flex items-baseline gap-1.5">
            <dt className="text-xs text-muted-foreground">profile</dt>
            <dd className="font-mono text-xs text-foreground">{data.profile}</dd>
          </div>
        )}
      </dl>

      <ToggleGroup
        type="single"
        variant="outline"
        size="sm"
        spacing={0}
        value={filter}
        onValueChange={(v) => v && onFilter(v as StatusFilter)}
        aria-label="Filter rollouts by status"
      >
        <ToggleGroupItem value="all" className="px-2.5 text-xs">
          All
        </ToggleGroupItem>
        <ToggleGroupItem value="completed" className="px-2.5 text-xs tabular-nums">
          Completed ({summary.completed})
        </ToggleGroupItem>
        <ToggleGroupItem value="incomplete" className="px-2.5 text-xs tabular-nums">
          Cut off / Failed ({summary.incomplete})
        </ToggleGroupItem>
        <ToggleGroupItem value="judge_errors" className="px-2.5 text-xs tabular-nums">
          Judge errors ({summary.judgeErrors})
        </ToggleGroupItem>
      </ToggleGroup>
    </div>
  )
}

function SituationSection({
  worldName,
  situation,
  filter,
  compareIds,
  onToggleCompare,
  onCompare,
}: {
  worldName: string
  situation: WorldSituation
  filter: StatusFilter
  compareIds: string[]
  onToggleCompare: (epId: string) => void
  onCompare: (a: string, b: string) => void
}) {
  const [expandedBrief, setExpandedBrief] = useState(false)
  const title = taskTitle(situation.name, situation.title)
  const brief = (situation.description || situation.request || "").trim()
  const isLongBrief = brief.length > 220 || brief.includes("\n")
  const hasAcl = Object.keys(situation.file_acl).length > 0

  return (
    <section className="space-y-3">
      <div className="space-y-1.5">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="text-base font-semibold tracking-tight">{title}</h2>
          <Badge variant="secondary" className="font-mono text-[11px] font-normal">
            {situation.kind}
          </Badge>
          {situation.parent_ep && (
            <Badge variant="outline" className="gap-1 font-mono text-[11px] font-normal text-muted-foreground">
              <GitBranch className="size-3" aria-hidden="true" />
              from {situation.parent_ep.split("/").at(-1)}
            </Badge>
          )}
          {situation.max_turns !== null && (
            <span className="font-mono text-xs text-muted-foreground tabular-nums">
              max {situation.max_turns} turns
            </span>
          )}
          <span className="inline-flex items-center gap-1 font-mono text-xs text-muted-foreground tabular-nums">
            {hasAcl && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <span className="inline-flex items-center" aria-label="Has file ACL restrictions">
                    <LockKeyhole className="size-3 text-amber-600 dark:text-amber-400" aria-hidden="true" />
                  </span>
                </TooltipTrigger>
                <TooltipContent>
                  Restricted paths: {Object.keys(situation.file_acl).join(", ")}
                </TooltipContent>
              </Tooltip>
            )}
            <FileCode2 className="size-3" aria-hidden="true" />
            {situation.files.length} {situation.files.length === 1 ? "file" : "files"}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {Object.entries(situation.seats).map(([seat, cast]) => (
            <Badge
              key={seat}
              variant="outline"
              className="gap-1.5 rounded-md font-normal text-xs"
            >
              <span className="font-medium text-foreground">{seatWithRole(seat, situation.actor_names)}</span>
              <span className="font-mono text-[11px] text-muted-foreground">{cast}</span>
            </Badge>
          ))}
        </div>

        {brief && (
          <div className="max-w-4xl text-sm leading-relaxed text-muted-foreground">
            <p className={expandedBrief ? "whitespace-pre-line" : "line-clamp-2"}>{brief}</p>
            {isLongBrief && (
              <button
                type="button"
                onClick={() => setExpandedBrief((v) => !v)}
                className="mt-0.5 inline-flex items-center gap-1 text-xs font-medium text-foreground/80 hover:text-foreground"
              >
                <ChevronDown
                  className={`size-3 transition-transform ${expandedBrief ? "rotate-180" : ""}`}
                  aria-hidden="true"
                />
                {expandedBrief ? "Show less" : "Show full brief"}
              </button>
            )}
          </div>
        )}
      </div>

      {situation.groups.length === 0 ? (
        <div className="rounded-md border border-dashed px-4 py-5 text-sm text-muted-foreground">
          No rollouts recorded. Run <code className="font-mono">wa-bench run --world {worldName}</code> to play a
          group.
        </div>
      ) : (
        <div className="space-y-4">
          {situation.groups.map((group) => (
            <GroupMatrix
              key={group.group}
              worldName={worldName}
              group={group}
              filter={filter}
              compareIds={compareIds}
              onToggleCompare={onToggleCompare}
              onCompare={onCompare}
            />
          ))}
        </div>
      )}
    </section>
  )
}

function GroupMatrix({
  worldName,
  group,
  filter,
  compareIds,
  onToggleCompare,
  onCompare,
}: {
  worldName: string
  group: WorldGroup
  filter: StatusFilter
  compareIds: string[]
  onToggleCompare: (epId: string) => void
  onCompare: (a: string, b: string) => void
}) {
  const columns = useMemo(() => groupMetricColumns(group), [group])
  const visibleRows = useMemo(
    () =>
      group.rollouts
        .map((r, idx) => ({ r, idx }))
        .filter(({ r }) => matchesFilter(r, filter)),
    [group.rollouts, filter],
  )

  const groupComparePicks = compareIds.filter((id) => group.rollouts.some((r) => r.ep_id === id))
  const allComplete = group.stats.completed === group.rollouts.length && group.rollouts.length > 0

  return (
    <div className="overflow-hidden rounded-lg border bg-card">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 border-b bg-muted/30 px-3 py-2 text-xs">
        <span className="font-medium text-foreground">{group.endpoint ?? "unknown endpoint"}</span>
        {group.model && (
          <span className="truncate font-mono text-[11px] text-muted-foreground">{group.model}</span>
        )}
        {group.round && (
          <Badge variant="outline" className="font-mono text-[10px] font-normal">
            round {group.round}
          </Badge>
        )}
        <span className="font-mono text-[11px] text-muted-foreground">{group.group}</span>
        <Badge
          variant="outline"
          className={`tabular-nums ${
            allComplete
              ? statusBadgeClass("completed")
              : group.stats.failed > 0
                ? statusBadgeClass("failed")
                : group.stats.truncated > 0
                  ? statusBadgeClass("truncated")
                  : ""
          }`}
        >
          {group.stats.completed}/{group.size ?? group.rollouts.length} completed
        </Badge>
        {group.stats.judge_errors > 0 && (
          <Badge variant="destructive" className="tabular-nums">
            {group.stats.judge_errors} judge {group.stats.judge_errors === 1 ? "error" : "errors"}
          </Badge>
        )}
        <div className="ml-auto flex items-center gap-2">
          {groupComparePicks.length === 2 && (
            <Button
              size="xs"
              variant="default"
              onClick={() => onCompare(groupComparePicks[0], groupComparePicks[1])}
            >
              <Columns2 className="size-3" />
              Compare (2)
            </Button>
          )}
        </div>
      </div>

      {visibleRows.length === 0 ? (
        <div className="px-4 py-6 text-center text-xs text-muted-foreground">
          No rollouts in this group match the active filter.
        </div>
      ) : (
        <Table className="tabular-nums">
          <TableHeader>
            <TableRow className="hover:bg-transparent">
              <TableHead className="w-9 pl-3" aria-label="Select for compare" />
              <TableHead>Rollout</TableHead>
              <TableHead>Status</TableHead>
              <TableHead>Turns / Calls</TableHead>
              <TableHead className="text-right">Tokens (in / out)</TableHead>
              <TableHead>Tools / Files</TableHead>
              {columns.map((col) => {
                const parts = col.metric ? col.metric.split(".") : []
                const top =
                  parts.length >= 2
                    ? readable(parts[1])
                    : col.metric
                      ? readable(col.metric)
                      : readable(col.rubric)
                const sub = parts.length >= 3 ? parts.slice(2).join(".") : parts.length === 2 ? parts[0] : col.rubric
                return (
                  <TableHead key={col.key} title={col.label} className="text-right align-bottom">
                    <div className="flex flex-col items-end leading-tight">
                      <span className="text-[11px] font-medium text-foreground">{top}</span>
                      {sub && <span className="font-mono text-[10px] font-normal text-muted-foreground">{sub}</span>}
                    </div>
                  </TableHead>
                )
              })}
            </TableRow>
          </TableHeader>
          <TableBody>
            {visibleRows.map(({ r, idx }) => {
              const checked = compareIds.includes(r.ep_id)
              const notableFinishes = Object.entries(r.finish_reasons).filter(
                ([reason]) => reason !== "stop" && reason !== "tool_calls",
              )
              return (
                <TableRow key={r.ep_id} data-state={checked ? "selected" : undefined}>
                  <TableCell className="pl-3">
                    <Checkbox
                      checked={checked}
                      onCheckedChange={() => onToggleCompare(r.ep_id)}
                      aria-label={`Select rollout ${rolloutLabel(r.ep_id, idx)} for comparison`}
                    />
                  </TableCell>
                  <TableCell className="font-mono text-xs">
                    <Link
                      from="/world/$world"
                      to="/world/$world"
                      params={{ world: worldName }}
                      search={(prev) => ({ judges: prev.judges, ep: r.ep_id })}
                      className="inline-flex items-center gap-1.5 font-semibold text-foreground hover:underline"
                    >
                      <span>{rolloutLabel(r.ep_id, idx)}</span>
                      {r.has_thinking && (
                        <Tooltip>
                          <TooltipTrigger asChild>
                            <span className="inline-flex items-center" aria-label="Includes thinking">
                              <Brain className="size-3 text-muted-foreground" aria-hidden="true" />
                            </span>
                          </TooltipTrigger>
                          <TooltipContent>Includes reasoning trace</TooltipContent>
                        </Tooltip>
                      )}
                    </Link>
                  </TableCell>
                  <TableCell className="max-w-52">
                    <div className="flex items-center gap-2">
                      <Badge variant="outline" className={`shrink-0 text-[11px] ${statusBadgeClass(r.status)}`}>
                        {r.status}
                      </Badge>
                      {r.failure && (
                        <span
                          title={r.failure}
                          className="truncate text-xs text-muted-foreground"
                        >
                          {r.failure}
                        </span>
                      )}
                    </div>
                  </TableCell>
                  <TableCell>
                    <div className="flex flex-wrap items-center gap-1.5 font-mono text-xs">
                      <span>
                        {r.turns}t · {r.calls}c
                      </span>
                      {notableFinishes.map(([reason, count]) => (
                        <Badge
                          key={reason}
                          variant="outline"
                          className={`h-4 px-1.5 font-mono text-[10px] ${finishReasonBadgeClass(reason)}`}
                        >
                          {reason}
                          {count > 1 ? ` ×${count}` : ""}
                        </Badge>
                      ))}
                    </div>
                  </TableCell>
                  <TableCell className="text-right font-mono text-xs text-muted-foreground">
                    <span>{formatTokensCompact(r.input_tokens)}</span>
                    <span className="mx-1 text-muted-foreground/50">/</span>
                    <span className="text-foreground">{formatTokensCompact(r.output_tokens)}</span>
                  </TableCell>
                  <TableCell>
                    <div className="flex items-center gap-1.5 font-mono text-xs">
                      {r.tool_errors > 0 && (
                        <Badge variant="destructive" className="h-4 gap-1 px-1.5 font-mono text-[10px]">
                          <AlertTriangle className="size-2.5" aria-hidden="true" />
                          {r.tool_errors} err
                        </Badge>
                      )}
                      {r.files_changed.length > 0 ? (
                        <Tooltip>
                          <TooltipTrigger asChild>
                            <span className="text-muted-foreground">
                              {r.files_changed.length} {r.files_changed.length === 1 ? "file" : "files"}
                            </span>
                          </TooltipTrigger>
                          <TooltipContent className="font-mono text-xs">
                            {r.files_changed.join("\n")}
                          </TooltipContent>
                        </Tooltip>
                      ) : (
                        <span className="text-muted-foreground/60">0 files</span>
                      )}
                    </div>
                  </TableCell>
                  {columns.map((col) => {
                    const sc = r.scores[col.rubric]
                    if (!sc) {
                      return (
                        <TableCell key={col.key} className="text-right font-mono text-xs text-muted-foreground">
                          –
                        </TableCell>
                      )
                    }
                    if (sc.error) {
                      return (
                        <TableCell key={col.key} className="text-right">
                          <Tooltip>
                            <TooltipTrigger asChild>
                              <Badge variant="destructive" className="h-4 px-1.5 font-mono text-[10px]">
                                Error
                              </Badge>
                            </TooltipTrigger>
                            <TooltipContent className="max-w-sm break-words font-mono text-xs">
                              {sc.not_scored || "Scorer error"}
                            </TooltipContent>
                          </Tooltip>
                        </TableCell>
                      )
                    }
                    if (!col.metric) {
                      return (
                        <TableCell key={col.key} className="text-right font-mono text-xs text-muted-foreground">
                          {sc.not_scored ? "unscored" : "–"}
                        </TableCell>
                      )
                    }
                    const val = sc.metrics[col.metric]
                    if (val === undefined) {
                      return (
                        <TableCell key={col.key} className="text-right font-mono text-xs text-muted-foreground">
                          –
                        </TableCell>
                      )
                    }
                    return (
                      <TableCell key={col.key} className={`text-right font-mono text-xs ${metricValueClass(val)}`}>
                        {fmt(val, 2)}
                      </TableCell>
                    )
                  })}
                </TableRow>
              )
            })}
          </TableBody>
          {group.rollouts.length > 0 && (
            <TableFooter>
              <TableRow className="text-xs hover:bg-transparent">
                <TableCell colSpan={3} className="pl-3 font-medium text-muted-foreground">
                  Group summary ({group.rollouts.length})
                </TableCell>
                <TableCell className="font-mono text-muted-foreground">
                  {group.stats.calls} calls
                </TableCell>
                <TableCell className="text-right font-mono text-muted-foreground">
                  {formatTokensCompact(group.stats.input_tokens)} / {formatTokensCompact(group.stats.output_tokens)}
                </TableCell>
                <TableCell className="font-mono text-muted-foreground">
                  {group.stats.tool_errors > 0 ? `${group.stats.tool_errors} tool err` : "0 tool err"}
                </TableCell>
                {columns.map((col) => {
                  const stat = col.metric ? group.metric_stats[col.rubric]?.[col.metric] : undefined
                  if (!stat) {
                    return (
                      <TableCell key={col.key} className="text-right font-mono text-muted-foreground">
                        –
                      </TableCell>
                    )
                  }
                  const hasSpread = Math.abs(stat.max - stat.min) > 1e-6
                  return (
                    <TableCell key={col.key} className="text-right font-mono">
                      <span className="font-semibold text-foreground">{fmt(stat.mean, 2)}</span>
                      <span className={`ml-1 text-[11px] ${hasSpread ? "text-muted-foreground" : "text-muted-foreground/60"}`}>
                        ({fmt(stat.min, 2)}–{fmt(stat.max, 2)})
                      </span>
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
