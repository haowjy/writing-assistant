import { useQuery } from "@tanstack/react-query"
import { Link, useNavigate } from "@tanstack/react-router"
import {
  AlertCircle,
  ArrowLeft,
  ArrowLeftRight,
  BookOpen,
  Brain,
  ChevronDown,
  FileCode2,
  GitCompare,
  Microscope,
  Scale,
} from "lucide-react"
import { useMemo, useState } from "react"

import { PageHeader } from "@/components/frame"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Label } from "@/components/ui/label"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Switch } from "@/components/ui/switch"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import {
  rolloutQuery,
  type Episode,
  type Judgment,
  type World,
  type WorldFamily,
  type WorldRollout,
} from "@/lib/api"
import { fmt, readable } from "@/lib/view"
import type { WorldMode } from "@/router"
import { DiffView } from "@/screens/world/diff-view"
import { TrajectoryTimeline } from "@/screens/world/timeline"
import {
  computeUnifiedDiff,
  findingResultText,
  findingScoreBadgeClass,
  formatTokens,
  metricValueClass,
  rolloutLabel,
  seatName,
  statusBadgeClass,
  statusDotClass,
  taskTitle,
} from "@/screens/world/utils"

const FROM = "/world/$world" as const

function episodeStats(ep: Episode) {
  const calls = ep.turns.flatMap((t) => t.calls)
  let inputTokens = 0
  let outputTokens = 0
  let toolErrors = 0
  for (const c of calls) {
    inputTokens += c.usage?.input_tokens ?? 0
    outputTokens += c.usage?.output_tokens ?? 0
    if (c.finish_reason === "unparseable_tool_call" || (c.error !== null && c.error !== undefined)) {
      toolErrors += 1
    }
    for (const tc of c.tool_calls) {
      if (tc.result?.ok === false) toolErrors += 1
    }
  }
  const turns = ep.events.filter((e) => e.kind === "deliver").length
  const words = ep.written.reduce((a, w) => a + w.text.split(/\s+/).filter(Boolean).length, 0)
  const filesChanged = ep.files.filter((f) => f.writers && f.writers.length > 0).map((f) => f.path)
  return { turns, calls: calls.length, inputTokens, outputTokens, toolErrors, words, filesChanged }
}

export function WorldCompare({
  worldName,
  world,
  epA,
  epB,
  judges,
}: {
  worldName: string
  world?: World
  epA: string
  epB: string
  judges?: string
}) {
  const navigate = useNavigate({ from: FROM })
  const qA = useQuery(rolloutQuery(worldName, epA, judges))
  const qB = useQuery(rolloutQuery(worldName, epB, judges))

  const [diffVsInitial, setDiffVsInitial] = useState(true)
  const [trajMode, setTrajMode] = useState<WorldMode>("read")
  const [thinkingExpanded, setThinkingExpanded] = useState(false)
  const [thinkingVersion, setThinkingVersion] = useState(0)

  const situation = useMemo(
    () =>
      world?.situations.find((s) =>
        s.groups.some((g) => g.rollouts.some((r) => r.ep_id === epA || r.ep_id === epB)),
      ),
    [world, epA, epB],
  )
  const siblings: WorldRollout[] = useMemo(() => {
    if (situation) return situation.groups.flatMap((g) => g.rollouts)
    return world?.situations.flatMap((s) => s.groups.flatMap((g) => g.rollouts)) ?? []
  }, [situation, world])

  const labelFor = (id: string) => {
    const idx = siblings.findIndex((r) => r.ep_id === id)
    return rolloutLabel(id, idx >= 0 ? idx : undefined)
  }

  const setPair = (nextA: string, nextB: string) => {
    navigate({
      to: FROM,
      params: { world: worldName },
      search: (prev) => ({ ...prev, ep: nextA, compare: nextB }),
    })
  }

  const exitCompare = () => {
    navigate({
      to: FROM,
      params: { world: worldName },
      search: (prev) => ({ ...prev, ep: epA, compare: undefined }),
    })
  }

  const title = taskTitle(
    situation?.name ?? qA.data?.task_id ?? "Compare",
    qA.data?.title ?? situation?.title,
  )
  const home = () => <Link to={FROM} params={{ world: worldName }} search={{ judges }} />

  return (
    <div className="flex min-h-screen flex-col">
      <PageHeader
        crumbs={[
          { label: `World ${worldName}`, to: home },
          { label: title },
          { label: `Compare ${labelFor(epA)} vs ${labelFor(epB)}` },
        ]}
      >
        <Button variant="outline" size="xs" onClick={exitCompare}>
          <ArrowLeft className="size-3.5" aria-hidden="true" />
          Back to {labelFor(epA)}
        </Button>
      </PageHeader>

      {/* Sticky A/B selector bar */}
      <div className="sticky top-14 z-10 flex flex-wrap items-center gap-2 border-b bg-background/95 px-5 py-2 backdrop-blur">
        <div className="flex items-center gap-2">
          <Badge variant="secondary" className="font-mono text-xs">
            A
          </Badge>
          <Select value={epA} onValueChange={(v) => setPair(v, epB)}>
            <SelectTrigger size="sm" className="h-7 w-52 font-mono text-xs" aria-label="Left rollout (A)">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {siblings.map((r, i) => (
                <SelectItem key={r.ep_id} value={r.ep_id} className="font-mono text-xs">
                  <span className="inline-flex items-center gap-1.5">
                    <span className={`size-1.5 rounded-full ${statusDotClass(r.status)}`} aria-hidden="true" />
                    <span>
                      {rolloutLabel(r.ep_id, i)} · {r.status}
                    </span>
                  </span>
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              variant="ghost"
              size="icon-sm"
              onClick={() => setPair(epB, epA)}
              aria-label="Swap rollouts A and B"
            >
              <ArrowLeftRight className="size-3.5" />
            </Button>
          </TooltipTrigger>
          <TooltipContent>Swap A and B</TooltipContent>
        </Tooltip>

        <div className="flex items-center gap-2">
          <Badge variant="secondary" className="font-mono text-xs">
            B
          </Badge>
          <Select value={epB} onValueChange={(v) => setPair(epA, v)}>
            <SelectTrigger size="sm" className="h-7 w-52 font-mono text-xs" aria-label="Right rollout (B)">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {siblings.map((r, i) => (
                <SelectItem key={r.ep_id} value={r.ep_id} className="font-mono text-xs">
                  <span className="inline-flex items-center gap-1.5">
                    <span className={`size-1.5 rounded-full ${statusDotClass(r.status)}`} aria-hidden="true" />
                    <span>
                      {rolloutLabel(r.ep_id, i)} · {r.status}
                    </span>
                  </span>
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </div>

      <div className="mx-auto w-full max-w-[96rem] flex-1 space-y-6 px-5 py-5">
        {qA.error || qB.error ? (
          <div className="rounded-md border border-destructive/30 bg-destructive/10 p-4 text-sm text-destructive">
            {String((qA.error ?? qB.error)?.message)}
          </div>
        ) : qA.isPending || qB.isPending || !qA.data || !qB.data ? (
          <div className="space-y-4">
            <Skeleton className="h-52 w-full" />
            <Skeleton className="h-96 w-full" />
          </div>
        ) : (
          <>
            <MetricsDeltaTable
              labelA={labelFor(epA)}
              labelB={labelFor(epB)}
              famA={qA.data}
              famB={qB.data}
            />

            <Tabs defaultValue="files" className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b pb-2">
                <TabsList variant="line">
                  <TabsTrigger value="files" className="flex-none gap-1.5 px-3 text-xs">
                    <FileCode2 className="size-3.5" aria-hidden="true" />
                    Files &amp; Outputs
                  </TabsTrigger>
                  <TabsTrigger value="trajectory" className="flex-none gap-1.5 px-3 text-xs">
                    <GitCompare className="size-3.5" aria-hidden="true" />
                    Trajectory
                  </TabsTrigger>
                  <TabsTrigger value="judging" className="flex-none gap-1.5 px-3 text-xs">
                    <Scale className="size-3.5" aria-hidden="true" />
                    Judging
                  </TabsTrigger>
                </TabsList>
              </div>

              <TabsContent value="files" className="space-y-4">
                <div className="flex items-center gap-2">
                  <Switch
                    id="compare-diff-initial"
                    size="sm"
                    checked={diffVsInitial}
                    onCheckedChange={setDiffVsInitial}
                  />
                  <Label htmlFor="compare-diff-initial" className="cursor-pointer text-xs text-muted-foreground">
                    Diff vs initial
                  </Label>
                </div>
                <CompareFiles
                  labelA={labelFor(epA)}
                  labelB={labelFor(epB)}
                  famA={qA.data}
                  famB={qB.data}
                  diffVsInitial={diffVsInitial}
                />
              </TabsContent>

              <TabsContent value="trajectory" className="space-y-3">
                <div className="flex flex-wrap items-center gap-2">
                  <ToggleGroup
                    type="single"
                    variant="outline"
                    size="sm"
                    spacing={0}
                    value={trajMode}
                    onValueChange={(v) => v && setTrajMode(v as WorldMode)}
                    aria-label="Trajectory comparison mode"
                  >
                    <ToggleGroupItem value="read" className="h-7 gap-1.5 px-2.5 text-xs">
                      <BookOpen className="size-3.5" aria-hidden="true" />
                      Read
                    </ToggleGroupItem>
                    <ToggleGroupItem value="inspect" className="h-7 gap-1.5 px-2.5 text-xs">
                      <Microscope className="size-3.5" aria-hidden="true" />
                      Inspect
                    </ToggleGroupItem>
                  </ToggleGroup>
                  {trajMode === "inspect" && (
                    <Button
                      variant="outline"
                      size="xs"
                      className="h-7 gap-1.5 text-xs"
                      onClick={() => {
                        setThinkingExpanded((prev) => !prev)
                        setThinkingVersion((v) => v + 1)
                      }}
                    >
                      <Brain className="size-3.5" aria-hidden="true" />
                      {thinkingExpanded ? "Collapse thinking" : "Expand thinking"}
                    </Button>
                  )}
                </div>

                <div className="grid gap-4 lg:grid-cols-2">
                  <div className="flex h-[calc(100vh-16rem)] min-h-[28rem] flex-col overflow-hidden rounded-lg border">
                    <div className="shrink-0 border-b bg-muted/30 px-3 py-1.5 font-mono text-xs font-semibold">
                      A · {labelFor(epA)}
                    </div>
                    <div className="min-h-0 flex-1 overflow-y-auto">
                      <TrajectoryTimeline
                        family={qA.data}
                        episode={qA.data.episodes[0]}
                        mode={trajMode}
                        activeTurn={null}
                        thinkingExpanded={thinkingExpanded}
                        thinkingVersion={thinkingVersion}
                        compact
                      />
                    </div>
                  </div>
                  <div className="flex h-[calc(100vh-16rem)] min-h-[28rem] flex-col overflow-hidden rounded-lg border">
                    <div className="shrink-0 border-b bg-muted/30 px-3 py-1.5 font-mono text-xs font-semibold">
                      B · {labelFor(epB)}
                    </div>
                    <div className="min-h-0 flex-1 overflow-y-auto">
                      <TrajectoryTimeline
                        family={qB.data}
                        episode={qB.data.episodes[0]}
                        mode={trajMode}
                        activeTurn={null}
                        thinkingExpanded={thinkingExpanded}
                        thinkingVersion={thinkingVersion}
                        compact
                      />
                    </div>
                  </div>
                </div>
              </TabsContent>

              <TabsContent value="judging">
                <div className="grid gap-4 lg:grid-cols-2">
                  <CompareJudgingColumn label={`A · ${labelFor(epA)}`} family={qA.data} />
                  <CompareJudgingColumn label={`B · ${labelFor(epB)}`} family={qB.data} />
                </div>
              </TabsContent>
            </Tabs>
          </>
        )}
      </div>
    </div>
  )
}

function DeltaNumber({
  a,
  b,
  decimals = 0,
  higherIsBetter = true,
}: {
  a: number
  b: number
  decimals?: number
  higherIsBetter?: boolean
}) {
  const diff = b - a
  if (Math.abs(diff) < 1e-9) {
    return <span className="font-mono text-xs text-muted-foreground tabular-nums">0</span>
  }
  const sign = diff > 0 ? "+" : ""
  const good = higherIsBetter ? diff > 0 : diff < 0
  return (
    <span
      className={`font-mono text-xs font-medium tabular-nums ${
        good ? "text-emerald-700 dark:text-emerald-400" : "text-destructive"
      }`}
    >
      {sign}
      {decimals > 0 ? diff.toFixed(decimals) : diff.toLocaleString("en")}
    </span>
  )
}

function MetricsDeltaTable({
  labelA,
  labelB,
  famA,
  famB,
}: {
  labelA: string
  labelB: string
  famA: WorldFamily
  famB: WorldFamily
}) {
  const epA = famA.episodes[0]
  const epB = famB.episodes[0]
  const sA = useMemo(() => episodeStats(epA), [epA])
  const sB = useMemo(() => episodeStats(epB), [epB])

  const rubricMetrics = useMemo(() => {
    const keys: { rubric: string; metric: string | null }[] = []
    const rubrics = [...new Set([...Object.keys(famA.rubric_scores ?? {}), ...Object.keys(famB.rubric_scores ?? {})])]
    for (const rubric of rubrics) {
      const mSet = new Set<string>([
        ...Object.keys(famA.rubric_scores?.[rubric]?.metrics ?? {}),
        ...Object.keys(famB.rubric_scores?.[rubric]?.metrics ?? {}),
      ])
      if (mSet.size === 0) {
        keys.push({ rubric, metric: null })
      } else {
        for (const metric of mSet) keys.push({ rubric, metric })
      }
    }
    return keys
  }, [famA.rubric_scores, famB.rubric_scores])

  return (
    <div className="overflow-hidden rounded-lg border bg-card">
      <Table className="tabular-nums">
        <TableHeader>
          <TableRow className="hover:bg-transparent">
            <TableHead className="w-56">Metric</TableHead>
            <TableHead className="text-right font-mono text-xs">A · {labelA}</TableHead>
            <TableHead className="text-right font-mono text-xs">B · {labelB}</TableHead>
            <TableHead className="w-32 text-right font-mono text-xs">Δ (B − A)</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody className="text-xs">
          <TableRow>
            <TableCell className="font-medium text-muted-foreground">Status</TableCell>
            <TableCell className="text-right">
              <Badge variant="outline" className={statusBadgeClass(epA.status)}>
                {epA.status}
              </Badge>
            </TableCell>
            <TableCell className="text-right">
              <Badge variant="outline" className={statusBadgeClass(epB.status)}>
                {epB.status}
              </Badge>
            </TableCell>
            <TableCell className="text-right text-muted-foreground">–</TableCell>
          </TableRow>

          {(epA.failure || epB.failure) && (
            <TableRow>
              <TableCell className="font-medium text-muted-foreground">Failure</TableCell>
              <TableCell className="max-w-xs truncate text-right font-mono text-destructive" title={epA.failure ?? ""}>
                {epA.failure ?? "–"}
              </TableCell>
              <TableCell className="max-w-xs truncate text-right font-mono text-destructive" title={epB.failure ?? ""}>
                {epB.failure ?? "–"}
              </TableCell>
              <TableCell className="text-right text-muted-foreground">–</TableCell>
            </TableRow>
          )}

          <TableRow>
            <TableCell className="font-medium text-muted-foreground">Turns</TableCell>
            <TableCell className="text-right font-mono">{sA.turns}</TableCell>
            <TableCell className="text-right font-mono">{sB.turns}</TableCell>
            <TableCell className="text-right font-mono text-muted-foreground">
              {sB.turns - sA.turns === 0 ? "0" : `${sB.turns - sA.turns > 0 ? "+" : ""}${sB.turns - sA.turns}`}
            </TableCell>
          </TableRow>

          <TableRow>
            <TableCell className="font-medium text-muted-foreground">Calls</TableCell>
            <TableCell className="text-right font-mono">{sA.calls}</TableCell>
            <TableCell className="text-right font-mono">{sB.calls}</TableCell>
            <TableCell className="text-right font-mono text-muted-foreground">
              {sB.calls - sA.calls === 0 ? "0" : `${sB.calls - sA.calls > 0 ? "+" : ""}${sB.calls - sA.calls}`}
            </TableCell>
          </TableRow>

          <TableRow>
            <TableCell className="font-medium text-muted-foreground">Input tokens</TableCell>
            <TableCell className="text-right font-mono">{formatTokens(sA.inputTokens)}</TableCell>
            <TableCell className="text-right font-mono">{formatTokens(sB.inputTokens)}</TableCell>
            <TableCell className="text-right font-mono text-muted-foreground">
              {sB.inputTokens - sA.inputTokens === 0
                ? "0"
                : `${sB.inputTokens - sA.inputTokens > 0 ? "+" : ""}${(sB.inputTokens - sA.inputTokens).toLocaleString("en")}`}
            </TableCell>
          </TableRow>

          <TableRow>
            <TableCell className="font-medium text-muted-foreground">Output tokens</TableCell>
            <TableCell className="text-right font-mono">{formatTokens(sA.outputTokens)}</TableCell>
            <TableCell className="text-right font-mono">{formatTokens(sB.outputTokens)}</TableCell>
            <TableCell className="text-right font-mono text-muted-foreground">
              {sB.outputTokens - sA.outputTokens === 0
                ? "0"
                : `${sB.outputTokens - sA.outputTokens > 0 ? "+" : ""}${(sB.outputTokens - sA.outputTokens).toLocaleString("en")}`}
            </TableCell>
          </TableRow>

          <TableRow>
            <TableCell className="font-medium text-muted-foreground">Tool errors</TableCell>
            <TableCell className={`text-right font-mono ${sA.toolErrors > 0 ? "text-destructive font-semibold" : ""}`}>
              {sA.toolErrors}
            </TableCell>
            <TableCell className={`text-right font-mono ${sB.toolErrors > 0 ? "text-destructive font-semibold" : ""}`}>
              {sB.toolErrors}
            </TableCell>
            <TableCell className="text-right">
              <DeltaNumber a={sA.toolErrors} b={sB.toolErrors} higherIsBetter={false} />
            </TableCell>
          </TableRow>

          <TableRow>
            <TableCell className="font-medium text-muted-foreground">Words</TableCell>
            <TableCell className="text-right font-mono">{sA.words.toLocaleString("en")}</TableCell>
            <TableCell className="text-right font-mono">{sB.words.toLocaleString("en")}</TableCell>
            <TableCell className="text-right font-mono text-muted-foreground">
              {sB.words - sA.words === 0
                ? "0"
                : `${sB.words - sA.words > 0 ? "+" : ""}${(sB.words - sA.words).toLocaleString("en")}`}
            </TableCell>
          </TableRow>

          <TableRow>
            <TableCell className="font-medium text-muted-foreground">Files changed</TableCell>
            <TableCell className="text-right font-mono">{sA.filesChanged.length}</TableCell>
            <TableCell className="text-right font-mono">{sB.filesChanged.length}</TableCell>
            <TableCell className="text-right font-mono text-muted-foreground">
              {sB.filesChanged.length - sA.filesChanged.length === 0
                ? "0"
                : `${sB.filesChanged.length - sA.filesChanged.length > 0 ? "+" : ""}${sB.filesChanged.length - sA.filesChanged.length}`}
            </TableCell>
          </TableRow>

          {rubricMetrics.map(({ rubric, metric }) => {
            const scA = famA.rubric_scores?.[rubric]
            const scB = famB.rubric_scores?.[rubric]
            const valA = metric ? scA?.metrics?.[metric] : undefined
            const valB = metric ? scB?.metrics?.[metric] : undefined
            return (
              <TableRow key={`${rubric}:${metric ?? "__status"}`}>
                <TableCell className="font-mono text-xs">
                  <span className="text-muted-foreground">{rubric}</span>
                  {metric && <span> · {metric}</span>}
                </TableCell>
                <TableCell className="text-right font-mono">
                  {scA?.error ? (
                    <Badge variant="destructive" className="h-4 px-1.5 font-mono text-[10px]">
                      Error
                    </Badge>
                  ) : valA !== undefined ? (
                    <span className={metricValueClass(valA)}>{fmt(valA, 2)}</span>
                  ) : (
                    <span className="text-muted-foreground">–</span>
                  )}
                </TableCell>
                <TableCell className="text-right font-mono">
                  {scB?.error ? (
                    <Badge variant="destructive" className="h-4 px-1.5 font-mono text-[10px]">
                      Error
                    </Badge>
                  ) : valB !== undefined ? (
                    <span className={metricValueClass(valB)}>{fmt(valB, 2)}</span>
                  ) : (
                    <span className="text-muted-foreground">–</span>
                  )}
                </TableCell>
                <TableCell className="text-right">
                  {valA !== undefined && valB !== undefined ? (
                    <DeltaNumber a={valA} b={valB} decimals={2} higherIsBetter />
                  ) : (
                    <span className="font-mono text-muted-foreground">–</span>
                  )}
                </TableCell>
              </TableRow>
            )
          })}
        </TableBody>
      </Table>
    </div>
  )
}

function CompareFiles({
  labelA,
  labelB,
  famA,
  famB,
  diffVsInitial,
}: {
  labelA: string
  labelB: string
  famA: WorldFamily
  famB: WorldFamily
  diffVsInitial: boolean
}) {
  const writtenPaths = useMemo(() => {
    const set = new Set<string>()
    for (const w of famA.workspace?.writes ?? []) set.add(w.path)
    for (const w of famB.workspace?.writes ?? []) set.add(w.path)
    return [...set].sort()
  }, [famA.workspace, famB.workspace])

  if (writtenPaths.length === 0) {
    // Fall back to model written replies when no workspace files were written.
    const labels = [
      ...new Set([
        ...famA.episodes[0].written.map((w) => w.label),
        ...famB.episodes[0].written.map((w) => w.label),
      ]),
    ]
    if (labels.length === 0) {
      return (
        <p className="rounded-md border border-dashed p-6 text-center text-sm text-muted-foreground">
          Neither rollout wrote files or text outputs.
        </p>
      )
    }
    return (
      <div className="space-y-5">
        {labels.map((label) => {
          const textA = famA.episodes[0].written.find((w) => w.label === label)?.text
          const textB = famB.episodes[0].written.find((w) => w.label === label)?.text
          return (
            <section key={label} className="overflow-hidden rounded-lg border">
              <div className="border-b bg-muted/30 px-3 py-1.5 font-mono text-xs font-medium">
                {label}
              </div>
              <div className="grid divide-y lg:grid-cols-2 lg:divide-x lg:divide-y-0">
                <div className="p-3">
                  <div className="mb-1.5 font-mono text-[11px] text-muted-foreground">A · {labelA}</div>
                  {textA ? (
                    <pre className="max-h-[32rem] overflow-auto font-serif text-sm leading-relaxed whitespace-pre-wrap wrap-break-word">
                      {textA}
                    </pre>
                  ) : (
                    <p className="text-xs text-muted-foreground">Not produced.</p>
                  )}
                </div>
                <div className="p-3">
                  <div className="mb-1.5 font-mono text-[11px] text-muted-foreground">B · {labelB}</div>
                  {textB ? (
                    <pre className="max-h-[32rem] overflow-auto font-serif text-sm leading-relaxed whitespace-pre-wrap wrap-break-word">
                      {textB}
                    </pre>
                  ) : (
                    <p className="text-xs text-muted-foreground">Not produced.</p>
                  )}
                </div>
              </div>
            </section>
          )
        })}
      </div>
    )
  }

  return (
    <div className="space-y-5">
      {writtenPaths.map((path) => {
        const initA = famA.workspace.initial_files[path] ?? ""
        const finalA = famA.workspace.final_files[path]
        const wroteA = famA.workspace.writes.some((w) => w.path === path)
        const initB = famB.workspace.initial_files[path] ?? ""
        const finalB = famB.workspace.final_files[path]
        const wroteB = famB.workspace.writes.some((w) => w.path === path)

        return (
          <section key={path} className="overflow-hidden rounded-lg border bg-card">
            <div className="flex items-center gap-2 border-b bg-muted/30 px-3 py-1.5 font-mono text-xs font-medium">
              <FileCode2 className="size-3.5 text-muted-foreground" aria-hidden="true" />
              <span>{path}</span>
            </div>
            <div className="grid divide-y lg:grid-cols-2 lg:divide-x lg:divide-y-0">
              <div className="min-w-0 p-3">
                <div className="mb-2 flex items-center justify-between font-mono text-[11px] text-muted-foreground">
                  <span>A · {labelA}</span>
                  {!wroteA && <span>unchanged</span>}
                </div>
                {finalA === undefined ? (
                  <p className="text-xs text-muted-foreground">File not present.</p>
                ) : diffVsInitial && wroteA ? (
                  <DiffView lines={computeUnifiedDiff(initA, finalA, 3)} maxHeightClass="max-h-[32rem]" />
                ) : (
                  <pre className="max-h-[32rem] overflow-auto rounded-md border bg-muted/30 p-3 font-mono text-xs leading-5 whitespace-pre-wrap wrap-break-word">
                    {finalA}
                  </pre>
                )}
              </div>

              <div className="min-w-0 p-3">
                <div className="mb-2 flex items-center justify-between font-mono text-[11px] text-muted-foreground">
                  <span>B · {labelB}</span>
                  {!wroteB && <span>unchanged</span>}
                </div>
                {finalB === undefined ? (
                  <p className="text-xs text-muted-foreground">File not present.</p>
                ) : diffVsInitial && wroteB ? (
                  <DiffView lines={computeUnifiedDiff(initB, finalB, 3)} maxHeightClass="max-h-[32rem]" />
                ) : (
                  <pre className="max-h-[32rem] overflow-auto rounded-md border bg-muted/30 p-3 font-mono text-xs leading-5 whitespace-pre-wrap wrap-break-word">
                    {finalB}
                  </pre>
                )}
              </div>
            </div>
          </section>
        )
      })}
    </div>
  )
}

function CompareJudgingColumn({ label, family }: { label: string; family: WorldFamily }) {
  const episode = family.episodes[0]
  const rubricEntries = Object.entries(family.rubric_scores ?? {})
  const findings: Judgment[] = episode.judgments ?? []

  return (
    <div className="space-y-4 rounded-lg border bg-card p-3.5">
      <div className="border-b pb-2 font-mono text-xs font-semibold">{label}</div>

      <div className="space-y-2">
        {rubricEntries.length === 0 ? (
          <p className="text-xs text-muted-foreground">No rubric scores.</p>
        ) : (
          rubricEntries.map(([rubric, sc]) => (
            <div
              key={rubric}
              className={`rounded-md border p-2.5 text-xs ${
                sc.error ? "border-destructive/40 bg-destructive/5" : "bg-muted/15"
              }`}
            >
              <div className="font-mono font-semibold">{rubric}</div>
              {sc.error ? (
                <div className="mt-1.5 flex items-start gap-1.5 text-destructive">
                  <AlertCircle className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
                  <pre className="min-w-0 flex-1 font-mono text-[11px] whitespace-pre-wrap wrap-break-word">
                    {sc.not_scored || "Scorer error"}
                  </pre>
                </div>
              ) : (
                <dl className="mt-1.5 grid grid-cols-[1fr_auto] gap-x-4 gap-y-1 font-mono tabular-nums">
                  {Object.entries(sc.metrics ?? {}).map(([m, v]) => (
                    <div key={m} className="contents">
                      <dt className="text-muted-foreground">{m}</dt>
                      <dd className={metricValueClass(v)}>{fmt(v, 2)}</dd>
                    </div>
                  ))}
                </dl>
              )}
            </div>
          ))
        )}
      </div>

      <div className="space-y-2">
        <div className="flex items-center justify-between text-xs">
          <span className="font-medium text-muted-foreground uppercase tracking-wide">Findings</span>
          <span className="font-mono text-muted-foreground tabular-nums">{findings.length}</span>
        </div>
        {findings.length === 0 ? (
          <p className="text-xs text-muted-foreground">No findings recorded.</p>
        ) : (
          <ul className="space-y-2">
            {findings.map((f) => {
              const scope =
                f.covers && typeof f.covers === "object" && "turn" in f.covers
                  ? `Turn ${f.covers.turn + 1}`
                  : "Whole task"
              return (
                <li key={f.id} className="rounded-md border p-2.5 text-xs">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="font-medium text-foreground">
                        {readable(f.criterion ?? f.metric)}
                      </div>
                      <div className="text-[11px] text-muted-foreground">
                        {f.rubric ? `${f.rubric} · ` : ""}
                        {scope}
                        {f.seat ? ` · ${seatName(f.seat, episode.actor_names)}` : ""}
                      </div>
                    </div>
                    <Badge
                      variant="outline"
                      className={`shrink-0 font-mono text-[11px] tabular-nums ${findingScoreBadgeClass(f)}`}
                    >
                      {findingResultText(f)}
                    </Badge>
                  </div>
                  {(f.turn_cites ?? []).length > 0 && (
                    <ul className="mt-2 space-y-1 border-t pt-2">
                      {f.turn_cites!.map((c, idx) => (
                        <li key={idx} className="text-foreground/85 wrap-break-word">
                          <span className="mr-1.5 font-mono text-[10px] text-muted-foreground">
                            t{c.turn + 1}
                          </span>
                          {c.note}
                        </li>
                      ))}
                    </ul>
                  )}
                  {f.replies && f.replies.length > 0 && (
                    <Collapsible className="group/cr mt-2 border-t pt-1.5">
                      <CollapsibleTrigger className="flex items-center gap-1 text-[11px] text-muted-foreground hover:text-foreground">
                        <ChevronDown
                          className="size-3 -rotate-90 transition-transform group-data-[state=open]/cr:rotate-0"
                          aria-hidden="true"
                        />
                        Raw judge reply
                      </CollapsibleTrigger>
                      <CollapsibleContent className="mt-1.5">
                        {f.replies.map((r, i) => (
                          <pre
                            key={i}
                            className="max-h-52 overflow-auto rounded border bg-muted/40 p-2 font-mono text-[11px] whitespace-pre-wrap wrap-break-word"
                          >
                            {r}
                          </pre>
                        ))}
                      </CollapsibleContent>
                    </Collapsible>
                  )}
                </li>
              )
            })}
          </ul>
        )}
      </div>
    </div>
  )
}
