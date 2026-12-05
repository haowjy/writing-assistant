import { useQuery } from "@tanstack/react-query"
import { Link, useNavigate } from "@tanstack/react-router"
import { AlertCircle, ArrowLeft, ChevronsDownUp, ChevronsUpDown, GitCommitVertical } from "lucide-react"
import { useMemo, useState } from "react"
import { useDefaultLayout } from "react-resizable-panels"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { errorsQuery, latestErrors, worldQuery, worldsQuery, type WorldGroup, type WorldSituation } from "@/lib/api"
import type { WorldSearch } from "@/router"
import { RubricDialog } from "@/screens/world/rubric-dialog"
import { narrow, useMedia } from "@/screens/world/split"
import { rolloutHasJudgeError } from "@/screens/world/utils"
import { WorkspacePanel } from "@/screens/world/workspace-panel"
import { WorldSwitcher } from "@/screens/world/world-switcher"
import { matchesFilter, type StatusFilter, WorldTimeline } from "@/screens/world/world-timeline"
import { WorldTopBar } from "@/screens/world/world-topbar"

const FROM = "/worlds/$world" as const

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
  const { data, error } = useQuery(worldQuery(worldName, judges))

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
                onValueChange={(v) => {
                  if (!v) return
                  const next = v as StatusFilter
                  setFilter(next)
                  // open the situations that hold a match, so the filter shows its rollouts
                  if (next !== "all" && data) {
                    setOpenSits(new Set(data.situations.filter((x) => x.groups.some((g) => g.rollouts.some((r) => matchesFilter(r, next)))).map((x) => x.name)))
                  }
                }}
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
            ) : (
              <div className="space-y-4">
                <Skeleton className="h-9 w-80" />
                <Skeleton className="h-28 w-full" />
                <Skeleton className="h-56 w-full" />
              </div>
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
                    onOpenRollout={openRollout}
                    onCompare={openCompare}
                    openWorkspace={workspaceAt}
                    onOpenWorkspace={showWorkspace}
                    onOpenRubric={setRubricOpen}
                  />

            </>
          </div>
        </main>
                </div>
              </section>
            </ResizablePanel>
            <ResizableHandle className="w-2 bg-transparent aria-[orientation=horizontal]:h-2" />
            <ResizablePanel id="rollout-right" minSize={stacked ? "20%" : "18rem"}>
              {workspaceAt ? <WorkspacePanel key={workspaceAt} world={data} at={workspaceAt} onOpenRollout={openRollout} />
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

