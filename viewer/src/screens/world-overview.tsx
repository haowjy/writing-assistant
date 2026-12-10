// World Overview (frame 0): a vertical timeline of the world's states, their files, and
// one scannable line per situation with rollout dots and a one-line summary.
import { useQuery } from "@tanstack/react-query"
import { Link, useNavigate } from "@tanstack/react-router"
import { AlertCircle, ArrowLeft, ChevronRight, FolderOpen, WandSparkles } from "lucide-react"
import { useMemo, useState } from "react"

import { GrpoRolloutSheet } from "@/components/grpo-rollouts"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { errorsQuery, latestErrors, trainingRolloutsQuery, worldQuery, worldsQuery, type GrpoRolloutSummary } from "@/lib/api"
import { cn } from "@/lib/utils"
import { formatAdv, kindBadgeClass, rewardToneClass } from "@/lib/view"
import { compareSearch, overviewSearch, rolloutSearch, stateSearch } from "@/router"
import { situationSummaryParts } from "@/screens/world/capability-scores"
import { ComparePickerPopover } from "@/screens/world/compare-picker"
import { buildWorldTimeline } from "@/screens/world/timeline-model"
import { taskKindShort } from "@/screens/world/utils"
import { WorldSwitcher } from "@/screens/world/world-switcher"
import { WorldTopBar } from "@/screens/world/world-topbar"

const FROM = "/worlds/$world" as const

export function WorldOverview({
  worldName,
  judges,
}: {
  worldName: string
  judges?: string
}) {
  const navigate = useNavigate({ from: FROM })
  const { data: worlds = [] } = useQuery(worldsQuery)
  const { data, error } = useQuery(worldQuery(worldName, judges))
  const { data: grpoData } = useQuery(trainingRolloutsQuery({ world: worldName }))
  const [selectedGrpoId, setSelectedGrpoId] = useState<string | null>(null)

  const grpoRollouts = grpoData?.rollouts ?? []
  const grpoBySituation = useMemo(() => {
    const map = new Map<string, GrpoRolloutSummary[]>()
    for (const r of grpoData?.rollouts ?? []) {
      if (!r.situation_id) continue
      const list = map.get(r.situation_id) ?? []
      list.push(r)
      map.set(r.situation_id, list)
    }
    return map
  }, [grpoData?.rollouts])

  const summaryWorld = useMemo(() => worlds.find((w) => w.name === worldName) ?? null, [worlds, worldName])
  const { data: errors } = useQuery(errorsQuery({ world: worldName }, !data))
  const worldErrors = latestErrors(errors)

  const timeline = useMemo(() => (data ? buildWorldTimeline(data) : null), [data])

  const comparableSituations = useMemo(() => {
    if (!timeline) return []
    return timeline.sections.flatMap((sec) =>
      sec.situations.filter((s) => s.rollouts.length >= 2),
    )
  }, [timeline])

  const openRollout = (epId: string) => {
    void navigate({
      to: FROM,
      params: { world: worldName },
      search: rolloutSearch({ ep: epId, judges }),
    })
  }

  /** a state, optionally with a situation or Task Maker run open in its Placed here pane */
  const openState = (stateId: string, open?: string) => {
    void navigate({
      to: FROM,
      params: { world: worldName },
      search: stateSearch({
        state: stateId,
        tab: open ? "situations" : undefined,
        open,
        judges,
      }),
    })
  }

  const openCompare = (a: string, b: string) => {
    void navigate({
      to: FROM,
      params: { world: worldName },
      search: compareSearch({ ep: a, compare: b, judges }),
    })
  }

  const failed =
    Boolean(error) ||
    Boolean(
      data &&
        !data.root &&
        data.situations.length === 0 &&
        (data.status === "error" || summaryWorld?.status === "error"),
    )

  const isHandWritten = Boolean(
    data && data.root && !data.situations.some((s) => s.kind === "build_world"),
  )

  return (
    <div className="flex h-full min-h-0 flex-col bg-background">
      <WorldTopBar
        left={
          <>
            <Button variant="outline" size="xs" className="h-7 shrink-0 gap-1 px-2 text-xs" asChild>
              <Link to="/worlds">
                <ArrowLeft className="size-3.5" aria-hidden="true" />
                <span>Worlds</span>
              </Link>
            </Button>

            {worlds.length > 1 && worlds.some((w) => w.name === worldName) ? (
              <WorldSwitcher
                worlds={worlds}
                current={worldName}
                onSelect={(v) => void navigate({ to: FROM, params: { world: v } })}
              />
            ) : (
              <span className="truncate px-1 text-sm font-semibold tracking-tight text-foreground">
                {worldName}
              </span>
            )}

            {data && timeline && (
              <div className="hidden min-w-0 items-center gap-2 truncate text-xs text-muted-foreground tabular-nums md:flex">
                {isHandWritten && <span>written by hand</span>}
                <span>
                  {timeline.sections.length} {timeline.sections.length === 1 ? "state" : "states"}
                </span>
                <span>
                  {data.situations.length} {data.situations.length === 1 ? "situation" : "situations"}
                </span>
                <span>
                  {timeline.totalRollouts} {timeline.totalRollouts === 1 ? "rollout" : "rollouts"}
                </span>
                {timeline.flaggedCount > 0 && (
                  <span className="font-medium text-destructive">{timeline.flaggedCount} marked !</span>
                )}
                {timeline.buildError && (
                  <span className="font-medium text-destructive" title={timeline.buildError}>
                    build error
                  </span>
                )}
                {data.gate && (
                  <span
                    className={
                      data.gate.passed
                        ? "text-emerald-700 dark:text-emerald-400"
                        : "font-medium text-destructive"
                    }
                  >
                    {data.gate.passed ? "gate passed" : "gate failed"}
                  </span>
                )}
              </div>
            )}
          </>
        }
        right={
          <>
            {data && data.profiles.length > 1 && (
              <Select
                value={data.profile || data.profiles[0]}
                onValueChange={(p) =>
                  void navigate({
                    to: FROM,
                    params: { world: worldName },
                    search: overviewSearch(p),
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

            <ComparePickerPopover situations={comparableSituations} onCompare={openCompare} />

          </>
        }
      />

      <main className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto w-full max-w-[1120px] px-6 py-6">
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
                    </div>
                    <p className="text-xs text-muted-foreground">
                      This world did not produce a loadable state.
                    </p>
                  </div>
                </div>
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
          ) : !data || !timeline ? (
            <div className="space-y-4">
              <Skeleton className="h-8 w-64" />
              <Skeleton className="h-14 w-full" />
              <Skeleton className="h-14 w-full" />
              <Skeleton className="h-14 w-full" />
            </div>
          ) : timeline.sections.length === 0 ? (
            <p className="text-sm text-muted-foreground">No states recorded for this world yet.</p>
          ) : (
            <ol className="relative space-y-6 pl-7 before:absolute before:top-2.5 before:bottom-2.5 before:left-[6px] before:w-px before:bg-border">
              {timeline.sections.map((sec) => {
                const isBuilt = sec.state.ep_id === data.build_rollout
                return (
                  <li
                    key={sec.state.ep_id}
                    className="relative"
                  >
                    <span
                      aria-hidden="true"
                      className="absolute top-2 -left-7 size-3.5 rounded-full border-2 border-foreground bg-background"
                    />

                    <div className="mb-2.5 flex flex-wrap items-center gap-2.5">
                      <h2 className="text-sm font-semibold text-foreground">{sec.label}</h2>
                      <Button
                        variant="outline"
                        size="xs"
                        className="h-6 gap-1.5 px-2 text-xs font-normal tabular-nums"
                        onClick={() => openState(sec.state.ep_id)}
                      >
                        <FolderOpen className="size-3 text-muted-foreground" aria-hidden="true" />
                        <span>
                          {sec.state.files_count} {sec.state.files_count === 1 ? "file" : "files"}
                        </span>
                      </Button>
                      {sec.madeBy && (
                        <span className="text-xs text-muted-foreground">from {sec.madeBy.label}</span>
                      )}
                      {isBuilt && data.gate && (
                        <Badge
                          variant="outline"
                          className={`h-5 px-1.5 text-[11px] font-normal ${
                            data.gate.passed
                              ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400"
                              : "border-destructive/35 bg-destructive/10 text-destructive"
                          }`}
                        >
                          {data.gate.passed ? "gate passed" : "gate failed"}
                        </Badge>
                      )}
                    </div>

                    {sec.state.proposals.map((run) => (
                      <button
                        key={run.ep_id}
                        type="button"
                        onClick={() => openState(sec.state.ep_id, run.ep_id)}
                        className="mb-1.5 flex cursor-pointer items-center gap-1.5 text-xs text-muted-foreground hover:text-foreground"
                      >
                        <WandSparkles className="size-3.5" aria-hidden="true" />
                        <span className="font-medium text-foreground">Task Maker</span>
                        {run.model ? `${run.model} · ` : ""}
                        {run.kept} kept · {run.dropped} dropped
                        <ChevronRight className="size-3.5" aria-hidden="true" />
                      </button>
                    ))}

                    {sec.situations.length === 0 ? (
                      <p className="text-xs text-muted-foreground">No situations placed on this state.</p>
                    ) : (
                      <ul className="space-y-1.5">
                        {sec.situations.map((sitEntry) => {
                          const firstEp = sitEntry.rollouts[0]?.rollout.ep_id
                          const summary = situationSummaryParts(
                            sitEntry.situation,
                            sitEntry.situation.kind === "build_world" ? data.gate : null,
                          )
                          return (
                            <li key={sitEntry.situation.name}>
                              <div
                                className="relative flex flex-wrap items-center gap-x-3 gap-y-1.5 rounded-lg border bg-card px-3 py-2 text-xs transition-colors hover:border-foreground/35 hover:bg-muted/35 sm:flex-nowrap"
                              >
                                <button
                                    type="button"
                                    onClick={() =>
                                      firstEp ? openRollout(firstEp) : openState(sec.state.ep_id, sitEntry.situation.name)
                                    }
                                    className="w-24 shrink-0 cursor-pointer text-left font-semibold text-foreground after:absolute after:inset-0 after:content-[''] focus-visible:outline-none focus-visible:after:rounded-lg focus-visible:after:ring-2 focus-visible:after:ring-ring"
                                  >
                                    {sitEntry.label}
                                  </button>
                                <span className="w-28 shrink-0 text-muted-foreground">
                                  {taskKindShort(sitEntry.situation.kind)}
                                </span>

                                <div className="flex min-w-28 shrink-0 items-center gap-1.5">
                                  {sitEntry.rollouts.length === 0 ? (
                                    sitEntry.buildError ? (
                                      <Tooltip>
                                        <TooltipTrigger asChild>
                                          <span
                                            className="inline-flex size-4 items-center justify-center rounded-full border-[1.5px] border-destructive bg-destructive/10 font-mono text-[10px] font-bold leading-none text-destructive"
                                            aria-label={`${sitEntry.label}: build error: ${sitEntry.buildError}`}
                                          >
                                            !
                                          </span>
                                        </TooltipTrigger>
                                        <TooltipContent>
                                          {sitEntry.label} · build error: {sitEntry.buildError}
                                        </TooltipContent>
                                      </Tooltip>
                                    ) : (
                                      <Tooltip>
                                        <TooltipTrigger asChild>
                                          <span
                                            className="inline-block size-3.5 rounded-full border border-dashed border-muted-foreground/60 bg-background"
                                            aria-label={`${sitEntry.label}: not run yet`}
                                          />
                                        </TooltipTrigger>
                                        <TooltipContent>{sitEntry.label} · Not run yet</TooltipContent>
                                      </Tooltip>
                                    )
                                  ) : (
                                    sitEntry.rollouts.map((r) => {
                                      const tip = [
                                        `${r.situationLabel} · rollout ${r.index}`,
                                        r.modelLabel,
                                        r.problems.length ? r.problems.join(", ") : null,
                                      ]
                                        .filter(Boolean)
                                        .join(" · ")
                                      return (
                                        <Tooltip key={r.rollout.ep_id}>
                                          <TooltipTrigger asChild>
                                            <button
                                              type="button"
                                              aria-label={tip}
                                              onClick={() => openRollout(r.rollout.ep_id)}
                                              className={`relative z-10 inline-flex size-4 cursor-pointer items-center justify-center rounded-full font-mono text-[10px] leading-none transition-colors ${
                                                r.flagged
                                                  ? "border-[1.5px] border-destructive bg-destructive/10 font-bold text-destructive hover:bg-destructive/20"
                                                  : "border border-muted-foreground/60 bg-background hover:border-foreground hover:bg-foreground hover:text-background"
                                              }`}
                                            >
                                              {r.flagged ? "!" : null}
                                            </button>
                                          </TooltipTrigger>
                                          <TooltipContent>{tip}</TooltipContent>
                                        </Tooltip>
                                      )
                                    })
                                  )}
                                </div>

                                <div className="flex min-w-0 flex-1 items-center gap-2 text-muted-foreground tabular-nums">
                                  {sitEntry.rollouts.length === 0 ? (
                                    sitEntry.buildError ? (
                                      <span className="min-w-0 truncate font-medium text-destructive" title={sitEntry.buildError}>
                                        build error: {sitEntry.buildError}
                                      </span>
                                    ) : (
                                      <span>Not run yet</span>
                                    )
                                  ) : (
                                    <>
                                      <span className="min-w-0 truncate">{summary.models.join("   ·   ")}</span>
                                      {summary.issues.length > 0 && (
                                        <span className="shrink-0 font-medium text-destructive">
                                          · {summary.issues.join(" · ")}
                                        </span>
                                      )}
                                    </>
                                  )}
                                </div>
                                {(() => {
                                  const sitGrpo = grpoBySituation.get(sitEntry.situation.name)
                                  if (!sitGrpo?.length) return null
                                  return (
                                    <div className="relative z-10 flex shrink-0 flex-wrap items-center gap-1">
                                      {sitGrpo.map((gr) => (
                                        <button
                                          key={gr.id}
                                          type="button"
                                          onClick={(e) => {
                                            e.stopPropagation()
                                            setSelectedGrpoId(gr.id)
                                          }}
                                          title={`GRPO Step ${gr.step} #${gr.idx} · reward ${gr.reward.toFixed(3)} (${formatAdv(gr.advantage)})`}
                                          className="inline-flex cursor-pointer items-center gap-1 rounded border bg-background px-1.5 py-0.5 font-mono text-[11px] hover:border-foreground/50 hover:bg-muted"
                                        >
                                          <span className="text-muted-foreground">S{gr.step}#{gr.idx}</span>
                                          <span className={cn("font-semibold", rewardToneClass(gr.reward))}>
                                            {gr.reward.toFixed(2)}
                                          </span>
                                        </button>
                                      ))}
                                    </div>
                                  )
                                })()}
                              </div>
                            </li>
                          )
                        })}
                      </ul>
                    )}
                  </li>
                )
              })}
            </ol>
          )}

          {grpoRollouts.length > 0 && (
            <section className="mt-8 space-y-2.5 border-t pt-6">
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-sm font-semibold">
                  Training Rollouts{" "}
                  <span className="font-mono text-xs font-normal text-muted-foreground tabular-nums">
                    ({grpoRollouts.length})
                  </span>
                </h2>
                <Link
                  to="/training"
                  search={{ tab: "rollouts", world: worldName }}
                  className="text-xs text-muted-foreground underline-offset-2 hover:text-foreground hover:underline"
                >
                  Open in Training Rollouts →
                </Link>
              </div>
              <div className="divide-y rounded-lg border bg-card">
                {grpoRollouts.map((gr) => (
                  <button
                    key={gr.id}
                    type="button"
                    onClick={() => setSelectedGrpoId(gr.id)}
                    className="flex w-full cursor-pointer flex-wrap items-center gap-x-3 gap-y-1 px-3 py-2 text-left text-xs transition-colors hover:bg-muted/40"
                  >
                    <span className="font-mono font-semibold tabular-nums">
                      S{gr.step}#{gr.idx}
                    </span>
                    {gr.kind && (
                      <Badge variant="outline" className={cn("h-4.5 px-1.5 text-[10px] font-medium", kindBadgeClass(gr.kind))}>
                        {gr.kind}
                      </Badge>
                    )}
                    <span className="min-w-0 truncate font-mono text-muted-foreground">
                      {gr.situation_id ?? gr.prompt_preview}
                    </span>
                    <div className="ml-auto flex shrink-0 flex-wrap items-center gap-1.5">
                      {gr.penalties.map((p) => (
                        <Badge
                          key={p.key}
                          variant="outline"
                          className="h-4 border-red-500/35 bg-red-500/10 px-1 font-mono text-[10px] text-red-700 dark:text-red-300"
                        >
                          {p.name}:{p.value.toFixed(2)}
                        </Badge>
                      ))}
                      <span className={cn("font-mono font-semibold tabular-nums", rewardToneClass(gr.reward))}>
                        {gr.reward.toFixed(3)}
                      </span>
                      <span className="font-mono text-muted-foreground tabular-nums">
                        ({formatAdv(gr.advantage)})
                      </span>
                    </div>
                  </button>
                ))}
              </div>
            </section>
          )}
        </div>
      </main>
      <GrpoRolloutSheet epId={selectedGrpoId} onClose={() => setSelectedGrpoId(null)} />
    </div>
  )
}
