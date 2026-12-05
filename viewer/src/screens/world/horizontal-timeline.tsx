// One-row horizontal timeline across the top of the reader: states as nodes, situations as
// labelled groups of rollout dots, "!" on flagged rollouts, folding for earlier states, and
// right-edge fade when the row continues.
import { ChevronUp, Menu } from "lucide-react"
import { Fragment, useCallback, useEffect, useRef, useState } from "react"

import { Button } from "@/components/ui/button"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { World } from "@/lib/api"
import type { ActiveSelection, WorldTimelineModel } from "@/screens/world/timeline-model"
import { situationShortName, taskKindTiny } from "@/screens/world/utils"

export function HorizontalTimeline({
  world,
  model,
  selection,
  onSelectRollout,
  onSelectState,
  onOverview,
  onHide,
}: {
  world: World
  model: WorldTimelineModel
  selection: ActiveSelection
  onSelectRollout: (epId: string) => void
  onSelectState: (stateId: string) => void
  onOverview: () => void
  onHide: () => void
}) {
  const scrollRef = useRef<HTMLDivElement>(null)
  const [unfolded, setUnfolded] = useState(false)
  const [canScrollRight, setCanScrollRight] = useState(false)

  // Reset fold state when switching worlds.
  useEffect(() => {
    setUnfolded(false)
  }, [world.name])

  const activeStateIdx = (() => {
    for (const sec of model.sections) {
      if (selection.kind === "state" && sec.state.ep_id === selection.stateId) return sec.stateIndex
      if (
        selection.kind === "rollout" &&
        sec.situations.some((s) => s.rollouts.some((r) => r.rollout.ep_id === selection.epId))
      ) {
        return sec.stateIndex
      }
    }
    return 0
  })()

  // Fold earlier states when the world is long (>2 states) and we're past the first state.
  const foldCount = !unfolded && model.sections.length > 2 && activeStateIdx > 0 ? activeStateIdx : 0
  const visibleSections = foldCount > 0 ? model.sections.slice(foldCount) : model.sections

  const updateOverflow = useCallback(() => {
    const el = scrollRef.current
    if (!el) return
    setCanScrollRight(el.scrollWidth - el.clientWidth - el.scrollLeft > 4)
  }, [])

  // Keep the selected dot/node scrolled into view and update right-edge fade.
  useEffect(() => {
    const el = scrollRef.current
    if (!el) return
    const active = el.querySelector<HTMLElement>('[data-timeline-active="true"]')
    active?.scrollIntoView({ inline: "nearest", block: "nearest", behavior: "smooth" })
    updateOverflow()
  }, [selection, foldCount, updateOverflow])

  useEffect(() => {
    const el = scrollRef.current
    if (!el) return
    updateOverflow()
    const ro = new ResizeObserver(updateOverflow)
    ro.observe(el)
    return () => ro.disconnect()
  }, [updateOverflow])

  return (
    <div
      role="navigation"
      aria-label="World timeline"
      className="flex h-9 shrink-0 items-center gap-1.5 border-b bg-muted/35 px-2 text-xs"
    >
      <Tooltip>
        <TooltipTrigger asChild>
          <Button variant="outline" size="xs" className="h-6 shrink-0 gap-1 px-2 text-xs" onClick={onOverview}>
            <Menu className="size-3" aria-hidden="true" />
            <span>Overview</span>
          </Button>
        </TooltipTrigger>
        <TooltipContent>World overview (Esc)</TooltipContent>
      </Tooltip>

      <Tooltip>
        <TooltipTrigger asChild>
          <Button
            variant="outline"
            size="icon-xs"
            className="size-6 shrink-0"
            onClick={onHide}
            aria-label="Hide timeline"
          >
            <ChevronUp className="size-3.5" aria-hidden="true" />
          </Button>
        </TooltipTrigger>
        <TooltipContent>Hide timeline (T)</TooltipContent>
      </Tooltip>

      <div className="relative flex h-full min-w-0 flex-1 items-center overflow-hidden">
        <div
          ref={scrollRef}
          onScroll={updateOverflow}
          onWheel={(e) => {
            const el = scrollRef.current
            if (!el || el.scrollWidth <= el.clientWidth) return
            if (Math.abs(e.deltaY) > Math.abs(e.deltaX)) {
              el.scrollLeft += e.deltaY
            }
          }}
          className="flex h-full w-full items-center overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
        >
          <div className="relative flex min-w-max items-center gap-3 px-2 before:pointer-events-none before:absolute before:inset-x-0 before:top-1/2 before:h-px before:bg-border">
            {foldCount > 0 && (
              <button
                type="button"
                onClick={() => setUnfolded(true)}
                title="Show earlier states"
                className="relative z-10 inline-flex h-5 items-center rounded-full border border-dashed border-foreground/50 bg-background px-2 text-[11px] text-muted-foreground transition-colors hover:border-foreground hover:text-foreground"
              >
                ⋯ {foldCount} earlier {foldCount === 1 ? "state" : "states"}
              </button>
            )}

            {visibleSections.map((sec) => {
              const stateActive = selection.kind === "state" && selection.stateId === sec.state.ep_id
              return (
                <Fragment key={sec.state.ep_id}>
                  <button
                    type="button"
                    data-timeline-active={stateActive || undefined}
                    aria-current={stateActive ? "page" : undefined}
                    onClick={() => onSelectState(sec.state.ep_id)}
                    className={`relative z-10 inline-flex h-6 items-center gap-1.5 rounded-full px-2 text-[11px] font-semibold whitespace-nowrap transition-colors ${
                      stateActive
                        ? "bg-foreground text-background"
                        : "bg-background/95 text-foreground ring-1 ring-border hover:bg-muted"
                    }`}
                  >
                    <span
                      aria-hidden="true"
                      className={`size-2.5 rounded-full border-2 ${
                        stateActive ? "border-background bg-foreground" : "border-foreground bg-background"
                      }`}
                    />
                    <span>{sec.label}</span>
                  </button>

                  {sec.situations.map((sitEntry) => {
                    const shortName = situationShortName(sitEntry.situation, world)
                    const tinyKind = taskKindTiny(sitEntry.situation.kind)
                    const firstEp = sitEntry.rollouts[0]?.rollout.ep_id
                    return (
                      <Fragment key={sitEntry.situation.name}>
                        <div className="relative z-10 flex items-center gap-1 rounded bg-background/95 px-1.5 py-0.5">
                          {firstEp ? (
                            <button
                              type="button"
                              onClick={() => onSelectRollout(firstEp)}
                              title={`${sitEntry.label}${tinyKind ? ` · ${tinyKind}` : ""}`}
                              className="mr-0.5 text-[11px] font-semibold whitespace-nowrap text-foreground hover:underline"
                            >
                              {shortName}
                              {tinyKind && (
                                <span className="ml-1 font-normal text-muted-foreground">{tinyKind}</span>
                              )}
                            </button>
                          ) : (
                            <span className="mr-0.5 text-[11px] font-semibold whitespace-nowrap text-muted-foreground">
                              {shortName}
                              {tinyKind && <span className="ml-1 font-normal">{tinyKind}</span>}
                            </span>
                          )}

                          {sitEntry.rollouts.length === 0 ? (
                            sitEntry.buildError ? (
                              <Tooltip>
                                <TooltipTrigger asChild>
                                  <span
                                    className="inline-flex size-3.5 items-center justify-center rounded-full border-[1.5px] border-destructive bg-destructive/10 font-mono text-[9px] font-bold leading-none text-destructive"
                                    aria-label={`${sitEntry.label}: build error: ${sitEntry.buildError}`}
                                  >
                                    !
                                  </span>
                                </TooltipTrigger>
                                <TooltipContent>{sitEntry.label} · build error: {sitEntry.buildError}</TooltipContent>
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
                              const active = selection.kind === "rollout" && selection.epId === r.rollout.ep_id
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
                                      data-timeline-active={active || undefined}
                                      aria-current={active ? "page" : undefined}
                                      aria-label={tip}
                                      onClick={() => onSelectRollout(r.rollout.ep_id)}
                                      className={`inline-flex items-center justify-center rounded-full font-mono leading-none transition-colors ${
                                        active
                                          ? `size-5.5 bg-foreground text-[11px] font-semibold text-background ${
                                              r.flagged ? "ring-2 ring-destructive ring-offset-1 ring-offset-background" : ""
                                            }`
                                          : r.flagged
                                            ? "size-3.5 border-[1.5px] border-destructive bg-destructive/10 text-[9px] font-bold text-destructive hover:bg-destructive/20"
                                            : "size-3.5 border border-muted-foreground/60 bg-background hover:border-foreground"
                                      }`}
                                    >
                                      {active ? r.index : r.flagged ? "!" : null}
                                    </button>
                                  </TooltipTrigger>
                                  <TooltipContent>{tip}</TooltipContent>
                                </Tooltip>
                              )
                            })
                          )}
                        </div>

                        {sitEntry.makesNextStateId && (
                          <span
                            aria-hidden="true"
                            className="relative z-10 -mx-1.5 bg-background/95 px-0.5 text-xs text-muted-foreground"
                          >
                            →
                          </span>
                        )}
                      </Fragment>
                    )
                  })}
                </Fragment>
              )
            })}
          </div>
        </div>

        {canScrollRight && (
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-y-0 right-0 w-10 bg-linear-to-r from-transparent to-muted/95"
          />
        )}
      </div>

      {(canScrollRight || foldCount > 0 || model.sections.length > 2) && (
        <span className="shrink-0 font-mono text-[11px] whitespace-nowrap text-muted-foreground tabular-nums">
          {model.sections.length} {model.sections.length === 1 ? "state" : "states"} · {model.totalRollouts}{" "}
          {model.totalRollouts === 1 ? "rollout" : "rollouts"}
        </span>
      )}
    </div>
  )
}
