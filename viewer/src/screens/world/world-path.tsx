// Where you are in a world, as a path: state ▾ › situation ▾ › that situation's rollouts.
// The row stays the same length however far the world advances; the overview is the map.
import { ChevronDown, WandSparkles } from "lucide-react"

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { World } from "@/lib/api"
import type {
  ActiveSelection,
  TimelineRolloutItem,
  TimelineSituationEntry,
  TimelineStateSection,
  WorldTimelineModel,
} from "@/screens/world/timeline-model"
import { situationShortName, situationTarget, taskKindShort } from "@/screens/world/utils"

/** A state's short mark: its place in the world, 0 for the initial state. */
function StateMark({ section }: { section: TimelineStateSection }) {
  return (
    <span className="inline-flex items-center gap-1 font-semibold tabular-nums">
      <span aria-hidden="true" className="size-2.5 rounded-full border-2 border-current" />
      {section.stateIndex}
    </span>
  )
}

const segment =
  "inline-flex h-7 shrink-0 items-center gap-1 rounded-md px-1.5 text-xs whitespace-nowrap hover:bg-muted data-[state=open]:bg-muted"

export function WorldPath({
  world,
  model,
  selection,
  onSelectRollout,
  onSelectState,
  open,
}: {
  world: World
  model: WorldTimelineModel
  selection: ActiveSelection
  onSelectRollout: (epId: string) => void
  /** a state, optionally with an item open in its Placed here pane */
  onSelectState: (stateId: string, open?: string) => void
  /** what the state's Placed here pane has open (`?open=`) */
  open?: string
}) {
  let section: TimelineStateSection | undefined
  let entry: TimelineSituationEntry | undefined
  let current: TimelineRolloutItem | undefined
  for (const sec of model.sections) {
    if (selection.kind === "state" && sec.state.ep_id === selection.stateId) section = sec
    for (const sit of sec.situations) {
      const hit = selection.kind === "rollout" ? sit.rollouts.find((r) => r.rollout.ep_id === selection.epId) : undefined
      if (hit) [section, entry, current] = [sec, sit, hit]
    }
  }
  // A Task Maker run sits on a state but under no situation.
  const run =
    selection.kind === "rollout" && !current
      ? model.sections.find((s) => s.state.proposals.some((p) => p.ep_id === selection.epId))
      : undefined
  if (run) section = run
  // On a state, the situation or run open in Placed here is where you are.
  if (selection.kind === "state" && section && open) entry = section.situations.find((s) => s.situation.name === open)
  const openRunHere = selection.kind === "state" && section?.state.proposals.some((p) => p.ep_id === open)
  const runId = run && selection.kind === "rollout" ? selection.epId : openRunHere ? open : undefined
  const runState = run ?? (openRunHere ? section : undefined)
  const nextState = current?.makesStateId ? model.sections.find((s) => s.state.ep_id === current.makesStateId) : undefined

  return (
    <nav aria-label="Where you are in the world" className="flex min-w-0 flex-wrap items-center gap-0.5">
      <DropdownMenu>
        <Tooltip>
          <TooltipTrigger asChild>
            <DropdownMenuTrigger className={segment} aria-label={section ? `State: ${section.label}` : "Choose a state"}>
              {section ? <StateMark section={section} /> : <span className="text-muted-foreground">State</span>}
              <ChevronDown className="size-3 text-muted-foreground" aria-hidden="true" />
            </DropdownMenuTrigger>
          </TooltipTrigger>
          {section && <TooltipContent>{section.label}</TooltipContent>}
        </Tooltip>
        <DropdownMenuContent align="start" className="max-h-96 w-72 overflow-y-auto">
          {model.sections.map((sec) => (
            <DropdownMenuItem
              key={sec.state.ep_id}
              onClick={() => onSelectState(sec.state.ep_id)}
              className="gap-2 text-xs"
              style={{ paddingLeft: `${0.5 + sec.state.depth * 0.75}rem` }}
            >
              <StateMark section={sec} />
              <span className={sec === section ? "font-semibold" : ""}>{sec.label}</span>
              <span className="ml-auto text-muted-foreground tabular-nums">{sec.situations.length}</span>
            </DropdownMenuItem>
          ))}
        </DropdownMenuContent>
      </DropdownMenu>

      {runState && runId && (
        <>
          <span aria-hidden="true" className="text-muted-foreground">
            ›
          </span>
          {selection.kind === "rollout" ? (
            <>
              <Tooltip>
                <TooltipTrigger asChild>
                  <button
                    type="button"
                    className={`${segment} text-muted-foreground hover:text-foreground`}
                    onClick={() => onSelectState(runState.state.ep_id, runId)}
                  >
                    <WandSparkles className="size-3.5" aria-hidden="true" />
                    Task Maker run
                  </button>
                </TooltipTrigger>
                <TooltipContent>Back to run summary in Placed here</TooltipContent>
              </Tooltip>
              <span aria-hidden="true" className="text-muted-foreground">
                ›
              </span>
              <span className="inline-flex h-7 shrink-0 items-center px-1.5 text-xs font-semibold whitespace-nowrap">
                Full trace
              </span>
            </>
          ) : (
            <span className="inline-flex h-7 shrink-0 items-center gap-1 px-1.5 text-xs font-semibold whitespace-nowrap">
              <WandSparkles className="size-3.5" aria-hidden="true" />
              Task Maker run
            </span>
          )}
        </>
      )}

      {!runState && section && section.situations.length > 0 && (
        <>
          <span aria-hidden="true" className="text-muted-foreground">
            ›
          </span>
          <DropdownMenu>
            <DropdownMenuTrigger className={segment} aria-label={entry ? `Situation: ${entry.label}` : "Choose a situation"}>
              {entry ? (
                <span className="font-semibold">{situationShortName(entry.situation, world)}</span>
              ) : (
                <span className="text-muted-foreground">Situation</span>
              )}
              <ChevronDown className="size-3 text-muted-foreground" aria-hidden="true" />
            </DropdownMenuTrigger>
            <DropdownMenuContent align="start" className="max-h-96 w-80 overflow-y-auto">
              {section.situations.map((sit) => {
                const first = sit.rollouts[0]?.rollout.ep_id
                const flagged = sit.rollouts.filter((r) => r.flagged).length
                return (
                  <DropdownMenuItem
                    key={sit.situation.name}
                    onClick={() => (first ? onSelectRollout(first) : onSelectState(section.state.ep_id, sit.situation.name))}
                    className="items-start gap-2 text-xs"
                  >
                    <span className="w-6 shrink-0 font-semibold">{situationShortName(sit.situation, world)}</span>
                    <span className="min-w-0 flex-1">
                      <span className="block">
                        {taskKindShort(sit.situation.kind)}
                        {situationTarget(sit.situation) && ` → ${situationTarget(sit.situation)}`}
                      </span>
                      {sit.situation.request && (
                        <span className="block truncate text-muted-foreground">{sit.situation.request}</span>
                      )}
                    </span>
                    <span className="shrink-0 text-muted-foreground tabular-nums">
                      {first ? sit.rollouts.length : "not run"}
                      {flagged > 0 && <span className="ml-1 font-bold text-destructive">!{flagged}</span>}
                    </span>
                  </DropdownMenuItem>
                )
              })}
            </DropdownMenuContent>
          </DropdownMenu>
        </>
      )}

      {entry && entry.rollouts.length > 0 && (
        <div className="ml-1 flex shrink-0 items-center gap-1">
          {entry.rollouts.map((r) => {
            const active = r === current
            const tip = [`Rollout ${r.index}`, r.modelLabel, r.problems.join(", ") || null].filter(Boolean).join(" · ")
            return (
              <Tooltip key={r.rollout.ep_id}>
                <TooltipTrigger asChild>
                  <button
                    type="button"
                    aria-current={active ? "page" : undefined}
                    aria-label={tip}
                    onClick={() => onSelectRollout(r.rollout.ep_id)}
                    className={`inline-flex items-center justify-center rounded-full font-mono leading-none transition-colors ${
                      active
                        ? `size-5 bg-foreground text-[10px] font-bold text-background ${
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
          })}
        </div>
      )}

      {nextState && (
        <Tooltip>
          <TooltipTrigger asChild>
            <button
              type="button"
              onClick={() => onSelectState(nextState.state.ep_id)}
              className={`${segment} ml-1 text-muted-foreground hover:text-foreground`}
              aria-label={`Next state: ${nextState.label}`}
            >
              → <StateMark section={nextState} />
            </button>
          </TooltipTrigger>
          <TooltipContent>Its end became {nextState.label}</TooltipContent>
        </Tooltip>
      )}
    </nav>
  )
}
