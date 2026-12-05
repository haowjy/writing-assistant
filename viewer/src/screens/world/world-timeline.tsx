// The world as it grew: each state down a line, each situation on it summarized in one row
// that opens to a row per rollout with its scores.
import { ChevronDown, Columns2, FileText, FolderOpen } from "lucide-react"
import { Fragment } from "react"

import { Button } from "@/components/ui/button"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import type { World, WorldRollout, WorldSituation } from "@/lib/api"
import {
  CapabilityScoreCell,
  collectCapabilities,
  groupAverage,
  RolloutScore,
  RubricHeader,
  summarizeGroupCapability,
} from "@/screens/world/capability-scores"
import { TaskTypePill } from "@/screens/world/task-type-pill"
import {
  rolloutHasJudgeError,
  situationBrief,
  situationName,
  statesInOrder,
  stateLabel,
  statusDotClass,
  statusLabel,
} from "@/screens/world/utils"

export type StatusFilter = "all" | "cutoff" | "judge_err"

export function matchesFilter(r: WorldRollout, filter: StatusFilter): boolean {
  if (filter === "all") return true
  if (filter === "cutoff") return r.status !== "completed"
  if (filter === "judge_err") return rolloutHasJudgeError(r)
  return true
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

/** The world as it grew: each state down a line, each situation on it summarized in one row
 *  that opens to a row per rollout under its model. The build is the initial state's situation. */
export function WorldTimeline({ world, gate, filter, open, onToggle, onOpenRollout, onCompare, openWorkspace, onOpenWorkspace, onOpenRubric }: {
  world: World
  open: Set<string>
  onToggle: (situation: string) => void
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
            <div className="mb-2 flex flex-wrap items-center gap-x-3 gap-y-1 px-2 py-1.5">
              <h2 className="text-base font-semibold text-foreground">{stateLabel(st, world)}</h2>
              <Button variant={openWorkspace === st.ep_id ? "secondary" : "outline"} size="sm" className="h-8 gap-1.5 px-3 tabular-nums"
                disabled={st.files_count === 0} aria-pressed={openWorkspace === st.ep_id}
                onClick={() => onOpenWorkspace(st.ep_id)}>
                <FolderOpen className="size-4" aria-hidden="true" />
                {st.files_count === 0 ? "Workspace empty" : <>Workspace <span className="text-muted-foreground">{st.files_count} {st.files_count === 1 ? "file" : "files"}</span></>}
              </Button>
              <span className="text-xs text-muted-foreground">
                {st.kind === "root" && !sits.some((x) => x.kind === "build_world") ? "written by hand · " : ""}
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
  const brief = situationBrief(sit)
  const rollouts = sit.groups.flatMap((g) => g.rollouts)
  const cutoff = rollouts.filter((r) => r.status !== "completed").length
  const judgeErrors = rollouts.filter(rolloutHasJudgeError).length
  const caps = collectCapabilities([sit])
  return (
    <li>
      <div className={`flex min-w-0 items-center gap-2 pr-3 hover:bg-muted/50 ${filter !== "all" && !rollouts.some((r) => matchesFilter(r, filter)) ? "opacity-45" : ""}`}>
        <button type="button" aria-expanded={open} onClick={onToggle}
          className="flex min-w-0 flex-1 flex-wrap items-center gap-x-3 gap-y-1 py-3 pl-3 text-left focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring">
        <span className="flex items-center gap-2">
          <ChevronDown className={`size-3.5 shrink-0 text-muted-foreground transition-transform ${open ? "" : "-rotate-90"}`} aria-hidden="true" />
          <span className="text-sm font-medium text-foreground">{situationName(sit, world)}</span>
        </span>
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
        </button>
        <TaskTypePill situation={sit} />
      </div>
      {open && (
        <div className="space-y-2 border-t bg-muted/20 pb-2">
          {(brief || sit.extra_files.length > 0) && (
            <div className="flex items-start gap-2 px-4 pt-2.5">
              {brief && <p className="max-w-[100ch] text-sm text-muted-foreground">{brief}</p>}
              {sit.extra_files.length > 0 && (
                <Button variant="ghost" size="xs" className="h-5 shrink-0 gap-1 px-1.5 font-mono text-xs text-muted-foreground"
                  onClick={() => onOpenStartKb(sit.name)} title={`Extra files on top of this state: ${sit.extra_files.join(", ")}`}>
                  <FileText className="size-3" aria-hidden="true" />Starting workspace +{sit.extra_files.length} {sit.extra_files.length === 1 ? "file" : "files"}
                </Button>
              )}
            </div>
          )}
          {sit.groups.length > 0 && (
            <Table className="tabular-nums">
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead className="h-8 w-full max-w-0 pl-4 text-xs">Model and its rollouts</TableHead>
                  {caps.map((cap) => (
                    <TableHead key={cap.id} className="h-8 w-24 text-right text-xs whitespace-nowrap">
                      <RubricHeader cap={cap} doc={world.rubric_docs?.[cap.rubric]} onOpen={() => onOpenRubric(cap.rubric)} />
                    </TableHead>
                  ))}
                  <TableHead className="h-8 pr-4"><span className="sr-only">Compare</span></TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {sit.groups.map((group) => (
                  <Fragment key={`${group.group}:${group.endpoint ?? ""}`}>
                    <TableRow className="hover:bg-transparent">
                      <TableCell className="max-w-0 truncate pl-4 font-mono text-sm font-medium text-foreground">
                        {group.endpoint ?? "Unknown model"}
                        {caps.length > 0 && group.rollouts.length > 1 && (
                          <span className="ml-2 font-sans text-xs font-normal text-muted-foreground">average of {group.rollouts.length}</span>
                        )}
                      </TableCell>
                      {caps.map((cap) => (
                        <TableCell key={cap.id} className="text-right">
                          <CapabilityScoreCell cell={summarizeGroupCapability(group, cap.id, sit.actor_names)} />
                        </TableCell>
                      ))}
                      <TableCell className="pr-4 text-right">
                        {(() => {
                          // with another model, compare across models; else two of this model's rollouts
                          const other = sit.groups.find((g) => g !== group && g.rollouts.length > 0)
                          const pair = other ? [group.rollouts[0], other.rollouts[0]] : group.rollouts.slice(0, 2)
                          if (pair.length < 2 || !pair[0]) return null
                          return (
                            <Button variant="outline" size="xs" className="h-6 gap-1 px-2 text-xs"
                              title={other ? `Compare #0 with ${other.endpoint} #0` : "Compare #0 with #1"}
                              onClick={() => onCompare(pair[0].ep_id, pair[1].ep_id)}>
                              <Columns2 className="size-3" aria-hidden="true" />Compare
                            </Button>
                          )
                        })()}
                      </TableCell>
                    </TableRow>
                    {group.rollouts.map((r, idx) => (
                      <TableRow key={r.ep_id} onClick={() => onOpenRollout(r.ep_id)}
                        className={`cursor-pointer border-0 ${filter !== "all" && !matchesFilter(r, filter) ? "opacity-40" : ""}`}>
                        <TableCell className="max-w-0 py-1.5 pl-8">
                          <button type="button" className="flex w-full min-w-0 items-center gap-2 text-left text-sm hover:underline focus-visible:outline-2 focus-visible:outline-ring"
                            onClick={(e) => { e.stopPropagation(); onOpenRollout(r.ep_id) }}>
                            <span className={`size-1.5 shrink-0 rounded-full ${statusDotClass(r.status)}`} aria-hidden="true" />
                            <span className="font-mono font-medium text-foreground">#{idx}</span>
                            <span className="truncate text-xs text-muted-foreground">{rolloutFacts(r).join(" · ")}</span>
                          </button>
                        </TableCell>
                        {caps.map((cap) => (
                          <TableCell key={cap.id} className="py-1.5 text-right"><RolloutScore r={r} capId={cap.id} /></TableCell>
                        ))}
                        <TableCell className="py-1.5 pr-4" />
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

