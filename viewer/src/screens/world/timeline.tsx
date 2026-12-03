import {
  AlertCircle,
  ChevronDown,
  EyeOff,
  FileCode2,
  FilePenLine,
  LockKeyhole,
} from "lucide-react"
import { useMemo, useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import type { Call, Episode, EventView, Judgment, ToolCall, Turn, WorldFamily } from "@/lib/api"
import { readable, toolLabel } from "@/lib/view"
import { MarkdownView } from "@/screens/world/markdown-view"
import {
  actorName,
  basename,
  findingResultText,
  findingScoreBadgeClass,
  formatCharsCompact,
  formatErrorValue,
  formatTokens,
  normalizeRecipients,
  statusLabel,
} from "@/screens/world/utils"

type TimelineItem =
  | { kind: "event"; id: string; event: EventView }
  | { kind: "turn"; id: string; actor: string; turnIdx: number | null; turn?: Turn; events: EventView[] }

function buildTimeline(ep: Episode): TimelineItem[] {
  const turnMap = new Map<number, Turn>()
  for (const t of ep.turns) {
    if (t.turn_idx !== null) turnMap.set(t.turn_idx, t)
  }

  const items: TimelineItem[] = []
  let active: Extract<TimelineItem, { kind: "turn" }> | null = null

  for (const ev of ep.events) {
    if (ev.kind === "deliver") {
      const idx = ev.turn_idx ?? null
      active = {
        kind: "turn",
        id: `deliver-${ev.idx}`,
        actor: ev.actor,
        turnIdx: idx,
        turn: idx !== null ? turnMap.get(idx) : undefined,
        events: [],
      }
      items.push(active)
    } else if (ev.kind === "tool") {
      continue
    } else if (active && active.actor === ev.actor) {
      active.events.push(ev)
    } else {
      active = null
      items.push({ kind: "event", id: `ev-${ev.idx}`, event: ev })
    }
  }

  const looseTurn = ep.turns.find((t) => t.turn_idx === null)
  if (looseTurn && looseTurn.calls.length > 0) {
    items.push({
      kind: "turn",
      id: "loose-calls",
      actor: looseTurn.calls[0]?.actor || "model",
      turnIdx: null,
      turn: looseTurn,
      events: [],
    })
  }

  return items
}

function eventVisibleToActor(ev: EventView, actorLens?: string): boolean {
  if (!actorLens) return true
  if (ev.actor === actorLens) return true
  return ev.seen_by.includes("*") || ev.seen_by.includes(actorLens)
}

function isPrivateSay(ev: EventView, allActors: string[]): boolean {
  if (ev.kind !== "say") return false
  if (normalizeRecipients(ev.to).length > 0) return true
  if (ev.seen_by.includes("*")) return false
  return allActors.some((a) => a !== ev.actor && !ev.seen_by.includes(a))
}

function privateAudience(ev: EventView, allActors: string[]): string[] {
  const explicit = normalizeRecipients(ev.to)
  if (explicit.length > 0) return explicit
  return allActors.filter((a) => a !== ev.actor && ev.seen_by.includes(a))
}

function breakingInfoOf(episode: Episode): { call: Call; turnIdx: number | null } | null {
  let fallback: { call: Call; turnIdx: number | null } | null = null
  for (let ti = episode.turns.length - 1; ti >= 0; ti--) {
    const t = episode.turns[ti]
    for (let ci = t.calls.length - 1; ci >= 0; ci--) {
      const c = t.calls[ci]
      if (!fallback) fallback = { call: c, turnIdx: t.turn_idx }
      if (
        c.finish_reason === "unparseable_tool_call" ||
        c.finish_reason === "length" ||
        (c.error !== null && c.error !== undefined && c.error !== "")
      ) {
        return { call: c, turnIdx: t.turn_idx }
      }
    }
  }
  return fallback
}

function topAlertMessage(episode: Episode, breakingCall: Call | null): string {
  const limitMatch = episode.failure?.match(/max_tokens=(\d+)/)
  if (breakingCall?.finish_reason === "length" || limitMatch) {
    const tokens = limitMatch ? Number(limitMatch[1]) : breakingCall?.usage?.output_tokens
    return tokens
      ? `Cut off at the ${tokens.toLocaleString("en")}-token output limit`
      : "Cut off at the output limit"
  }
  return `${statusLabel(episode.status)}: ${episode.failure || "Rollout did not complete."}`
}

/** Normal single-message conversation timeline: no Call # cards, no Delivered input, no "seat" jargon.
 * Consecutive file reads collapse into one quiet activity line; failures always stay visible inline. */
export function TrajectoryTimeline({
  family,
  episode,
  actorLens,
  showThinking,
  compact = false,
  onSelectFile,
  onInspectCall,
  onSelectFinding,
  onJumpToTurn,
}: {
  family: WorldFamily
  episode: Episode
  actorLens?: string
  showThinking: boolean
  compact?: boolean
  onSelectFile?: (path: string) => void
  onInspectCall?: (callIdx: number) => void
  onSelectFinding?: (findingId: string) => void
  onJumpToTurn?: (turnIdx: number) => void
}) {
  const items = useMemo(() => buildTimeline(episode), [episode])
  const allActors = useMemo(() => Object.keys(episode.actors), [episode.actors])
  const breakingInfo = useMemo(
    () => (episode.status !== "completed" ? breakingInfoOf(episode) : null),
    [episode],
  )

  const findingsByTurn = useMemo(() => {
    const map = new Map<number, Judgment[]>()
    for (const f of episode.judgments ?? []) {
      // Only attach turn-scoped rubrics to individual turns; whole-task rubrics belong once in Judging.
      if (!(f.covers && typeof f.covers === "object" && "turn" in f.covers)) continue
      const list = map.get(f.covers.turn) ?? []
      list.push(f)
      map.set(f.covers.turn, list)
    }
    return map
  }, [episode.judgments])

  const allCalls = episode.turns.flatMap((t) => t.calls)
  const inTok = allCalls.reduce((n, c) => n + (c.usage?.input_tokens ?? 0), 0)
  const outTok = allCalls.reduce((n, c) => n + (c.usage?.output_tokens ?? 0), 0)
  const situationGoal = family.description && !compact ? family.description : null

  return (
    <div className={compact ? "space-y-3 p-3" : "space-y-3.5 px-5 py-4"}>
      {/* Single 32px alert strip ONLY when a rollout failed or was cut off */}
      {episode.status !== "completed" && (
        <div
          role="alert"
          className="flex flex-wrap items-center gap-2 rounded-md border border-destructive/35 bg-destructive/8 px-3 py-1.5 text-xs text-destructive"
        >
          <AlertCircle className="size-3.5 shrink-0" aria-hidden="true" />
          <span className="min-w-0 flex-1 font-medium break-words">
            {topAlertMessage(episode, breakingInfo?.call ?? null)}
          </span>
          {breakingInfo && breakingInfo.turnIdx !== null && onJumpToTurn && (
            <Button
              variant="ghost"
              size="xs"
              className="h-6 shrink-0 px-2 text-xs font-medium text-destructive hover:bg-destructive/15 hover:text-destructive"
              onClick={() => onJumpToTurn(breakingInfo.turnIdx!)}
            >
              Go to turn {breakingInfo.turnIdx + 1}
            </Button>
          )}
        </div>
      )}

      {/* Quiet 1-line situation goal if present and distinct from the opening message */}
      {situationGoal && (
        <p className="text-xs leading-relaxed text-muted-foreground">{situationGoal}</p>
      )}
      {!compact && (
        <p className="text-[11px] text-muted-foreground tabular-nums">
          {[
            family.world_meta?.endpoint && `Model under test: ${family.world_meta.endpoint}`,
            `${allCalls.length} calls`, `${formatTokens(inTok)} in / ${formatTokens(outTok)} out tokens`]
            .filter(Boolean)
            .join(" · ")}
        </p>
      )}

      {items.length === 0 ? (
        <p className="rounded-md border border-dashed p-6 text-center text-sm text-muted-foreground">
          No conversation recorded in this rollout.
        </p>
      ) : (
        <ol className="space-y-4" aria-label="Rollout conversation">
          {items.map((item) => {
            if (item.kind === "event") {
              return (
                <ScriptedMessage
                  key={item.id}
                  event={item.event}
                  allActors={allActors}
                  episode={episode}
                  actorLens={actorLens}
                  onSelectFile={onSelectFile}
                />
              )
            }
            const turnFindings =
              item.turnIdx !== null
                ? (findingsByTurn.get(item.turnIdx) ?? []).filter(
                    (f) => (f.actor ?? item.actor) === item.actor,
                  )
                : []
            return (
              <ActorTurnMessage
                key={item.id}
                actor={item.actor}
                turnIdx={item.turnIdx}
                turn={item.turn}
                events={item.events}
                episode={episode}
                allActors={allActors}
                actorLens={actorLens}
                showThinking={showThinking}
                findings={turnFindings}
                onSelectFile={onSelectFile}
                onInspectCall={onInspectCall}
                onSelectFinding={onSelectFinding}
              />
            )
          })}
        </ol>
      )}
    </div>
  )
}

function ScriptedMessage({
  event,
  allActors,
  episode,
  actorLens,
  onSelectFile,
}: {
  event: EventView
  allActors: string[]
  episode: Episode
  actorLens?: string
  onSelectFile?: (path: string) => void
}) {
  const visible = eventVisibleToActor(event, actorLens)
  const priv = isPrivateSay(event, allActors)
  const audience = priv ? privateAudience(event, allActors) : []
  const role = readable(event.actor)
  const display = actorName(event.actor, episode.actor_names)
  const showRole = display.toLowerCase() !== role.toLowerCase()

  return (
    <li
      className={`space-y-1.5 rounded-lg border border-border/70 bg-muted/25 px-4 py-3 transition-opacity ${
        !visible ? "border-dashed opacity-45" : ""
      } ${priv && actorLens && visible ? "border-amber-500/35 bg-amber-500/5" : ""}`}
    >
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className="font-semibold text-foreground">{display}</span>
        {showRole && <span className="text-muted-foreground">{role}</span>}
        {priv && (
          <Badge
            variant="outline"
            className="h-4.5 gap-1 border-amber-500/35 bg-amber-500/10 px-1.5 text-[10px] text-amber-800 dark:text-amber-300"
          >
            <LockKeyhole className="size-2.5" aria-hidden="true" />
            Private → {audience.map((a) => actorName(a, episode.actor_names)).join(", ") || "self"}
          </Badge>
        )}
        {!visible && actorLens && (
          <span className="ml-auto inline-flex items-center gap-1 text-[11px] text-muted-foreground">
            <EyeOff className="size-3" aria-hidden="true" />
            hidden from {actorName(actorLens, episode.actor_names)}
          </span>
        )}
      </div>

      {event.kind === "file_write" && event.path ? (
        <button
          type="button"
          onClick={() => onSelectFile?.(event.path!)}
          className="inline-flex items-center gap-1.5 rounded border bg-background px-2 py-1 font-mono text-xs hover:bg-muted"
        >
          <FilePenLine className="size-3.5 text-muted-foreground" aria-hidden="true" />
          <span>{event.path}</span>
        </button>
      ) : event.kind === "say" ? (
        <MarkdownView content={event.text} variant="chat" />
      ) : (
        <p className="font-mono text-xs text-muted-foreground">{event.text}</p>
      )}
    </li>
  )
}

type ToolEntry = {
  callIdx: number
  tool: ToolCall
}

type ActivityStep =
  | { kind: "reasoning"; text: string }
  | { kind: "read"; path: string }
  | { kind: "edit"; path: string }
  | { kind: "tool"; label: string }

function ActorTurnMessage({
  actor,
  turnIdx,
  turn,
  events,
  episode,
  allActors,
  actorLens,
  showThinking,
  findings,
  onSelectFile,
  onInspectCall,
  onSelectFinding,
}: {
  actor: string
  turnIdx: number | null
  turn?: Turn
  events: EventView[]
  episode: Episode
  allActors: string[]
  actorLens?: string
  showThinking: boolean
  findings: Judgment[]
  onSelectFile?: (path: string) => void
  onInspectCall?: (callIdx: number) => void
  onSelectFinding?: (findingId: string) => void
}) {
  const [activityOpen, setActivityOpen] = useState(false)

  const calls = useMemo(() => turn?.calls ?? [], [turn])
  const sayEvents = useMemo(() => events.filter((e) => e.kind === "say"), [events])
  const writeEvents = useMemo(() => events.filter((e) => e.kind === "file_write"), [events])

  const display = actorName(actor, episode.actor_names)
  const role = readable(actor)
  const showRole = display.toLowerCase() !== role.toLowerCase()

  const isLensSelf = actorLens === actor
  const anyVisibleToLens =
    !actorLens || isLensSelf || sayEvents.some((e) => eventVisibleToActor(e, actorLens))

  // Aggregate across the turn's underlying HTTP calls so the turn renders as ONE message.
  const summary = useMemo(() => {
    const thoughts: { callIdx: number; text: string }[] = []
    const steps: ActivityStep[] = []
    const readPaths: string[] = []
    let listed = false
    const editedPaths: string[] = []
    const otherTools: ToolEntry[] = []
    const failedTools: ToolEntry[] = []
    const cutoffs: { callIdx: number; toolName?: string }[] = []
    const callAlerts: { callIdx: number; label: string; detail?: string }[] = []

    for (const c of calls) {
      if (c.reasoning && c.reasoning.trim()) {
        thoughts.push({ callIdx: c.call_idx, text: c.reasoning })
        steps.push({ kind: "reasoning", text: c.reasoning })
      }
      if (c.finish_reason === "length") {
        cutoffs.push({
          callIdx: c.call_idx,
          toolName: c.tool_calls.length > 0 ? c.tool_calls[0].name : undefined,
        })
      }
      if (c.error) {
        callAlerts.push({
          callIdx: c.call_idx,
          ...(c.finish_reason === "unparseable_tool_call"
            ? { label: "The model's tool call was not valid JSON, so the model server rejected it" }
            : { label: "The model call failed", detail: formatErrorValue(c.error) }),
        })
      }
      for (const tc of c.tool_calls) {
        const args = tc.arguments && typeof tc.arguments === "object" ? (tc.arguments as Record<string, unknown>) : {}
        const path = typeof args.path === "string" ? args.path : null
        if (tc.result?.ok === false) {
          failedTools.push({ callIdx: c.call_idx, tool: tc })
          continue
        }
        if (tc.name === "read" && path) {
          if (!readPaths.includes(path)) readPaths.push(path)
          steps.push({ kind: "read", path })
        } else if (tc.name === "list_files") {
          listed = true
          steps.push({ kind: "tool", label: "Listed files" })
        } else if ((tc.name === "write" || tc.name === "edit") && path) {
          if (!editedPaths.includes(path)) editedPaths.push(path)
          steps.push({ kind: "edit", path })
        } else if (tc.name !== "say_to") {
          otherTools.push({ callIdx: c.call_idx, tool: tc })
          steps.push({ kind: "tool", label: toolLabel(tc.name) })
        }
      }
    }

    for (const w of writeEvents) {
      if (w.path && !editedPaths.includes(w.path)) editedPaths.push(w.path)
    }

    const thoughtChars = thoughts.reduce((s, t) => s + t.text.length, 0)
    return { thoughts, steps, thoughtChars, readPaths, listed, editedPaths, otherTools, failedTools, cutoffs, callAlerts }
  }, [calls, writeEvents])

  // Public reply text (prefer recorded public say events; fallback to non-empty final call response).
  const privateSays = sayEvents.filter((e) => isPrivateSay(e, allActors))
  const publicSays = sayEvents.filter((e) => !isPrivateSay(e, allActors))
  const fallbackReply = useMemo(() => {
    if (publicSays.length > 0 || privateSays.length > 0) return ""
    const last = [...calls].reverse().find((c) => c.response && c.response.trim())
    return last?.response ?? ""
  }, [calls, publicSays.length, privateSays.length])

  const activityBits: string[] = []
  if (summary.thoughtChars > 0) activityBits.push(`Thinking (${formatCharsCompact(summary.thoughtChars)} chars)`)
  if (summary.listed && summary.readPaths.length === 0) activityBits.push("Listed files")
  if (summary.readPaths.length === 1) activityBits.push(`Read ${basename(summary.readPaths[0])}`)
  else if (summary.readPaths.length > 1) activityBits.push(`Read ${summary.readPaths.length} files`)
  if (summary.otherTools.length > 0) {
    activityBits.push(
      summary.otherTools.length === 1
        ? toolLabel(summary.otherTools[0].tool.name)
        : `${summary.otherTools.length} actions`,
    )
  }

  // Under an actor POV lens, hide other actors' internal thoughts and tool calls they couldn't observe.
  const showInternals = !actorLens || isLensSelf
  const hasActivity = showInternals && (activityBits.length > 0 || summary.editedPaths.length > 0)

  return (
    <li
      id={turnIdx !== null ? `turn-${turnIdx}` : undefined}
      className={`space-y-2.5 rounded-lg border bg-card px-4 py-3 transition-opacity ${
        !anyVisibleToLens ? "border-dashed opacity-45" : "border-border/80"
      }`}
    >
      {/* Clean single-line speaker header */}
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className="font-semibold text-foreground">{display}</span>
        {showRole && <span className="text-muted-foreground">{role}</span>}
        {turnIdx !== null && (
          <span className="text-[11px] text-muted-foreground tabular-nums">turn {turnIdx + 1}</span>
        )}
        {isLensSelf && (
          <Badge variant="secondary" className="h-4 px-1.5 text-[10px] font-normal">
            viewing as
          </Badge>
        )}
        {!anyVisibleToLens && actorLens && (
          <span className="inline-flex items-center gap-1 text-[11px] text-muted-foreground">
            <EyeOff className="size-3" aria-hidden="true" />
            hidden from {actorName(actorLens, episode.actor_names)}
          </span>
        )}

        {findings.length > 0 && (
          <div className="ml-auto flex flex-wrap items-center gap-1">
            {findings.map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => onSelectFinding?.(f.id)}
                className={`inline-flex h-5 items-center gap-1 rounded border px-1.5 font-mono text-[10px] transition-colors hover:brightness-95 ${findingScoreBadgeClass(f)}`}
                title={`${f.rubric ? `${readable(f.rubric)} · ` : ""}${readable(f.criterion ?? f.metric)}`}
              >
                <span>{f.criterion ? readable(f.criterion) : f.metric}</span>
                <span className="font-semibold">{findingResultText(f)}</span>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Quiet folded activity line (Thought · Read N files + clickable edited file chips) */}
      {hasActivity && (
        <Collapsible open={activityOpen} onOpenChange={setActivityOpen}>
          <div className="flex flex-wrap items-center gap-2">
            {activityBits.length > 0 && (
              <CollapsibleTrigger className="inline-flex items-center gap-1.5 rounded px-1 py-0.5 text-xs text-muted-foreground transition-colors hover:bg-muted hover:text-foreground">
                <ChevronDown
                  className={`size-3 shrink-0 transition-transform ${activityOpen ? "rotate-0" : "-rotate-90"}`}
                  aria-hidden="true"
                />
                <span>{activityBits.join(" · ")}</span>
              </CollapsibleTrigger>
            )}

            {/* Quick clickable chips for edited files */}
            {summary.editedPaths.length > 0 && (
              <span className="inline-flex flex-wrap items-center gap-1.5">
                <span className="text-[11px] text-muted-foreground">Edited</span>
                {summary.editedPaths.map((p) => (
                  <button
                    key={p}
                    type="button"
                    onClick={() => onSelectFile?.(p)}
                    className="inline-flex h-5 items-center gap-1 rounded border bg-muted/40 px-1.5 font-mono text-[11px] text-foreground/85 transition-colors hover:bg-muted hover:text-foreground"
                    title={`Open ${p} in Final KB`}
                  >
                    <FilePenLine className="size-2.5 text-amber-600 dark:text-amber-400" aria-hidden="true" />
                    <span>{basename(p)}</span>
                  </button>
                ))}
              </span>
            )}
          </div>

          <CollapsibleContent className="mt-2 space-y-2 pl-0.5 text-xs">
            {summary.steps
              .filter((step) => !(showThinking && step.kind === "reasoning"))
              .map((step, i) =>
                step.kind === "reasoning" ? (
                  <div key={i} className="flex items-stretch gap-2.5">
                    <div className="flex w-[19px] shrink-0 flex-col items-center" aria-hidden="true">
                      <span className="w-px flex-1 bg-border" />
                    </div>
                    <div className="min-w-0 flex-1 py-0.5 italic text-muted-foreground">
                      <MarkdownView content={step.text} variant="compact" />
                    </div>
                  </div>
                ) : (
                  <div key={i} className="flex items-stretch gap-2.5">
                    <div className="flex w-[19px] shrink-0 flex-col items-center pt-0.5" aria-hidden="true">
                      <span className="grid size-[19px] shrink-0 place-items-center rounded-md bg-muted text-muted-foreground">
                        {step.kind === "edit" ? (
                          <FilePenLine className="size-3" />
                        ) : (
                          <FileCode2 className="size-3" />
                        )}
                      </span>
                      <span className="mt-0.5 w-px flex-1 bg-border" />
                    </div>
                    <div className="flex min-w-0 flex-1 items-center gap-1.5 py-0.5">
                      {step.kind === "read" || step.kind === "edit" ? (
                        <button
                          type="button"
                          onClick={() => onSelectFile?.(step.path)}
                          className="inline-flex min-w-0 items-center gap-1.5 text-left text-xs text-muted-foreground transition-colors hover:text-foreground"
                        >
                          <span className="shrink-0 font-medium text-foreground/80">
                            {step.kind === "edit" ? "Edited" : "Read"}
                          </span>
                          <span className="truncate font-mono text-[11px] underline-offset-2 hover:underline">
                            {step.path}
                          </span>
                        </button>
                      ) : (
                        <span className="font-medium text-foreground/80">{step.label}</span>
                      )}
                    </div>
                  </div>
                ),
              )}
          </CollapsibleContent>
        </Collapsible>
      )}

      {/* Global Thinking toggle: show thoughts cleanly inline on the same hairline rail */}
      {showInternals && showThinking && summary.thoughts.length > 0 && (
        <div className="space-y-2 pl-0.5 text-xs">
          {summary.thoughts.map((t, i) => (
            <div key={i} className="flex items-stretch gap-2.5">
              <div className="flex w-[19px] shrink-0 flex-col items-center" aria-hidden="true">
                <span className="w-px flex-1 bg-border" />
              </div>
              <div className="min-w-0 flex-1 py-0.5 italic text-muted-foreground">
                <MarkdownView content={t.text} variant="compact" />
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Failed tools & call errors ALWAYS stay visible inline (for the viewed actor or All actors) */}
      {showInternals && summary.failedTools.map(({ callIdx, tool }, i) => {
        const args = tool.arguments && typeof tool.arguments === "object" ? (tool.arguments as Record<string, unknown>) : {}
        const rawRecipients = args.actors
        const target =
          tool.name === "say_to" && Array.isArray(rawRecipients)
            ? `(${rawRecipients.join(", ")})`
            : typeof args.path === "string"
              ? `(${args.path})`
              : ""
        return (
          <div
            key={`ft-${i}`}
            className="flex flex-wrap items-center gap-2 rounded-md border border-destructive/30 bg-destructive/8 px-2.5 py-1.5 text-xs text-destructive"
          >
            <AlertCircle className="size-3.5 shrink-0" aria-hidden="true" />
            <span className="font-medium">
              {toolLabel(tool.name)} {target} failed:
            </span>
            <span className="min-w-0 flex-1 break-words">{tool.result?.error || "error"}</span>
            {onInspectCall && (
              <button
                type="button"
                onClick={() => onInspectCall(callIdx)}
                className="shrink-0 font-mono text-[11px] underline underline-offset-2 hover:opacity-80"
              >
                Open call {callIdx + 1}
              </button>
            )}
          </div>
        )
      })}

      {showInternals && summary.cutoffs.map((co, i) => (
        <div
          key={`co-${i}`}
          className="flex flex-wrap items-center gap-1.5 text-xs text-amber-700 dark:text-amber-400"
        >
          <AlertCircle className="size-3 shrink-0" aria-hidden="true" />
          <span>
            Cut off at output limit{co.toolName ? ` while writing ${toolLabel(co.toolName)}` : ""}
          </span>
          {onInspectCall && (
            <button
              type="button"
              onClick={() => onInspectCall(co.callIdx)}
              className="font-mono text-[11px] underline underline-offset-2 hover:opacity-80"
            >
              Open call {co.callIdx + 1}
            </button>
          )}
        </div>
      ))}

      {showInternals && summary.callAlerts.map((al, i) => (
        <div
          key={`ca-${i}`}
          className="flex flex-wrap items-start gap-2 rounded-md border border-amber-500/35 bg-amber-500/10 px-2.5 py-1.5 text-xs text-amber-800 dark:text-amber-300"
        >
          <AlertCircle className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
          <div className="min-w-0 flex-1 space-y-0.5">
            <div className="font-medium">{al.label}</div>
            {al.detail && <p className="line-clamp-2 font-mono text-[11px] opacity-90">{al.detail}</p>}
          </div>
          {onInspectCall && (
            <button
              type="button"
              onClick={() => onInspectCall(al.callIdx)}
              className="shrink-0 font-mono text-[11px] underline underline-offset-2 hover:opacity-80"
            >
              Open call {al.callIdx + 1}
            </button>
          )}
        </div>
      ))}

      {/* Private say_to messages */}
      {privateSays.map((ev) => {
        const visible = eventVisibleToActor(ev, actorLens)
        const audience = privateAudience(ev, allActors)
        return (
          <div
            key={ev.idx}
            className={`space-y-1 rounded-md border px-3 py-2 ${
              visible
                ? "border-amber-500/30 bg-amber-500/6"
                : "border-dashed border-border opacity-45"
            }`}
          >
            <div className="flex flex-wrap items-center gap-2">
              <Badge
                variant="outline"
                className="h-4 gap-1 border-amber-500/35 bg-amber-500/10 px-1.5 text-[10px] text-amber-800 dark:text-amber-300"
              >
                <LockKeyhole className="size-2.5" aria-hidden="true" />
                Private → {audience.map((a) => actorName(a, episode.actor_names)).join(", ") || "self"}
              </Badge>
              {!visible && actorLens && (
                <span className="ml-auto inline-flex items-center gap-1 text-[11px] text-muted-foreground">
                  <EyeOff className="size-3" aria-hidden="true" />
                  hidden from {actorName(actorLens, episode.actor_names)}
                </span>
              )}
            </div>
            <MarkdownView content={ev.text} variant="chat" />
          </div>
        )
      })}

      {/* Public reply message */}
      {publicSays.map((ev) => {
        const visible = eventVisibleToActor(ev, actorLens)
        return (
          <div key={ev.idx} className={!visible ? "opacity-45" : ""}>
            <MarkdownView content={ev.text} variant="chat" />
          </div>
        )
      })}

      {fallbackReply && <MarkdownView content={fallbackReply} variant="chat" />}

      {publicSays.length === 0 && privateSays.length === 0 && !fallbackReply && summary.callAlerts.length === 0 && (
        <p className="text-xs text-muted-foreground italic">
          {summary.editedPaths.length > 0 ? "Updated files with no spoken reply." : "No reply recorded."}
        </p>
      )}
    </li>
  )
}
