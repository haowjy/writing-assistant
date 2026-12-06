import {
  AlertCircle,
  EyeOff,
  FilePenLine,
  LockKeyhole,
} from "lucide-react"
import { Fragment, useMemo, type ReactNode } from "react"

import { ThinkingTrace } from "@/components/thinking-trace"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import type { Call, Episode, EventView, Judgment, ProposeDraft, ToolCall, Turn, WorldFamily } from "@/lib/api"
import { readable, toolLabel } from "@/lib/view"
import { MarkdownView } from "@/screens/world/markdown-view"
import {
  actorName,
  findingResultText,
  findingScoreBadgeClass,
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

  // A Task Maker run: which draft each turn wrote, and what became of it.
  const draftsByTurn = useMemo(
    () => new Map((family.propose?.slots ?? []).flatMap((slot) => slot.attempts.map((a) => [a.turn_idx, a] as const))),
    [family.propose],
  )

  const allCalls = episode.turns.flatMap((t) => t.calls)
  const inTok = allCalls.reduce((n, c) => n + (c.usage?.input_tokens ?? 0), 0)
  const outTok = allCalls.reduce((n, c) => n + (c.usage?.output_tokens ?? 0), 0)
  const situationGoal = family.description && !compact ? family.description : null

  return (
    <div className={`w-full max-w-[104ch] ${compact ? "space-y-3 p-3" : "space-y-3.5 px-6 py-4"}`}>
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
        <p className="text-sm leading-relaxed text-muted-foreground">{situationGoal}</p>
      )}
      {!compact && (
        <p className="text-xs text-muted-foreground tabular-nums">
          {[
            family.world_meta?.endpoint &&
              `${family.propose ? "Model" : "Model under test"}: ${family.world_meta.endpoint}`,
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
        <ol className="divide-y divide-border/70" aria-label="Rollout conversation">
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
            const draft = item.turnIdx !== null ? draftsByTurn.get(item.turnIdx) : undefined
            const brief = family.propose ? item.turn?.message?.trim() : undefined
            return (
              <Fragment key={item.id}>
              {brief && (
                <li className="space-y-1.5 py-4">
                  <p className="text-sm font-semibold text-foreground">Brief</p>
                  <p className="text-sm leading-relaxed whitespace-pre-wrap text-muted-foreground">{brief}</p>
                </li>
              )}
              <ActorTurnMessage
                footer={draft && <DraftVerdict draft={draft} />}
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
              </Fragment>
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
      className={`space-y-1.5 py-4 transition-opacity ${!visible ? "opacity-45" : ""} ${
        priv && actorLens && visible ? "-mx-3 rounded-md bg-amber-500/5 px-3" : ""
      }`}
    >
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <span className="font-semibold text-foreground">{display}</span>
        {showRole && <span className="text-muted-foreground">{role}</span>}
        {priv && (
          <Badge
            variant="outline"
            className="h-4.5 gap-1 border-amber-500/35 bg-amber-500/10 px-1.5 text-xs text-amber-800 dark:text-amber-300"
          >
            <LockKeyhole className="size-2.5" aria-hidden="true" />
            Private → {audience.map((a) => actorName(a, episode.actor_names)).join(", ") || "self"}
          </Badge>
        )}
        {!visible && actorLens && (
          <span className="ml-auto inline-flex items-center gap-1 text-xs text-muted-foreground">
            <EyeOff className="size-3" aria-hidden="true" />
            hidden from {actorName(actorLens, episode.actor_names)}
          </span>
        )}
      </div>

      {event.kind === "file_write" && event.path ? (
        <button
          type="button"
          onClick={() => onSelectFile?.(event.path!)}
          className="inline-flex items-center gap-1.5 rounded border bg-background px-2 py-1 font-mono text-sm hover:bg-muted"
        >
          <FilePenLine className="size-3.5 text-muted-foreground" aria-hidden="true" />
          <span>{event.path}</span>
        </button>
      ) : event.kind === "say" ? (
        <MarkdownView content={event.text} variant="chat" />
      ) : (
        <p className="font-mono text-sm leading-relaxed text-muted-foreground">{event.text}</p>
      )}
    </li>
  )
}

type ToolEntry = {
  callIdx: number
  tool: ToolCall
}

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
  footer,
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
  footer?: ReactNode
  onSelectFile?: (path: string) => void
  onInspectCall?: (callIdx: number) => void
  onSelectFinding?: (findingId: string) => void
}) {
  const calls = useMemo(() => turn?.calls ?? [], [turn])
  const sayEvents = useMemo(() => events.filter((e) => e.kind === "say"), [events])
  const writeEvents = useMemo(() => events.filter((e) => e.kind === "file_write"), [events])

  const display = actorName(actor, episode.actor_names)
  const role = readable(actor)
  const showRole = display.toLowerCase() !== role.toLowerCase()

  const isLensSelf = actorLens === actor
  const anyVisibleToLens =
    !actorLens || isLensSelf || sayEvents.some((e) => eventVisibleToActor(e, actorLens))

  // Collect edited files, failed tools, and call-level alerts across the turn's HTTP calls.
  const summary = useMemo(() => {
    const editedPaths: string[] = []
    const failedTools: ToolEntry[] = []
    const cutoffs: { callIdx: number; toolName?: string }[] = []
    const callAlerts: { callIdx: number; label: string; detail?: string }[] = []

    for (const c of calls) {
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
        if ((tc.name === "write" || tc.name === "edit") && path) {
          if (!editedPaths.includes(path)) editedPaths.push(path)
        }
      }
    }

    for (const w of writeEvents) {
      if (w.path && !editedPaths.includes(w.path)) editedPaths.push(w.path)
    }

    return { editedPaths, failedTools, cutoffs, callAlerts }
  }, [calls, writeEvents])

  // Public reply text (prefer recorded public say events; fallback to non-empty final call response).
  const privateSays = sayEvents.filter((e) => isPrivateSay(e, allActors))
  const publicSays = sayEvents.filter((e) => !isPrivateSay(e, allActors))
  const fallbackReply = useMemo(() => {
    if (publicSays.length > 0 || privateSays.length > 0) return ""
    const last = [...calls].reverse().find((c) => c.response && c.response.trim())
    return last?.response ?? ""
  }, [calls, publicSays.length, privateSays.length])

  // Under an actor POV lens, hide other actors' internal thoughts and tool calls they couldn't observe.
  const showInternals = !actorLens || isLensSelf

  return (
    <li
      id={turnIdx !== null ? `turn-${turnIdx}` : undefined}
      className={`space-y-2.5 py-4 transition-opacity ${!anyVisibleToLens ? "opacity-45" : ""}`}
    >
      {/* Clean single-line speaker header */}
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <span className="font-semibold text-foreground">{display}</span>
        {showRole && <span className="text-muted-foreground">{role}</span>}
        {turnIdx !== null && (
          <span className="text-xs text-muted-foreground tabular-nums">turn {turnIdx + 1}</span>
        )}
        {isLensSelf && (
          <Badge variant="secondary" className="min-h-5 px-1.5 text-xs font-normal">
            viewing as
          </Badge>
        )}
        {!anyVisibleToLens && actorLens && (
          <span className="inline-flex items-center gap-1 text-xs text-muted-foreground">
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
                className={`inline-flex h-5 items-center gap-1 rounded border px-1.5 font-mono text-xs transition-colors hover:brightness-95 ${findingScoreBadgeClass(f)}`}
                title={`${f.rubric ? `${readable(f.rubric)} · ` : ""}${readable(f.criterion ?? f.metric)}`}
              >
                <span>{f.criterion ? readable(f.criterion) : f.metric}</span>
                <span className="font-semibold">{findingResultText(f)}</span>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Collapsible meridian-flow-style thinking stream with minimal inline tool calls */}
      {showInternals && (
        <ThinkingTrace
          calls={calls}
          forceOpen={showThinking}
          editedPaths={summary.editedPaths}
          onSelectFile={onSelectFile}
          onInspectCall={onInspectCall}
        />
      )}

      {/* Failed tools & call errors ALWAYS stay visible inline (for the viewed actor or All actors) */}
      {showInternals && summary.failedTools.map(({ callIdx, tool }, i) => {
        const args = tool.arguments && typeof tool.arguments === "object" ? (tool.arguments as Record<string, unknown>) : {}
        const rawRecipients = args.actors
        const target =
          tool.name === "message" && Array.isArray(rawRecipients)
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
                className="shrink-0 font-mono text-xs underline underline-offset-2 hover:opacity-80"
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
              className="font-mono text-xs underline underline-offset-2 hover:opacity-80"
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
            {al.detail && <p className="line-clamp-2 font-mono text-xs opacity-90">{al.detail}</p>}
          </div>
          {onInspectCall && (
            <button
              type="button"
              onClick={() => onInspectCall(al.callIdx)}
              className="shrink-0 font-mono text-xs underline underline-offset-2 hover:opacity-80"
            >
              Open call {al.callIdx + 1}
            </button>
          )}
        </div>
      ))}

      {/* Private message messages */}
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
                className="min-h-5 gap-1 border-amber-500/35 bg-amber-500/10 px-1.5 text-xs text-amber-800 dark:text-amber-300"
              >
                <LockKeyhole className="size-2.5" aria-hidden="true" />
                Private → {audience.map((a) => actorName(a, episode.actor_names)).join(", ") || "self"}
              </Badge>
              {!visible && actorLens && (
                <span className="ml-auto inline-flex items-center gap-1 text-xs text-muted-foreground">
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

      {publicSays.length === 0 && privateSays.length === 0 && !fallbackReply && summary.callAlerts.length === 0 && !footer && (
        <p className="text-xs text-muted-foreground italic">
          {summary.editedPaths.length > 0 ? "Updated files with no spoken reply." : "No reply recorded."}
        </p>
      )}
      {footer}
    </li>
  )
}

function DraftVerdict({ draft }: { draft: ProposeDraft }) {
  const kept = draft.verdict === "kept"
  const check = draft.plausibility
  return (
    <p className={`text-sm ${kept ? "text-foreground" : "text-destructive"}`}>
      <span className="font-medium">{kept ? `Kept as ${draft.task_id}` : "Dropped"}</span>
      {!kept && draft.reason && `: ${draft.reason}`}
      {kept && check && check.issue === "none" && (
        <span className="text-muted-foreground"> · plausibility check: {check.reason}</span>
      )}
      {!kept && check && check.issue !== "none" && (
        <span className="text-muted-foreground"> ({check.issue})</span>
      )}
    </p>
  )
}
