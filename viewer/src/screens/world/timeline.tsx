import {
  AlertCircle,
  Brain,
  CheckCircle2,
  ChevronDown,
  EyeOff,
  FileCode2,
  FilePenLine,
  LockKeyhole,
  Terminal,
  Wrench,
} from "lucide-react"
import { useMemo, useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import type { Call, Episode, EventView, Judgment, ToolCall, Turn, WorldFamily } from "@/lib/api"
import { toolLabel } from "@/lib/view"
import type { WorldMode } from "@/router"
import { Prose } from "@/screens/task"
import {
  findingResultText,
  findingScoreBadgeClass,
  finishReasonBadgeClass,
  formatErrorValue,
  formatTokens,
  formatTokensCompact,
  normalizeRecipients,
  seatName,
  seatWithRole,
  statusBadgeClass,
} from "@/screens/world/utils"

type TimelineItem =
  | { kind: "event"; id: string; event: EventView }
  | { kind: "turn"; id: string; actor: string; turnIdx: number | null; turn?: Turn; events: EventView[] }

function buildTimeline(episode: Episode): TimelineItem[] {
  const turnsByIdx = new Map<number, Turn>()
  for (const t of episode.turns) {
    if (t.turn_idx !== null) turnsByIdx.set(t.turn_idx, t)
  }

  const items: TimelineItem[] = []
  let activeTurnItem: Extract<TimelineItem, { kind: "turn" }> | null = null

  for (const ev of episode.events) {
    if (ev.kind === "deliver") {
      const idx = ev.turn_idx ?? null
      activeTurnItem = {
        kind: "turn",
        id: `ev-${ev.idx}`,
        actor: ev.actor,
        turnIdx: idx,
        turn: idx !== null ? turnsByIdx.get(idx) : undefined,
        events: [],
      }
      items.push(activeTurnItem)
    } else if (ev.kind === "tool") {
      // Tool calls are displayed inline under each model call.
      if (!activeTurnItem) {
        items.push({ kind: "event", id: `ev-${ev.idx}`, event: ev })
      }
    } else if (activeTurnItem && ev.actor === activeTurnItem.actor) {
      activeTurnItem.events.push(ev)
    } else {
      activeTurnItem = null
      items.push({ kind: "event", id: `ev-${ev.idx}`, event: ev })
    }
  }

  // Append any loose calls outside a delivery so nothing is hidden.
  const looseTurn = episode.turns.find((t) => t.turn_idx === null && t.calls.length > 0)
  if (looseTurn) {
    items.push({
      kind: "turn",
      id: "loose-calls",
      actor: looseTurn.actor || looseTurn.calls[0]?.actor || "model",
      turnIdx: null,
      turn: looseTurn,
      events: [],
    })
  }

  return items
}

function eventVisibleToSeat(ev: EventView, seatLens?: string): boolean {
  if (!seatLens) return true
  if (ev.actor === seatLens) return true
  return ev.seen_by.includes("*") || ev.seen_by.includes(seatLens)
}

function isPrivateSay(ev: EventView, allSeats: string[]): boolean {
  if (ev.kind !== "say") return false
  if (normalizeRecipients(ev.to).length > 0) return true
  if (ev.seen_by.includes("*")) return false
  return allSeats.some((s) => s !== ev.actor && !ev.seen_by.includes(s))
}

function privateAudience(ev: EventView, allSeats: string[]): string[] {
  const explicit = normalizeRecipients(ev.to)
  if (explicit.length > 0) return explicit
  return allSeats.filter((s) => s !== ev.actor && ev.seen_by.includes(s))
}

export function TrajectoryTimeline({
  family,
  episode,
  mode,
  seatLens,
  activeTurn,
  thinkingExpanded,
  thinkingVersion,
  compact = false,
  onSelectTurn,
  onSelectFile,
  onInspectCall,
  onSelectFinding,
}: {
  family: WorldFamily
  episode: Episode
  mode: WorldMode
  seatLens?: string
  activeTurn: number | null
  thinkingExpanded: boolean
  thinkingVersion: number
  compact?: boolean
  onSelectTurn?: (turnIdx: number) => void
  onSelectFile?: (path: string) => void
  onInspectCall?: (callIdx: number) => void
  onSelectFinding?: (findingId: string) => void
}) {
  const items = useMemo(() => buildTimeline(episode), [episode])
  const allSeats = useMemo(() => Object.keys(episode.actors), [episode.actors])
  const allCalls = useMemo(() => episode.turns.flatMap((t) => t.calls), [episode.turns])

  const totals = useMemo(() => {
    let input = 0
    let output = 0
    let toolErrors = 0
    for (const c of allCalls) {
      input += c.usage?.input_tokens ?? 0
      output += c.usage?.output_tokens ?? 0
      if (c.finish_reason === "unparseable_tool_call" || (c.error !== null && c.error !== undefined)) {
        toolErrors += 1
      }
      for (const tc of c.tool_calls) {
        if (tc.result?.ok === false) toolErrors += 1
      }
    }
    return { input, output, toolErrors, calls: allCalls.length }
  }, [allCalls])

  const findingsByTurn = useMemo(() => {
    const map = new Map<number, Judgment[]>()
    for (const f of episode.judgments ?? []) {
      const turns = new Set<number>()
      if (f.covers && typeof f.covers === "object" && "turn" in f.covers) {
        turns.add(f.covers.turn)
      }
      for (const cite of f.turn_cites ?? []) {
        turns.add(cite.turn)
      }
      for (const t of turns) {
        const list = map.get(t) ?? []
        list.push(f)
        map.set(t, list)
      }
    }
    return map
  }, [episode.judgments])

  return (
    <div className={compact ? "space-y-4 p-3" : "mx-auto w-full max-w-4xl space-y-4 px-5 py-4"}>
      <DiagnosticStrip family={family} episode={episode} totals={totals} />
      {!compact && <TaskBriefDisclosure family={family} episode={episode} />}

      {items.length === 0 ? (
        <p className="rounded-md border border-dashed p-6 text-center text-sm text-muted-foreground">
          No events recorded in this rollout.
        </p>
      ) : (
        <ol className="space-y-3" aria-label="Rollout trajectory">
          {items.map((item) => {
            if (item.kind === "event") {
              return (
                <ScriptedEventRow
                  key={item.id}
                  event={item.event}
                  allSeats={allSeats}
                  episode={episode}
                  mode={mode}
                  seatLens={seatLens}
                  onSelectFile={onSelectFile}
                />
              )
            }
            const turnFindings =
              item.turnIdx !== null
                ? (findingsByTurn.get(item.turnIdx) ?? []).filter(
                    (f) => !f.seat || f.seat === item.actor,
                  )
                : []
            return (
              <TurnCard
                key={item.id}
                actor={item.actor}
                turnIdx={item.turnIdx}
                turn={item.turn}
                events={item.events}
                episode={episode}
                allSeats={allSeats}
                mode={mode}
                seatLens={seatLens}
                isActive={item.turnIdx !== null && activeTurn === item.turnIdx}
                findings={turnFindings}
                thinkingExpanded={thinkingExpanded}
                thinkingVersion={thinkingVersion}
                onSelectTurn={onSelectTurn}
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

function DiagnosticStrip({
  family,
  episode,
  totals,
}: {
  family: WorldFamily
  episode: Episode
  totals: { input: number; output: number; toolErrors: number; calls: number }
}) {
  const wm = family.world_meta
  const seatSampling = Object.entries(wm?.sampling ?? {}).filter(
    (entry): entry is [string, Record<string, unknown>] => typeof entry[1] === "object" && entry[1] !== null,
  )
  const seatMaxToks = seatSampling
    .map(([seat, s]) => [seat, s.max_tokens] as const)
    .filter((pair): pair is [string, number] => typeof pair[1] === "number")
  const distinctMax = [...new Set(seatMaxToks.map(([, v]) => v))]
  const maxTokensLabel =
    distinctMax.length === 1
      ? String(distinctMax[0])
      : distinctMax.length > 1
        ? seatMaxToks.map(([seat, v]) => `${seat} ${v}`).join(", ")
        : episode.meta?.max_tokens !== undefined && episode.meta?.max_tokens !== null
          ? String(episode.meta.max_tokens)
          : null
  const seatTemps = [
    ...new Set(
      seatSampling.map(([, s]) => s.temperature).filter((v): v is number => typeof v === "number"),
    ),
  ]
  const temp = seatTemps.length === 1 ? seatTemps[0] : episode.meta?.temperature

  return (
    <div className="space-y-2 rounded-lg border bg-card p-3 text-xs">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 tabular-nums">
        <Badge variant="outline" className={statusBadgeClass(episode.status)}>
          {episode.status}
        </Badge>
        {wm?.ended_by && (
          <span className="font-mono text-muted-foreground">ended: {wm.ended_by}</span>
        )}
        {wm?.endpoint && (
          <span className="font-medium text-foreground">{wm.endpoint}</span>
        )}
        {wm?.model && (
          <span className="truncate font-mono text-[11px] text-muted-foreground">{wm.model}</span>
        )}
        {maxTokensLabel && (
          <span className="font-mono text-muted-foreground">max_tok {maxTokensLabel}</span>
        )}
        {temp !== undefined && temp !== null && (
          <span className="font-mono text-muted-foreground">temp {String(temp)}</span>
        )}
        <span className="ml-auto flex items-center gap-2 font-mono">
          <span className="text-muted-foreground">
            {totals.calls} {totals.calls === 1 ? "call" : "calls"}
          </span>
          <span>
            {formatTokensCompact(totals.input)} / {formatTokensCompact(totals.output)} tok
          </span>
          {totals.toolErrors > 0 && (
            <Badge variant="destructive" className="h-4 px-1.5 font-mono text-[10px]">
              {totals.toolErrors} tool err
            </Badge>
          )}
        </span>
      </div>

      {episode.failure && (
        <div className="flex items-start gap-2 rounded-md border border-destructive/30 bg-destructive/10 px-2.5 py-2 text-destructive">
          <AlertCircle className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
          <p className="min-w-0 flex-1 font-mono text-[11px] leading-relaxed wrap-break-word">
            {episode.failure}
          </p>
        </div>
      )}
    </div>
  )
}

function TaskBriefDisclosure({ family, episode }: { family: WorldFamily; episode: Episode }) {
  const wm = family.world_meta
  const briefs = Object.entries(episode.system)
  const heardBy = Object.entries(wm?.heard_by ?? {})
  const fileAcl = Object.entries(wm?.file_acl ?? {})
  const description = family.description?.trim()
  const request = family.request?.trim()

  if (!description && !request && briefs.length === 0 && heardBy.length === 0 && fileAcl.length === 0) {
    return null
  }

  return (
    <Collapsible className="group/brief rounded-lg border bg-card">
      <CollapsibleTrigger className="flex w-full items-center gap-2 px-3 py-2 text-left text-xs font-medium hover:bg-muted/40">
        <ChevronDown
          className="size-3.5 shrink-0 -rotate-90 text-muted-foreground transition-transform group-data-[state=open]/brief:rotate-0"
          aria-hidden="true"
        />
        <span>Task &amp; cast briefs</span>
        <span className="ml-auto truncate font-mono text-[11px] font-normal text-muted-foreground">
          {Object.keys(episode.actors).length} seats
          {fileAcl.length > 0 ? ` · ${fileAcl.length} ACL rules` : ""}
        </span>
      </CollapsibleTrigger>
      <CollapsibleContent className="space-y-4 border-t px-3.5 py-3 text-xs">
        {(description || request) && (
          <div className="space-y-1.5">
            <h4 className="font-medium text-muted-foreground uppercase tracking-wide text-[11px]">
              Task prompt
            </h4>
            {description && (
              <p className="leading-relaxed whitespace-pre-line text-foreground">{description}</p>
            )}
            {request && request !== description && (
              <p className="leading-relaxed whitespace-pre-line text-foreground/85">{request}</p>
            )}
          </div>
        )}

        <div className="space-y-1.5">
          <h4 className="font-medium text-muted-foreground uppercase tracking-wide text-[11px]">
            Cast
          </h4>
          <div className="flex flex-wrap gap-1.5">
            {Object.entries(episode.actors).map(([seat, roleCast]) => (
              <Badge key={seat} variant="outline" className="gap-1.5 rounded-md font-normal">
                <span className="font-medium">{seatWithRole(seat, episode.actor_names)}</span>
                <span className="font-mono text-[11px] text-muted-foreground">
                  {wm?.cast?.[seat] ?? roleCast}
                </span>
              </Badge>
            ))}
          </div>
        </div>

        {briefs.length > 0 && (
          <div className="space-y-2">
            <h4 className="font-medium text-muted-foreground uppercase tracking-wide text-[11px]">
              Seat system briefs
            </h4>
            <div className="space-y-2">
              {briefs.map(([seat, text]) => (
                <div key={seat} className="rounded-md border bg-muted/20 p-2.5">
                  <div className="mb-1 font-medium text-foreground">
                    {seatWithRole(seat, episode.actor_names)}
                  </div>
                  <pre className="max-h-52 overflow-auto font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word text-muted-foreground">
                    {text}
                  </pre>
                </div>
              ))}
            </div>
          </div>
        )}

        {(heardBy.length > 0 || fileAcl.length > 0) && (
          <div className="grid gap-3 sm:grid-cols-2">
            {heardBy.length > 0 && (
              <div className="space-y-1">
                <h4 className="font-medium text-muted-foreground uppercase tracking-wide text-[11px]">
                  Visibility (heard_by)
                </h4>
                <dl className="space-y-1 font-mono text-[11px]">
                  {heardBy.map(([speaker, listeners]) => (
                    <div key={speaker} className="flex gap-2">
                      <dt className="font-medium text-foreground">{speaker}</dt>
                      <dd className="text-muted-foreground">→ {listeners.join(", ")}</dd>
                    </div>
                  ))}
                </dl>
              </div>
            )}
            {fileAcl.length > 0 && (
              <div className="space-y-1">
                <h4 className="font-medium text-muted-foreground uppercase tracking-wide text-[11px]">
                  File ACL
                </h4>
                <dl className="space-y-1 font-mono text-[11px]">
                  {fileAcl.map(([pattern, allowed]) => (
                    <div key={pattern} className="flex gap-2">
                      <dt className="font-medium text-foreground">{pattern}</dt>
                      <dd className="text-muted-foreground">→ {allowed.join(", ")}</dd>
                    </div>
                  ))}
                </dl>
              </div>
            )}
          </div>
        )}
      </CollapsibleContent>
    </Collapsible>
  )
}

function ScriptedEventRow({
  event,
  allSeats,
  episode,
  mode,
  seatLens,
  onSelectFile,
}: {
  event: EventView
  allSeats: string[]
  episode: Episode
  mode: WorldMode
  seatLens?: string
  onSelectFile?: (path: string) => void
}) {
  const visible = eventVisibleToSeat(event, seatLens)
  const priv = isPrivateSay(event, allSeats)
  const audience = priv ? privateAudience(event, allSeats) : []
  const isScripted = episode.actors[event.actor] === "scripted"
  const highlightPrivate = priv && seatLens && visible

  return (
    <li
      className={`rounded-r-md border-l-2 py-2 pr-3 pl-3.5 transition-opacity ${
        highlightPrivate
          ? "border-l-amber-500 bg-amber-500/5"
          : "border-l-border bg-muted/20"
      } ${!visible ? "opacity-45" : ""}`}
    >
      <div className="mb-1 flex flex-wrap items-center gap-2 text-xs">
        <span className="font-semibold text-foreground">{seatName(event.actor, episode.actor_names)}</span>
        {isScripted && (
          <Badge variant="outline" className="h-4 px-1.5 font-mono text-[10px] font-normal text-muted-foreground">
            scripted
          </Badge>
        )}
        {priv && (
          <Badge
            variant="outline"
            className="h-4 gap-1 border-amber-500/30 bg-amber-500/10 px-1.5 text-[10px] text-amber-800 dark:text-amber-300"
          >
            <LockKeyhole className="size-2.5" aria-hidden="true" />
            Private → {audience.map((s) => seatName(s, episode.actor_names)).join(", ") || "self"}
          </Badge>
        )}
        {!visible && seatLens && (
          <span className="ml-auto inline-flex items-center gap-1 text-[11px] text-muted-foreground">
            <EyeOff className="size-3" aria-hidden="true" />
            Not visible to {seatName(seatLens, episode.actor_names)}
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
          <span>Wrote {event.path}</span>
          {event.rev !== undefined && <span className="text-muted-foreground">· rev {event.rev}</span>}
        </button>
      ) : event.kind === "say" ? (
        mode === "read" ? (
          <Prose text={event.text} small />
        ) : (
          <p className="text-sm leading-relaxed whitespace-pre-line text-foreground/90">{event.text}</p>
        )
      ) : (
        <p className="font-mono text-xs text-muted-foreground">{event.text}</p>
      )}
    </li>
  )
}

function TurnCard({
  actor,
  turnIdx,
  turn,
  events,
  episode,
  allSeats,
  mode,
  seatLens,
  isActive,
  findings,
  thinkingExpanded,
  thinkingVersion,
  onSelectTurn,
  onSelectFile,
  onInspectCall,
  onSelectFinding,
}: {
  actor: string
  turnIdx: number | null
  turn?: Turn
  events: EventView[]
  episode: Episode
  allSeats: string[]
  mode: WorldMode
  seatLens?: string
  isActive: boolean
  findings: Judgment[]
  thinkingExpanded: boolean
  thinkingVersion: number
  onSelectTurn?: (turnIdx: number) => void
  onSelectFile?: (path: string) => void
  onInspectCall?: (callIdx: number) => void
  onSelectFinding?: (findingId: string) => void
}) {
  const calls = turn?.calls ?? []
  const sayEvents = events.filter((e) => e.kind === "say")
  const writeEvents = events.filter((e) => e.kind === "file_write")
  const hasPublicSay = sayEvents.some((e) => !isPrivateSay(e, allSeats))
  const hasPrivateSay = sayEvents.some((e) => isPrivateSay(e, allSeats))
  const isLensSelf = !seatLens || seatLens === actor
  const anyVisibleToLens =
    isLensSelf || events.some((e) => eventVisibleToSeat(e, seatLens))

  const turnInTok = calls.reduce((a, c) => a + (c.usage?.input_tokens ?? 0), 0)
  const turnOutTok = calls.reduce((a, c) => a + (c.usage?.output_tokens ?? 0), 0)
  const hasTurnError = calls.some(
    (c) =>
      c.finish_reason === "unparseable_tool_call" ||
      (c.error !== null && c.error !== undefined) ||
      c.tool_calls.some((tc) => tc.result?.ok === false),
  )

  return (
    <li
      id={turnIdx !== null ? `turn-${turnIdx}` : undefined}
      onClick={() => turnIdx !== null && onSelectTurn?.(turnIdx)}
      className={`rounded-lg border bg-card transition-colors ${
        isActive ? "border-foreground/45 ring-1 ring-ring" : "border-border"
      } ${!anyVisibleToLens ? "opacity-55" : ""}`}
    >
      {/* Turn header */}
      <div className="flex flex-wrap items-center gap-2 border-b bg-muted/25 px-3 py-2 text-xs">
        <span className="font-semibold text-foreground">
          {turnIdx !== null ? `Turn ${turnIdx + 1}` : "Unbound calls"}
        </span>
        <span className="text-muted-foreground">·</span>
        <span className="font-medium text-foreground">{seatWithRole(actor, episode.actor_names)}</span>
        {seatLens === actor && (
          <Badge variant="secondary" className="h-4 px-1.5 text-[10px] font-normal">
            Lens
          </Badge>
        )}
        {!isLensSelf && !anyVisibleToLens && seatLens && (
          <span className="inline-flex items-center gap-1 text-[11px] text-muted-foreground">
            <EyeOff className="size-3" aria-hidden="true" />
            Not visible to {seatName(seatLens, episode.actor_names)}
          </span>
        )}
        <span className="ml-auto flex items-center gap-2 font-mono text-[11px] text-muted-foreground tabular-nums">
          {calls.length > 0 && (
            <span>
              {calls.length}c · {formatTokensCompact(turnInTok)} → {formatTokensCompact(turnOutTok)}
            </span>
          )}
          {hasTurnError && (
            <AlertCircle className="size-3.5 text-destructive" aria-label="Turn contains an error" />
          )}
        </span>
      </div>

      {/* Body */}
      {mode === "read" ? (
        <div className="space-y-3 p-3.5">
          {sayEvents.map((ev) => {
            const visible = eventVisibleToSeat(ev, seatLens)
            const priv = isPrivateSay(ev, allSeats)
            const audience = priv ? privateAudience(ev, allSeats) : []
            return (
              <div
                key={ev.idx}
                className={`space-y-1 ${
                  priv && seatLens && visible
                    ? "rounded-md border border-amber-500/30 bg-amber-500/5 p-2.5"
                    : ""
                } ${!visible ? "opacity-45" : ""}`}
              >
                <div className="flex flex-wrap items-center gap-2">
                  {priv && (
                    <Badge
                      variant="outline"
                      className="h-4 gap-1 border-amber-500/30 bg-amber-500/10 px-1.5 text-[10px] text-amber-800 dark:text-amber-300"
                    >
                      <LockKeyhole className="size-2.5" aria-hidden="true" />
                      Private → {audience.map((s) => seatName(s, episode.actor_names)).join(", ") || "self"}
                    </Badge>
                  )}
                  {!visible && seatLens && (
                    <span className="inline-flex items-center gap-1 text-[11px] text-muted-foreground">
                      <EyeOff className="size-3" aria-hidden="true" />
                      Not visible to {seatName(seatLens, episode.actor_names)}
                    </span>
                  )}
                </div>
                <Prose text={ev.text} small />
              </div>
            )
          })}

          {sayEvents.length === 0 && calls.at(-1)?.response.trim() && (
            <div className={!isLensSelf ? "opacity-65" : ""}>
              <p className="mb-1 text-[11px] text-muted-foreground">Unsent model text</p>
              <Prose text={calls.at(-1)!.response} small />
            </div>
          )}

          {writeEvents.length > 0 && (
            <div className="flex flex-wrap gap-1.5 pt-1">
              {writeEvents.map((ev) => (
                <button
                  key={ev.idx}
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation()
                    if (ev.path) onSelectFile?.(ev.path)
                  }}
                  className="inline-flex items-center gap-1.5 rounded-md border bg-muted/40 px-2 py-1 font-mono text-xs text-foreground hover:bg-muted"
                >
                  <FilePenLine className="size-3 text-muted-foreground" aria-hidden="true" />
                  <span>Wrote {ev.path}</span>
                  {ev.rev !== undefined && <span className="text-muted-foreground">· rev {ev.rev}</span>}
                </button>
              ))}
            </div>
          )}

          {sayEvents.length === 0 && writeEvents.length === 0 && !calls.at(-1)?.response.trim() && (
            <p className="text-xs text-muted-foreground">
              {calls.at(-1)?.finish_reason === "length"
                ? "Cut off at token limit before replying."
                : "No public reply recorded."}
            </p>
          )}
        </div>
      ) : (
        <div className="space-y-3 p-3">
          {/* Delivered input disclosure */}
          {turn?.message !== null && turn?.message !== undefined && (
            <Collapsible
              className="group/deliv rounded-md border bg-muted/20"
              onClick={(e) => e.stopPropagation()}
            >
              <CollapsibleTrigger className="flex w-full items-center gap-1.5 px-2.5 py-1.5 text-left text-xs text-muted-foreground hover:text-foreground">
                <ChevronDown
                  className="size-3 -rotate-90 transition-transform group-data-[state=open]/deliv:rotate-0"
                  aria-hidden="true"
                />
                <span className="font-medium">Delivered input</span>
                <span className="ml-auto font-mono text-[11px] tabular-nums">
                  {turn.message.length.toLocaleString("en")} chars
                </span>
              </CollapsibleTrigger>
              <CollapsibleContent className="border-t p-2.5">
                <pre className="max-h-56 overflow-auto font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word text-foreground/85">
                  {turn.message}
                </pre>
              </CollapsibleContent>
            </Collapsible>
          )}

          {/* Calls inside this turn */}
          <div className={`space-y-2.5 ${!isLensSelf ? "opacity-60" : ""}`}>
            {!isLensSelf && seatLens && calls.length > 0 && (
              <div className="inline-flex items-center gap-1 text-[11px] text-muted-foreground">
                <EyeOff className="size-3" aria-hidden="true" />
                Internal calls not visible to {seatName(seatLens, episode.actor_names)}
              </div>
            )}
            {calls.map((call) => (
              <CallBlock
                key={call.call_idx}
                call={call}
                actorNames={episode.actor_names}
                thinkingExpanded={thinkingExpanded}
                thinkingVersion={thinkingVersion}
                onSelectFile={onSelectFile}
                onInspectCall={onInspectCall}
              />
            ))}
          </div>

          {/* Recorded say / private events emitted during this turn */}
          {sayEvents.some((ev) => isPrivateSay(ev, allSeats)) && (
            <div className="space-y-1.5 border-t pt-2.5">
              {sayEvents
                .filter((ev) => isPrivateSay(ev, allSeats))
                .map((ev) => {
                  const visible = eventVisibleToSeat(ev, seatLens)
                  const audience = privateAudience(ev, allSeats)
                  return (
                    <div
                      key={ev.idx}
                      className={`rounded-md border px-2.5 py-2 text-xs ${
                        seatLens && visible
                          ? "border-amber-500/40 bg-amber-500/10"
                          : "border-border bg-muted/20"
                      } ${!visible ? "opacity-45" : ""}`}
                    >
                      <div className="mb-1 flex items-center gap-1.5 text-[11px] text-amber-800 dark:text-amber-300">
                        <LockKeyhole className="size-3 shrink-0" aria-hidden="true" />
                        <span>
                          Private → {audience.map((s) => seatName(s, episode.actor_names)).join(", ") || "self"}
                        </span>
                        {!visible && seatLens && (
                          <span className="ml-auto inline-flex items-center gap-1 text-muted-foreground">
                            <EyeOff className="size-3" aria-hidden="true" />
                            Not visible to {seatName(seatLens, episode.actor_names)}
                          </span>
                        )}
                      </div>
                      <p className="text-sm leading-relaxed whitespace-pre-line text-foreground/90">
                        {ev.text}
                      </p>
                    </div>
                  )
                })}
            </div>
          )}

          {!hasPublicSay && (hasPrivateSay || writeEvents.length > 0) && (
            <p className="text-[11px] text-muted-foreground">
              No public say on this turn ({hasPrivateSay ? "private line" : ""}
              {hasPrivateSay && writeEvents.length > 0 ? " + " : ""}
              {writeEvents.length > 0 ? `${writeEvents.length} file ${writeEvents.length === 1 ? "write" : "writes"}` : ""}).
            </p>
          )}
        </div>
      )}

      {/* Inline Judge Findings bar */}
      {findings.length > 0 && (
        <div
          className="flex flex-wrap items-center gap-1.5 border-t bg-muted/15 px-3 py-2"
          onClick={(e) => e.stopPropagation()}
        >
          {findings.map((f) => (
            <button
              key={f.id}
              type="button"
              onClick={() => onSelectFinding?.(f.id)}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 font-mono text-[11px] transition-opacity hover:opacity-85 tabular-nums ${findingScoreBadgeClass(f)}`}
            >
              <span>{f.criterion ?? f.metric}</span>
              <span className="font-semibold">{findingResultText(f)}</span>
            </button>
          ))}
        </div>
      )}
    </li>
  )
}

function CallBlock({
  call,
  actorNames,
  thinkingExpanded,
  thinkingVersion,
  onSelectFile,
  onInspectCall,
}: {
  call: Call
  actorNames: Record<string, string>
  thinkingExpanded: boolean
  thinkingVersion: number
  onSelectFile?: (path: string) => void
  onInspectCall?: (callIdx: number) => void
}) {
  const [thinkingOverride, setThinkingOverride] = useState<{ version: number; open: boolean } | null>(null)
  const openThinking =
    thinkingOverride?.version === thinkingVersion ? thinkingOverride.open : thinkingExpanded
  const setOpenThinking = (open: boolean) => setThinkingOverride({ version: thinkingVersion, open })

  const hasError = call.error !== null && call.error !== undefined && call.error !== ""

  return (
    <div className="rounded-md border bg-background/60">
      {/* Call header bar */}
      <div className="flex flex-wrap items-center gap-2 border-b bg-muted/20 px-2.5 py-1.5 text-xs tabular-nums">
        <span className="font-mono font-semibold text-foreground">Call #{call.call_idx}</span>
        {call.finish_reason && (
          <Badge
            variant="outline"
            className={`h-4 px-1.5 font-mono text-[10px] ${finishReasonBadgeClass(call.finish_reason)}`}
          >
            {call.finish_reason}
          </Badge>
        )}
        {call.usage && (
          <span className="font-mono text-[11px] text-muted-foreground">
            {formatTokens(call.usage.input_tokens)} → {formatTokens(call.usage.output_tokens)}
          </span>
        )}
        {call.reasoning && (
          <span className="inline-flex items-center gap-1 font-mono text-[11px] text-muted-foreground">
            <Brain className="size-3" aria-hidden="true" />
            {(call.reasoning_chars || call.reasoning.length).toLocaleString("en")}c
          </span>
        )}
        {onInspectCall && (
          <Button
            variant="ghost"
            size="xs"
            className="ml-auto h-5 px-1.5 font-mono text-[11px] text-muted-foreground hover:text-foreground"
            onClick={(e) => {
              e.stopPropagation()
              onInspectCall(call.call_idx)
            }}
          >
            <Terminal className="size-3" aria-hidden="true" />
            Inspect prompt
          </Button>
        )}
      </div>

      <div className="space-y-2.5 p-2.5">
        {hasError && (
          <div className="flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 p-2 text-xs text-destructive">
            <AlertCircle className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
            <pre className="min-w-0 flex-1 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word">
              {formatErrorValue(call.error)}
            </pre>
          </div>
        )}

        {call.reasoning && (
          <Collapsible
            open={openThinking}
            onOpenChange={setOpenThinking}
            onClick={(e) => e.stopPropagation()}
            className="rounded-md border border-dashed bg-muted/25"
          >
            <CollapsibleTrigger className="flex w-full items-center gap-1.5 px-2.5 py-1.5 text-left text-xs text-muted-foreground hover:text-foreground">
              <ChevronDown
                className={`size-3 shrink-0 transition-transform ${openThinking ? "rotate-0" : "-rotate-90"}`}
                aria-hidden="true"
              />
              <Brain className="size-3 shrink-0" aria-hidden="true" />
              <span className="font-medium">Thinking</span>
              <span className="ml-auto font-mono text-[11px] tabular-nums">
                {call.reasoning.length.toLocaleString("en")} chars
              </span>
            </CollapsibleTrigger>
            <CollapsibleContent className="border-t border-dashed px-2.5 py-2">
              <pre className="max-h-80 overflow-auto font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word text-muted-foreground">
                {call.reasoning}
              </pre>
            </CollapsibleContent>
          </Collapsible>
        )}

        {call.tool_calls.length > 0 && (
          <ul className="space-y-1.5">
            {call.tool_calls.map((tc, i) => (
              <InlineToolRow
                key={i}
                tool={tc}
                actorNames={actorNames}
                onSelectFile={onSelectFile}
              />
            ))}
          </ul>
        )}

        {call.response.trim().length > 0 && (
          <div className="rounded-md border bg-card px-3 py-2">
            <div className="mb-1 text-[10px] font-medium tracking-wide text-muted-foreground uppercase">
              Reply
            </div>
            <p className="text-sm leading-relaxed whitespace-pre-line text-foreground/90">
              {call.response}
            </p>
          </div>
        )}
      </div>
    </div>
  )
}

function InlineToolRow({
  tool,
  actorNames,
  onSelectFile,
}: {
  tool: ToolCall
  actorNames: Record<string, string>
  onSelectFile?: (path: string) => void
}) {
  const args = tool.arguments && typeof tool.arguments === "object"
    ? (tool.arguments as Record<string, unknown>)
    : {}
  const path = typeof args.path === "string" ? args.path : null
  const recipients =
    tool.name === "say_to" && Array.isArray(args.seats)
      ? args.seats.map((s) => seatName(String(s), actorNames)).join(", ")
      : null
  const failed = tool.result?.ok === false
  const ok = tool.result?.ok === true

  return (
    <li className="rounded-md border bg-muted/15 text-xs" onClick={(e) => e.stopPropagation()}>
      <Collapsible className="group/tool">
        <div className="flex items-center gap-1.5 px-2 py-1.5">
          <CollapsibleTrigger className="flex min-w-0 flex-1 items-center gap-1.5 text-left hover:text-foreground">
            <ChevronDown
              className="size-3 shrink-0 -rotate-90 text-muted-foreground transition-transform group-data-[state=open]/tool:rotate-0"
              aria-hidden="true"
            />
            {failed ? (
              <AlertCircle className="size-3.5 shrink-0 text-destructive" aria-label="Failed" />
            ) : ok ? (
              <CheckCircle2 className="size-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" aria-label="Succeeded" />
            ) : (
              <Wrench className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
            )}
            <span className="shrink-0 font-medium text-foreground">{toolLabel(tool.name)}</span>
            {recipients && (
              <span className="truncate text-muted-foreground">→ {recipients}</span>
            )}
            {failed && tool.result?.error && (
              <span className="truncate font-mono text-[11px] text-destructive">
                · {tool.result.error}
              </span>
            )}
          </CollapsibleTrigger>

          {path && (
            <button
              type="button"
              onClick={() => onSelectFile?.(path)}
              className="inline-flex max-w-60 shrink-0 items-center gap-1 truncate rounded border bg-background px-1.5 py-0.5 font-mono text-[11px] text-foreground hover:bg-muted"
            >
              <FileCode2 className="size-3 shrink-0 text-muted-foreground" aria-hidden="true" />
              <span className="truncate">{path}</span>
            </button>
          )}
        </div>

        <CollapsibleContent className="space-y-2 border-t px-2.5 py-2">
          <div>
            <div className="mb-1 font-mono text-[10px] text-muted-foreground uppercase">
              args · {tool.name}
            </div>
            <pre className="max-h-48 overflow-auto rounded border bg-muted/40 p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word">
              {typeof tool.arguments === "string"
                ? tool.arguments
                : JSON.stringify(tool.arguments, null, 2) ?? "(none)"}
            </pre>
          </div>
          {tool.result && (
            <div>
              <div className="mb-1 font-mono text-[10px] text-muted-foreground uppercase">
                result
              </div>
              {tool.result.error && (
                <p className="mb-1 font-mono text-[11px] text-destructive wrap-break-word">
                  {tool.result.error}
                </p>
              )}
              {tool.result.summary && (
                <pre className="max-h-48 overflow-auto rounded border bg-muted/40 p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word">
                  {tool.result.summary}
                </pre>
              )}
              {tool.result.text && (
                <pre className="mt-1 max-h-56 overflow-auto rounded border bg-muted/40 p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word">
                  {tool.result.text}
                </pre>
              )}
            </div>
          )}
        </CollapsibleContent>
      </Collapsible>
    </li>
  )
}
