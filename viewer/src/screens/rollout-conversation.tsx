import { Brain, ChevronRight, CircleAlert, Info, LockKeyhole, Wrench } from "lucide-react"
import { Popover } from "radix-ui"
import { useState } from "react"

import { Button } from "@/components/ui/button"
import { Bubble, BubbleContent } from "@/components/ui/bubble"
import { Message as ChatMessage, MessageContent, MessageHeader } from "@/components/ui/message"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { Trace, TraceCollapsible, TraceCollapsibleContent, TraceCollapsibleTrigger, TraceDescription, TraceIcon, TraceLine, TraceTitle } from "@/components/ui/trace"
import type { Episode, EventView, Judgment, Turn } from "@/lib/api"
import { readable, toolLabel } from "@/lib/view"
import { CallView, Prose } from "@/screens/task"

const listeners = new Intl.ListFormat("en")

function findingLabel(finding: Judgment) {
  return readable(finding.criterion ?? finding.metric)
}

function findingResult(finding: Judgment) {
  if (finding.model === null) return readable(finding.unscored ?? "Unscored")
  if (typeof finding.model === "boolean") return finding.model ? "Yes" : "No"
  return finding.criterion ? `${finding.model}/2` : String(finding.model)
}

export function Findings({ findings, turn, onVerdict }: { findings: Judgment[]; turn?: number; onVerdict: (id: string) => void }) {
  return (
    <ul className="divide-y">
      {findings.map((finding) => {
        const scope = typeof finding.covers === "object" ? `Turn ${finding.covers.turn + 1}` : "Whole task"
        const note = (turn === undefined ? finding.turn_cites?.[0] : finding.turn_cites?.find((cite) => cite.turn === turn))?.note
        return (
          <li key={finding.id}>
            <button onClick={() => onVerdict(finding.id)} className="block w-full rounded-md px-3 py-2.5 text-left hover:bg-muted focus-visible:outline-2 focus-visible:outline-ring">
              <span className="flex items-baseline justify-between gap-3 text-sm font-medium">
                <span>{findingLabel(finding)}</span>
                <span className="text-right text-muted-foreground tabular-nums">{findingResult(finding)}</span>
              </span>
              <span className="block text-xs text-muted-foreground">
                {scope}{finding.seat && ` · ${readable(finding.seat)}`}
              </span>
              {note && <span className="mt-1 block text-sm break-words">{note}</span>}
            </button>
          </li>
        )
      })}
    </ul>
  )
}

function TurnFindings({ findings, turn, onVerdict }: { findings: Judgment[]; turn: number; onVerdict: (id: string) => void }) {
  const [open, setOpen] = useState(false)
  const [preview, setPreview] = useState(false)
  const cite = findings.flatMap((finding) => finding.turn_cites ?? []).find((cite) => cite.turn === turn && cite.note)
  return (
    <Popover.Root open={open} onOpenChange={(shown) => {
      setOpen(shown)
      if (shown) setPreview(false)
    }}>
      <Tooltip open={preview && !open} onOpenChange={setPreview}>
        <TooltipTrigger asChild>
          <Popover.Trigger asChild>
            <Button variant="ghost" size="sm" aria-label={`Judge findings for turn ${turn + 1}`}>
              <Info /> {findings.length}
            </Button>
          </Popover.Trigger>
        </TooltipTrigger>
        <TooltipContent className="block" sideOffset={5}>
          {findings.map((finding) => (
            <div key={finding.id}>
              {findingLabel(finding)} <span className="ml-1 font-semibold">{findingResult(finding)}</span>
            </div>
          ))}
          {cite && <p className="mt-1 line-clamp-3">{cite.note}</p>}
        </TooltipContent>
      </Tooltip>
      <Popover.Portal>
        <Popover.Content aria-label={`Judge findings for turn ${turn + 1}`} sideOffset={6} align="end" collisionPadding={12}
          className="z-50 max-h-[min(24rem,var(--radix-popover-content-available-height))] w-[min(22rem,var(--radix-popover-content-available-width))] overflow-y-auto rounded-lg border bg-popover p-1 text-popover-foreground shadow-md">
          <Findings findings={findings} turn={turn} onVerdict={(id) => {
            setOpen(false)
            onVerdict(id)
          }} />
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  )
}

function TurnTrace({ turn }: { turn: Turn }) {
  const thought = turn.calls.some((call) => call.reasoning)
  const tools = turn.calls.flatMap((call) => call.tool_calls)
  const failed = tools.filter((tool) => tool.result?.ok === false).length
  const available = turn.available_tools ?? []
  if (!thought && !tools.length && !available.length) return null
  const count = `${tools.length} tool ${tools.length === 1 ? "call" : "calls"}`
  const label = thought ? "Thought" : tools.length ? count : "Available tools"
  return (
    <Trace>
      <Popover.Root>
        <Popover.Trigger className="min-h-7 px-1" aria-label={`${label}, turn ${(turn.turn_idx ?? 0) + 1}`}>
          <TraceLine>
            <TraceIcon>{thought ? <Brain /> : <Wrench />}</TraceIcon>
            <TraceTitle>{label}</TraceTitle>
            {thought && tools.length > 0 && <TraceDescription>· {count}</TraceDescription>}
            {failed > 0 && <TraceDescription className="text-destructive">· {failed} failed</TraceDescription>}
            <TraceIcon><ChevronRight /></TraceIcon>
          </TraceLine>
        </Popover.Trigger>
        <Popover.Portal>
          <Popover.Content aria-label={`Thought and tools for turn ${(turn.turn_idx ?? 0) + 1}`} align="start" sideOffset={5} collisionPadding={12}
            className="z-50 max-h-[min(28rem,var(--radix-popover-content-available-height))] w-[min(34rem,var(--radix-popover-content-available-width))] space-y-4 overflow-y-auto overscroll-contain rounded-lg border bg-popover p-4 text-popover-foreground shadow-md">
            {!!available.length && (
              <Trace>
                <TraceCollapsible>
                  <TraceCollapsibleTrigger>
                    <TraceLine><TraceIcon><Wrench /></TraceIcon><TraceTitle>Available tools ({available.length})</TraceTitle></TraceLine>
                  </TraceCollapsibleTrigger>
                  <TraceCollapsibleContent>
                    <ul className="space-y-1 text-sm">
                      {available.map((tool) => <li key={tool}>{toolLabel(tool)} <code className="text-xs">({tool})</code></li>)}
                    </ul>
                  </TraceCollapsibleContent>
                </TraceCollapsible>
              </Trace>
            )}
            {turn.calls.map((call, i) => <CallView key={i} call={call} n={i + 1} inPopover />)}
          </Popover.Content>
        </Popover.Portal>
      </Popover.Root>
    </Trace>
  )
}

type Message = { id: number; actor: string; events: EventView[]; turn?: Turn }

function messages(ep: Episode) {
  const turns = new Map(ep.turns.map((turn) => [turn.turn_idx, turn]))
  const thread: Message[] = []
  let current: Message | undefined
  for (const event of ep.events) {
    if (event.kind === "deliver") {
      current = { id: event.idx, actor: event.actor, events: [], turn: event.turn_idx === undefined ? undefined : turns.get(event.turn_idx) }
      thread.push(current)
    } else if (event.kind !== "tool") {
      if (current?.actor === event.actor) {
        current.events.push(event)
      } else {
        current = undefined
        thread.push({ id: event.idx, actor: event.actor, events: [event] })
      }
    }
  }
  return thread
}

export function RolloutConversation({ ep, onVerdict }: { ep: Episode; onVerdict: (id: string) => void }) {
  const thread = messages(ep)
  if (!thread.length) return <p className="py-6 text-sm text-muted-foreground">No conversation was recorded.</p>
  const seats = Object.keys(ep.actors)
  const name = (actor: string) => ep.actor_names?.[actor] ?? readable(actor)
  return (
    <ol aria-label="Conversation transcript" className="space-y-4">
      {thread.map(({ id, actor, events, turn }) => {
        const idx = turn?.turn_idx
        const findings = idx == null ? [] : (ep.judgments ?? []).filter((finding) =>
          (!finding.seat || finding.seat === actor) &&
          ((typeof finding.covers === "object" && finding.covers.turn === idx) || finding.turn_cites?.some((cite) => cite.turn === idx)))
        const unsent = events.some((event) => event.kind === "say") ? undefined : turn?.calls.at(-1)?.response
        const hasPrivate = events.some((event) => event.kind === "say" && seats.some((seat) => seat !== actor && !event.seen_by.includes(seat)))
        const lastCall = turn?.calls.at(-1)
        const stopped = lastCall?.finish_reason === "length" ? "Token limit reached"
          : lastCall?.finish_reason === "unparseable_tool_call" ? "Tool arguments were invalid JSON" : null
        const reply = (
          <div className="space-y-2 wrap-break-word" data-slot="message-reply">
            {events.map((event) => {
              const audience = seats.filter((seat) => seat !== actor && event.seen_by.includes(seat))
              const addressed = event.kind === "say" && audience.length < seats.length - 1
              return (
                <div key={event.idx}>
                  {addressed && <p className="mb-1 flex items-center gap-1.5 text-xs text-muted-foreground">
                    <LockKeyhole className="size-3 shrink-0" aria-hidden="true" /> Heard only by {audience.length ? listeners.format(audience.map(name)) : name(actor)}
                  </p>}
                  {hasPrivate && event.kind === "say" && !addressed && <p className="mb-1 text-xs text-muted-foreground">Public reply</p>}
                  {event.kind === "say" ? <Prose text={event.text} small /> : <p className="text-sm text-muted-foreground">{event.text}</p>}
                </div>
              )
            })}
            {unsent && (
              <div>
                <p className="mb-1 text-xs text-muted-foreground">Unsent reply</p>
                <Prose text={unsent} small />
              </div>
            )}
            {stopped && <p className="flex items-center gap-1.5 text-sm text-destructive"><CircleAlert className="size-4 shrink-0" aria-hidden="true" />
              {stopped}{lastCall?.finish_reason === "length" && lastCall.usage?.output_tokens != null && ` · ${lastCall.usage.output_tokens} output tokens`}
            </p>}
            {!events.length && !unsent && !stopped && <p className="text-sm text-muted-foreground">No reply recorded</p>}
          </div>
        )
        return (
          <li key={id}>
            <ChatMessage align={turn ? "start" : "end"}>
              <MessageContent className="gap-1">
                <MessageHeader className={`flex-wrap gap-x-2 ${turn ? "min-h-7 px-0" : ""}`}>
                  <span className="font-semibold text-foreground">{name(actor)}</span>
                  {idx != null && <span>Turn {idx + 1}</span>}
                  {idx != null && findings.length > 0 && <TurnFindings findings={findings} turn={idx} onVerdict={onVerdict} />}
                </MessageHeader>
                {turn && <TurnTrace turn={turn} />}
                {turn ? reply : <Bubble align="end" variant="muted" className="max-w-full sm:max-w-[80%]"><BubbleContent>{reply}</BubbleContent></Bubble>}
              </MessageContent>
            </ChatMessage>
          </li>
        )
      })}
    </ol>
  )
}
