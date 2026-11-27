import { Info, LockKeyhole } from "lucide-react"
import { Popover } from "radix-ui"
import { useState } from "react"

import { Button } from "@/components/ui/button"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import type { Episode, EventView, Judgment, Turn } from "@/lib/api"
import { readable } from "@/lib/view"
import { CallView, Prose } from "@/screens/task"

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
  return (
    <ol aria-label="Conversation transcript" className="space-y-5">
      {thread.map(({ id, actor, events, turn }) => {
        const subject = ep.actors[actor] === "subject"
        const idx = turn?.turn_idx
        const findings = idx == null ? [] : (ep.judgments ?? []).filter((finding) =>
          (!finding.seat || finding.seat === actor) &&
          ((typeof finding.covers === "object" && finding.covers.turn === idx) || finding.turn_cites?.some((cite) => cite.turn === idx)))
        const unsent = events.some((event) => event.kind === "say") ? undefined : turn?.calls.at(-1)?.response
        const hasPrivate = events.some((event) => event.kind === "say" && seats.some((seat) => seat !== actor && !event.seen_by.includes(seat)))
        return (
          <li key={id} className={`flex min-w-0 ${subject ? "justify-end" : ""}`}>
            <div className="min-w-0 w-fit max-w-full sm:max-w-[88%]">
              <header className="mb-1 flex min-h-7 flex-wrap items-center gap-x-2 text-sm">
                <span className="font-semibold">{readable(actor)}</span>
                {idx != null && <span className="text-xs text-muted-foreground">Turn {idx + 1}</span>}
                {idx != null && findings.length > 0 && <TurnFindings findings={findings} turn={idx} onVerdict={onVerdict} />}
              </header>
              <div className={`space-y-3 break-words rounded-xl border px-4 py-3 ${subject ? "border-transparent bg-muted" : "bg-card"}`}>
                {events.map((event) => {
                  const audience = seats.filter((seat) => seat !== actor && event.seen_by.includes(seat))
                  const addressed = event.kind === "say" && audience.length < seats.length - 1
                  return (
                    <div key={event.idx}>
                      {addressed && <p className="mb-1 flex items-center gap-1.5 text-xs text-muted-foreground">
                        <LockKeyhole className="size-3" aria-hidden="true" /> Private to {audience.length ? audience.map(readable).join(", ") : readable(actor)}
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
                {!events.length && !unsent && <p className="text-sm text-muted-foreground">No reply recorded</p>}
              </div>
              {!!turn?.calls.length && (
                <details className="mt-1">
                  <summary className="w-fit cursor-pointer rounded px-1 py-1 text-xs text-muted-foreground hover:text-foreground">Model activity</summary>
                  <div className="mt-2 space-y-3 break-words">
                    {turn.calls.map((call, i) => <CallView key={i} call={call} n={i + 1} />)}
                  </div>
                </details>
              )}
            </div>
          </li>
        )
      })}
    </ol>
  )
}
