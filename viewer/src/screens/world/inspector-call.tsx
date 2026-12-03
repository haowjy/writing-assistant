import { useQuery } from "@tanstack/react-query"
import { AlertCircle, Check, ChevronDown, Copy, Terminal } from "lucide-react"
import { useMemo, useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Toggle } from "@/components/ui/toggle"
import { callQuery, type Episode, type RawCallPart } from "@/lib/api"
import {
  actorName,
  finishReasonBadgeClass,
  formatCharsCompact,
  formatErrorValue,
  formatTokens,
} from "@/screens/world/utils"

function messageText(content: unknown): string {
  if (content === null || content === undefined) return ""
  if (typeof content === "string") return content
  try {
    return JSON.stringify(content, null, 2)
  } catch {
    return String(content)
  }
}

const partLabels: Record<string, string> = {
  "system-prompt": "System",
  "user-prompt": "User",
  "tool-return": "Tool result",
  "retry-prompt": "Retry",
  "tool-call": "Tool call",
  text: "Reply",
  thinking: "Reasoning",
}

export function InspectorCall({
  worldName,
  epId,
  episode,
  selectedCallIdx,
  onSelectCallIdx,
}: {
  worldName: string
  epId: string
  episode: Episode
  selectedCallIdx: number | null
  onSelectCallIdx: (idx: number) => void
}) {
  const [copiedJson, setCopiedJson] = useState(false)
  const [fullContext, setFullContext] = useState(false)

  const allCalls = useMemo(() => {
    const out: { call_idx: number; actor: string; turn_idx: number | null; finish_reason: string | null }[] = []
    for (const turn of episode.turns) {
      for (const c of turn.calls) {
        out.push({
          call_idx: c.call_idx,
          actor: c.actor,
          turn_idx: turn.turn_idx,
          finish_reason: c.finish_reason,
        })
      }
    }
    return out.sort((a, b) => a.call_idx - b.call_idx)
  }, [episode.turns])

  const activeIdx = selectedCallIdx ?? allCalls[0]?.call_idx ?? null

  const { data, isPending, error } = useQuery({
    ...callQuery(worldName, epId, activeIdx ?? 0, fullContext),
    enabled: activeIdx !== null,
  })

  const copyRawJson = () => {
    if (!data) return
    void navigator.clipboard.writeText(JSON.stringify(data, null, 2)).then(() => {
      setCopiedJson(true)
      window.setTimeout(() => setCopiedJson(false), 1500)
    })
  }

  if (allCalls.length === 0) {
    return <div className="p-4 text-xs text-muted-foreground">No model calls recorded in this rollout.</div>
  }

  const extError = data?.ext?.error
  const served = typeof data?.ext?.served === "string" ? data.ext.served : null

  return (
    <div className="flex h-full min-h-0 flex-col">
      {/* Call picker bar */}
      <div className="flex items-center gap-2 border-b bg-muted/20 px-3 py-2">
        <Select
          value={activeIdx !== null ? String(activeIdx) : ""}
          onValueChange={(v) => onSelectCallIdx(Number(v))}
        >
          <SelectTrigger size="sm" className="h-7 min-w-0 flex-1 font-mono text-xs" aria-label="Model call">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {allCalls.map((c) => (
              <SelectItem key={c.call_idx} value={String(c.call_idx)} className="font-mono text-xs">
                Call {c.call_idx + 1} · {actorName(c.actor, episode.actor_names)}
                {c.turn_idx !== null ? ` (Turn ${c.turn_idx + 1})` : ""}
                {c.finish_reason ? ` · ${c.finish_reason}` : ""}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>

        <Toggle
          variant="outline"
          size="sm"
          className="h-7 px-2 text-xs"
          pressed={fullContext}
          disabled={activeIdx === null}
          onPressedChange={setFullContext}
          title="Load the full replayed message history sent to the model on this call"
        >
          Full context
        </Toggle>

        <Button
          variant="outline"
          size="xs"
          disabled={!data}
          onClick={copyRawJson}
        >
          {copiedJson ? <Check className="size-3 text-emerald-600" /> : <Copy className="size-3" />}
          Copy JSON
        </Button>
      </div>

      <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-3">
        {error ? (
          <div className="rounded-md border border-destructive/30 bg-destructive/10 p-3 text-xs text-destructive">
            {String(error.message)}
          </div>
        ) : isPending || !data ? (
          <div className="space-y-2.5">
            <Skeleton className="h-14 w-full" />
            <Skeleton className="h-40 w-full" />
            <Skeleton className="h-40 w-full" />
          </div>
        ) : (
          <>
            {/* Call metadata */}
            <div className="space-y-2 rounded-md border bg-muted/20 p-2.5 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono font-semibold text-foreground">{data.endpoint}</span>
                {data.finish_reason && (
                  <Badge
                    variant="outline"
                    className={`h-4 px-1.5 font-mono text-[10px] ${finishReasonBadgeClass(data.finish_reason)}`}
                  >
                    {data.finish_reason}
                  </Badge>
                )}
                <span className="ml-auto font-mono text-[11px] text-muted-foreground tabular-nums">
                  {formatTokens(data.usage?.input_tokens)} in → {formatTokens(data.usage?.output_tokens)} out
                </span>
              </div>
              {served && (
                <div className="truncate font-mono text-[11px] text-muted-foreground">
                  served: {served}
                </div>
              )}
              {data.tools_advertised.length > 0 && (
                <div className="flex flex-wrap items-center gap-1 pt-0.5">
                  <Terminal className="mr-0.5 size-3 text-muted-foreground" aria-hidden="true" />
                  {data.tools_advertised.map((tool) => (
                    <Badge key={tool} variant="secondary" className="h-4 px-1.5 font-mono text-[10px] font-normal">
                      {tool}
                    </Badge>
                  ))}
                </div>
              )}
            </div>

            {extError !== undefined && extError !== null && (
              <div className="flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 p-2.5 text-xs text-destructive">
                <AlertCircle className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
                <pre className="min-w-0 flex-1 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word">
                  {formatErrorValue(extError)}
                </pre>
              </div>
            )}

            {/* Model output (tool calls, assistant text, reasoning) */}
            {(data.tool_calls.length > 0 || Boolean(data.response?.trim()) || Boolean(data.reasoning?.trim())) && (
              <ModelOutputSection
                finishReason={data.finish_reason}
                response={data.response}
                reasoning={data.reasoning}
                toolCalls={data.tool_calls}
              />
            )}

            {/* Exact messages sent */}
            {(() => {
              const messages = fullContext && data.context ? data.context : data.request
              const parts = messages.flatMap((message) => message.parts)
              return (
                <div className="space-y-2">
                  <div className="flex items-center justify-between">
                    <h3 className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
                      {fullContext && data.context ? "Full context" : "Added in this call"}
                    </h3>
                    <span className="font-mono text-xs text-muted-foreground tabular-nums">
                      {parts.length}
                    </span>
                  </div>
                  <ol className="space-y-2">
                    {parts.map((part, i) => (
                      <RawPartCard key={i} part={part} />
                    ))}
                  </ol>
                </div>
              )
            })()}
            {data.history !== null && (
              <Collapsible className="group/hist">
                <CollapsibleTrigger className="inline-flex items-center gap-1.5 text-xs font-medium text-muted-foreground hover:text-foreground">
                  <ChevronDown
                    className="size-3.5 -rotate-90 transition-transform group-data-[state=open]/hist:rotate-0"
                    aria-hidden="true"
                  />
                  <span>Compacted history</span>
                </CollapsibleTrigger>
                <CollapsibleContent>
                  <ol className="mt-2 space-y-2">
                    {data.history.flatMap((message) => message.parts).map((part, i) => (
                      <RawPartCard key={i} part={part} />
                    ))}
                  </ol>
                </CollapsibleContent>
              </Collapsible>
            )}
          </>
        )}
      </div>
    </div>
  )
}

function formatToolArgs(args: unknown): string {
  if (typeof args === "string") {
    try {
      return JSON.stringify(JSON.parse(args), null, 2)
    } catch {
      return args
    }
  }
  return messageText(args)
}

function ModelOutputSection({
  finishReason,
  response,
  reasoning,
  toolCalls,
}: {
  finishReason: string | null
  response: string
  reasoning: string | null
  toolCalls: { id?: string; name?: string; arguments?: unknown }[]
}) {
  const [showReasoning, setShowReasoning] = useState(
    finishReason === "length" && !response.trim() && toolCalls.length === 0,
  )

  return (
    <div className="space-y-2">
      <h3 className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
        Model output
      </h3>

      {toolCalls.length > 0 && (
        <div className="space-y-1.5">
          {toolCalls.map((tc, i) => (
            <div key={tc.id ?? i} className="rounded-md border bg-card text-xs">
              <div className="flex items-center justify-between gap-2 border-b bg-muted/20 px-2.5 py-1.5">
                <span className="font-mono font-medium text-foreground">
                  {tc.name || "tool_call"}
                </span>
                {finishReason === "length" && (
                  <Badge variant="outline" className="h-4 border-amber-500/30 bg-amber-500/10 px-1.5 font-mono text-[10px] text-amber-700 dark:text-amber-400">
                    cut off
                  </Badge>
                )}
              </div>
              <pre className="max-h-72 overflow-auto p-2.5 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word text-foreground/90">
                {formatToolArgs(tc.arguments) || "(empty arguments)"}
              </pre>
            </div>
          ))}
        </div>
      )}

      {response.trim() && (
        <div className="rounded-md border bg-card text-xs">
          <div className="border-b bg-muted/20 px-2.5 py-1.5 text-[11px] font-medium text-muted-foreground">
            Assistant reply ({formatCharsCompact(response.length)} chars)
          </div>
          <pre className="max-h-72 overflow-auto p-2.5 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word text-foreground/90">
            {response}
          </pre>
        </div>
      )}

      {reasoning?.trim() && (
        <Collapsible
          open={showReasoning}
          onOpenChange={setShowReasoning}
          className="rounded-md border bg-card text-xs"
        >
          <CollapsibleTrigger className="flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left text-[11px] font-medium text-muted-foreground hover:text-foreground">
            <span>Reasoning ({formatCharsCompact(reasoning.length)} chars)</span>
            <ChevronDown
              className={`size-3.5 transition-transform ${showReasoning ? "rotate-180" : ""}`}
              aria-hidden="true"
            />
          </CollapsibleTrigger>
          <CollapsibleContent>
            <pre className="max-h-72 overflow-auto border-t p-2.5 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word text-muted-foreground">
              {reasoning}
            </pre>
          </CollapsibleContent>
        </Collapsible>
      )}
    </div>
  )
}

function RawPartCard({ part }: { part: RawCallPart }) {
  const body = messageText(part.content ?? part.args)
  return (
    <li className="rounded-md border bg-card text-xs">
      <div className="flex items-center gap-2 border-b bg-muted/20 px-2.5 py-1.5">
        <Badge variant="outline" className="h-4 px-1.5 text-[10px]">
          {partLabels[part.part_kind] ?? part.part_kind}
        </Badge>
        {part.tool_name && <span className="font-mono text-[11px]">{part.tool_name}</span>}
      </div>
      <pre className="max-h-72 overflow-auto p-2.5 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word">
        {body || "(empty content)"}
      </pre>
    </li>
  )
}
