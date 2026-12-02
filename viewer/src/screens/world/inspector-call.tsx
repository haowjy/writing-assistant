import { useQuery } from "@tanstack/react-query"
import { AlertCircle, Check, ChevronDown, Copy, Terminal } from "lucide-react"
import { useMemo, useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { callQuery, type Episode, type RawCallMessage } from "@/lib/api"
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

function roleBadgeClass(role: string): string {
  if (role === "system") return "border-border bg-muted text-foreground"
  if (role === "user") return "border-blue-500/30 bg-blue-500/10 text-blue-700 dark:text-blue-400"
  if (role === "assistant") return "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400"
  if (role === "tool") return "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-400"
  return "border-border bg-muted text-muted-foreground"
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
    ...callQuery(worldName, epId, activeIdx ?? 0),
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
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
                  Request messages
                </h3>
                <span className="font-mono text-xs text-muted-foreground tabular-nums">
                  {data.messages.length}
                </span>
              </div>
              <ol className="space-y-2">
                {data.messages.map((msg, i) => (
                  <RawMessageCard key={i} index={i} message={msg} />
                ))}
              </ol>
            </div>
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
        <div className="rounded-md border bg-card text-xs">
          <button
            type="button"
            onClick={() => setShowReasoning((v) => !v)}
            className="flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left text-[11px] font-medium text-muted-foreground hover:text-foreground"
          >
            <span>Reasoning ({formatCharsCompact(reasoning.length)} chars)</span>
            <ChevronDown
              className={`size-3.5 transition-transform ${showReasoning ? "rotate-180" : ""}`}
              aria-hidden="true"
            />
          </button>
          {showReasoning && (
            <pre className="max-h-72 overflow-auto border-t p-2.5 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word text-muted-foreground">
              {reasoning}
            </pre>
          )}
        </div>
      )}
    </div>
  )
}

function RawMessageCard({ index, message }: { index: number; message: RawCallMessage }) {
  const body = messageText(message.content)
  const isLong = body.length > 500
  const [expanded, setExpanded] = useState(!isLong)
  const toolCalls = Array.isArray(message.tool_calls) ? message.tool_calls : []

  return (
    <li className="rounded-md border bg-card text-xs">
      <div className="flex items-center gap-2 border-b bg-muted/20 px-2.5 py-1.5">
        <span className="font-mono text-[10px] text-muted-foreground tabular-nums">#{index}</span>
        <Badge variant="outline" className={`h-4 px-1.5 font-mono text-[10px] ${roleBadgeClass(message.role)}`}>
          {message.role}
        </Badge>
        {message.name && <span className="font-mono text-[11px] text-muted-foreground">{message.name}</span>}
        {message.tool_call_id && (
          <span className="truncate font-mono text-[10px] text-muted-foreground">
            id:{message.tool_call_id}
          </span>
        )}
        <span className="ml-auto font-mono text-[10px] text-muted-foreground tabular-nums">
          {body.length.toLocaleString("en")} chars
        </span>
        {isLong && (
          <button
            type="button"
            onClick={() => setExpanded((e) => !e)}
            className="inline-flex items-center gap-0.5 text-[11px] font-medium text-muted-foreground hover:text-foreground"
          >
            <ChevronDown
              className={`size-3 transition-transform ${expanded ? "rotate-180" : ""}`}
              aria-hidden="true"
            />
            {expanded ? "Collapse" : "Expand"}
          </button>
        )}
      </div>

      <div className="space-y-2 p-2.5">
        {body ? (
          <pre
            className={`font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word ${
              expanded ? "" : "line-clamp-5 text-muted-foreground"
            }`}
          >
            {body}
          </pre>
        ) : (
          !toolCalls.length && <span className="text-[11px] text-muted-foreground">(empty content)</span>
        )}

        {toolCalls.length > 0 && (
          <div className="space-y-1 border-t pt-2">
            <div className="font-mono text-[10px] text-muted-foreground uppercase">
              tool_calls ({toolCalls.length})
            </div>
            <pre className="max-h-56 overflow-auto rounded bg-muted/40 p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-break-word">
              {JSON.stringify(toolCalls, null, 2)}
            </pre>
          </div>
        )}
      </div>
    </li>
  )
}
