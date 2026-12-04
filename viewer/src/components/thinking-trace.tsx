// Meridian-flow-inspired collapsible thinking stream with minimal inline tool-call rows
// interleaved on a continuous left hairline rail.
import {
  ArrowRightLeft,
  ChevronRight,
  FilePenLine,
  FileText,
  FolderOpen,
  Globe,
  MessageSquare,
  Search,
  Terminal,
  Trash2,
  Wrench,
  type LucideIcon,
} from "lucide-react"
import { useId, useMemo, useState, type ReactNode } from "react"

import type { Call, ToolCall } from "@/lib/api"
import { cn } from "@/lib/utils"
import { toolLabel } from "@/lib/view"
import { MarkdownView } from "@/screens/world/markdown-view"
import { basename, formatCharsCompact } from "@/screens/world/utils"

type TraceStep =
  | { kind: "reasoning"; key: string; callIdx: number; text: string }
  | { kind: "tool"; key: string; callIdx: number; tool: ToolCall }

function toolArgs(tool: ToolCall): Record<string, unknown> {
  if (tool.arguments && typeof tool.arguments === "object" && !Array.isArray(tool.arguments)) {
    return tool.arguments as Record<string, unknown>
  }
  return {}
}

function toolIcon(name: string): LucideIcon {
  switch (name) {
    case "read":
      return FileText
    case "write":
    case "edit":
      return FilePenLine
    case "ls":
      return FolderOpen
    case "grep":
    case "search":
      return Search
    case "web_search":
    case "fetch":
    case "web_fetch":
      return Globe
    case "message":
      return MessageSquare
    case "move":
      return ArrowRightLeft
    case "delete":
      return Trash2
    default:
      return Wrench
  }
}

function toolSummaryParts(tool: ToolCall): { verb: string; target: string | null; path: string | null } {
  const args = toolArgs(tool)
  const path = typeof args.path === "string" ? args.path : null

  switch (tool.name) {
    case "read":
      return { verb: "Read", target: path ? basename(path) : null, path }
    case "write":
      return { verb: "Write", target: path ? basename(path) : null, path }
    case "edit":
      return { verb: "Edit", target: path ? basename(path) : null, path }
    case "delete":
      return { verb: "Delete", target: path ? basename(path) : null, path }
    case "move": {
      const dst = typeof args.dst === "string" ? args.dst : typeof args.to === "string" ? args.to : null
      const from = path ? basename(path) : null
      const target = from && dst ? `${from} → ${basename(dst)}` : from
      return { verb: "Move", target, path: dst ?? path }
    }
    case "ls":
      return { verb: "List workspace", target: path && path !== "." ? path : null, path }
    case "grep": {
      const q = typeof args.pattern === "string" ? args.pattern : typeof args.query === "string" ? args.query : null
      return { verb: "Search", target: q ? `“${q.slice(0, 48)}${q.length > 48 ? "…" : ""}”` : null, path }
    }
    case "web_search": {
      const q = typeof args.query === "string" ? args.query : null
      return { verb: "Web search", target: q ? `“${q.slice(0, 48)}${q.length > 48 ? "…" : ""}”` : null, path: null }
    }
    case "web_fetch":
    case "fetch": {
      const url = typeof args.url === "string" ? args.url : null
      return { verb: "Fetch", target: url ? url.replace(/^https?:\/\//, "").slice(0, 56) : null, path: null }
    }
    case "message": {
      const recipients = Array.isArray(args.actors) ? args.actors.map(String).join(", ") : null
      return { verb: "Message", target: recipients, path: null }
    }
    case "conversation_end":
      return { verb: "End conversation", target: null, path: null }
    default: {
      const hint = path
        ? basename(path)
        : typeof args.query === "string"
          ? args.query.slice(0, 48)
          : null
      return { verb: toolLabel(tool.name), target: hint, path }
    }
  }
}

function buildSteps(calls: Call[]): TraceStep[] {
  const steps: TraceStep[] = []
  for (let ci = 0; ci < calls.length; ci++) {
    const c = calls[ci]
    if (c.reasoning && c.reasoning.trim()) {
      steps.push({
        kind: "reasoning",
        key: `r-${c.call_idx}-${ci}`,
        callIdx: c.call_idx,
        text: c.reasoning.trim(),
      })
    }
    for (let ti = 0; ti < c.tool_calls.length; ti++) {
      steps.push({
        kind: "tool",
        key: `t-${c.call_idx}-${ci}-${ti}`,
        callIdx: c.call_idx,
        tool: c.tool_calls[ti],
      })
    }
  }
  return steps
}

function buildDigest(steps: TraceStep[]): { label: string; failedCount: number } {
  let reasoningChars = 0
  let reads = 0
  let edits = 0
  let searches = 0
  let lists = 0
  let others = 0
  let failedCount = 0

  for (const s of steps) {
    if (s.kind === "reasoning") {
      reasoningChars += s.text.length
      continue
    }
    if (s.tool.result?.ok === false) failedCount += 1
    const n = s.tool.name
    if (n === "read") reads += 1
    else if (n === "write" || n === "edit" || n === "move" || n === "delete") edits += 1
    else if (n === "grep" || n === "web_search" || n === "fetch" || n === "web_fetch") searches += 1
    else if (n === "ls") lists += 1
    else if (n !== "message" && n !== "conversation_end") others += 1
  }

  const clauses: string[] = []
  if (reasoningChars > 0) {
    clauses.push(`Thought (${formatCharsCompact(reasoningChars)})`)
  }
  if (reads > 0) clauses.push(`read ${reads} ${reads === 1 ? "file" : "files"}`)
  if (edits > 0) clauses.push(`edited ${edits} ${edits === 1 ? "file" : "files"}`)
  if (searches > 0) clauses.push(`${searches} ${searches === 1 ? "search" : "searches"}`)
  if (lists > 0 && reads === 0) clauses.push("listed files")
  if (others > 0) clauses.push(`${others} ${others === 1 ? "tool" : "tools"}`)

  if (clauses.length === 0) {
    const totalTools = steps.filter((s) => s.kind === "tool").length
    if (totalTools > 0) clauses.push(`${totalTools} ${totalTools === 1 ? "tool call" : "tool calls"}`)
    else clauses.push("Thinking")
  }

  return { label: clauses.join(" · "), failedCount }
}

function formatJson(value: unknown): string {
  if (typeof value === "string") {
    try {
      return JSON.stringify(JSON.parse(value), null, 2)
    } catch {
      return value
    }
  }
  if (value === null || value === undefined) return ""
  try {
    return JSON.stringify(value, null, 2)
  } catch {
    return String(value)
  }
}

export function ThinkingTrace({
  calls,
  defaultOpen = false,
  forceOpen,
  editedPaths = [],
  onSelectFile,
  onInspectCall,
  className,
}: {
  calls: Call[]
  defaultOpen?: boolean
  forceOpen?: boolean
  editedPaths?: string[]
  onSelectFile?: (path: string) => void
  onInspectCall?: (callIdx: number) => void
  className?: string
}) {
  const steps = useMemo(() => buildSteps(calls), [calls])
  const digest = useMemo(() => buildDigest(steps), [steps])

  const [override, setOverride] = useState<{ forForce: boolean | undefined; open: boolean } | null>(null)
  const open = override && override.forForce === forceOpen ? override.open : Boolean(forceOpen ?? defaultOpen)
  const panelId = useId()

  if (steps.length === 0 && editedPaths.length === 0) return null

  const toggle = () => {
    setOverride({ forForce: forceOpen, open: !open })
  }

  return (
    <div className={cn("min-w-0", className)} data-thinking-trace>
      <div className="flex flex-wrap items-center gap-2">
        {steps.length > 0 && (
          <button
            type="button"
            onClick={toggle}
            aria-expanded={open}
            aria-controls={panelId}
            className="group inline-flex min-h-6 max-w-full min-w-0 items-center gap-1.5 rounded-md px-1 py-0.5 text-left text-xs text-muted-foreground transition-colors hover:bg-muted/60 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50 focus-visible:outline-none"
          >
            <ChevronRight
              className={cn(
                "size-3 shrink-0 text-muted-foreground/80 transition-transform duration-150",
                open && "rotate-90",
              )}
              aria-hidden="true"
            />
            <span className="min-w-0 truncate font-medium">{digest.label}</span>
            {digest.failedCount > 0 && (
              <span className="inline-flex shrink-0 items-center gap-1 text-[11px] text-destructive">
                <span className="size-1.5 rounded-full bg-destructive" aria-hidden="true" />
                {digest.failedCount} failed
              </span>
            )}
          </button>
        )}

        {editedPaths.length > 0 && (
          <span className="inline-flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] text-muted-foreground">Changed</span>
            {editedPaths.map((p) => (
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

      {steps.length > 0 && (
        <div
          id={panelId}
          aria-hidden={!open}
          className={cn(
            "grid transition-[grid-template-rows] duration-200 ease-out",
            open ? "grid-rows-[1fr]" : "grid-rows-[0fr]",
          )}
        >
          <div className="min-w-0 overflow-hidden">
            {open && (
              <div className="mt-1.5 space-y-0.5 pl-0.5">
                {steps.map((step, idx) => {
                  const isLast = idx === steps.length - 1
                  if (step.kind === "reasoning") {
                    return (
                      <RailRow key={step.key} quietIcon isLast={isLast}>
                        <div className="py-0.5 text-xs italic text-muted-foreground">
                          <MarkdownView content={step.text} variant="compact" />
                        </div>
                      </RailRow>
                    )
                  }
                  return (
                    <InlineToolRow
                      key={step.key}
                      tool={step.tool}
                      callIdx={step.callIdx}
                      isLast={isLast}
                      onSelectFile={onSelectFile}
                      onInspectCall={onInspectCall}
                    />
                  )
                })}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}

function RailRow({
  Icon,
  quietIcon = false,
  isLast = false,
  error = false,
  children,
}: {
  Icon?: LucideIcon
  quietIcon?: boolean
  isLast?: boolean
  error?: boolean
  children: ReactNode
}) {
  return (
    <div className="flex items-stretch gap-2" data-activity-row>
      {quietIcon ? (
        <div className="flex w-[19px] shrink-0 flex-col items-center" aria-hidden="true">
          <span className={cn("w-px flex-1 bg-border", isLast && "opacity-60")} />
        </div>
      ) : (
        <div className="flex w-[19px] shrink-0 flex-col items-center pt-0.5" aria-hidden="true">
          <span
            className={cn(
              "grid size-[19px] shrink-0 place-items-center rounded-md",
              error ? "bg-destructive/12 text-destructive" : "bg-muted text-muted-foreground",
            )}
          >
            {Icon && <Icon className="size-3" />}
          </span>
          {!isLast && <span className="mt-0.5 w-px flex-1 bg-border" />}
        </div>
      )}
      <div className="min-w-0 flex-1 pb-1">{children}</div>
    </div>
  )
}

export function InlineToolRow({
  tool,
  callIdx,
  isLast = false,
  onSelectFile,
  onInspectCall,
}: {
  tool: ToolCall
  callIdx?: number
  isLast?: boolean
  onSelectFile?: (path: string) => void
  onInspectCall?: (callIdx: number) => void
}) {
  const [open, setOpen] = useState(false)
  const [hasOpened, setHasOpened] = useState(false)
  const panelId = useId()

  const Icon = toolIcon(tool.name)
  const { verb, target, path } = toolSummaryParts(tool)
  const failed = tool.result?.ok === false
  const args = toolArgs(tool)
  const isMessage = tool.name === "message" && typeof args.text === "string"
  const recipients = tool.name === "message" && Array.isArray(args.actors) ? args.actors.map(String).join(", ") : ""

  const toggle = () => {
    setOpen((prev) => {
      if (!prev) setHasOpened(true)
      return !prev
    })
  }

  return (
    <RailRow Icon={Icon} isLast={isLast} error={failed}>
      <div className="min-w-0">
        <button
          type="button"
          onClick={toggle}
          aria-expanded={open}
          aria-controls={panelId}
          className="group -mx-1 flex max-w-full min-w-0 items-center gap-1.5 rounded-md px-1 py-0.5 text-left text-xs transition-colors hover:bg-muted/60 focus-visible:ring-2 focus-visible:ring-ring/50 focus-visible:outline-none"
        >
          <ChevronRight
            className={cn(
              "size-3 shrink-0 text-muted-foreground/70 transition-transform duration-150",
              open && "rotate-90",
            )}
            aria-hidden="true"
          />
          <span className={cn("shrink-0 font-medium", failed ? "text-destructive" : "text-foreground/85")}>
            {verb}
          </span>
          {target && (
            <span
              className="min-w-0 truncate font-mono text-[11px] text-muted-foreground"
              title={path ?? target}
            >
              {target}
            </span>
          )}
          {failed && (
            <span
              className="size-1.5 shrink-0 rounded-full bg-destructive"
              role="img"
              aria-label="Failed"
            />
          )}
        </button>

        <div
          id={panelId}
          aria-hidden={!open}
          className={cn(
            "grid transition-[grid-template-rows] duration-150 ease-out",
            open ? "grid-rows-[1fr]" : "grid-rows-[0fr]",
          )}
        >
          <div className="min-w-0 overflow-hidden">
            {hasOpened && (
              <div className="mt-1.5 space-y-2 rounded-md border bg-muted/25 p-2.5 text-xs">
                <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted-foreground">
                  <code className="font-mono text-foreground/85">{tool.name}</code>
                  {tool.result?.ok === false && <span className="text-destructive">Failed</span>}
                  {tool.result?.ok === true && <span>OK</span>}
                  <div className="ml-auto flex items-center gap-2">
                    {path && onSelectFile && (
                      <button
                        type="button"
                        onClick={() => onSelectFile(path)}
                        className="font-mono text-[11px] text-foreground/80 underline underline-offset-2 hover:text-foreground"
                      >
                        Open file
                      </button>
                    )}
                    {callIdx !== undefined && onInspectCall && (
                      <button
                        type="button"
                        onClick={() => onInspectCall(callIdx)}
                        className="inline-flex items-center gap-1 font-mono text-[11px] text-muted-foreground underline underline-offset-2 hover:text-foreground"
                      >
                        <Terminal className="size-2.5" aria-hidden="true" />
                        Call #{callIdx + 1}
                      </button>
                    )}
                  </div>
                </div>

                {isMessage ? (
                  <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 rounded border bg-background/70 p-2 text-xs">
                    {recipients && (
                      <>
                        <dt className="text-muted-foreground">To</dt>
                        <dd className="wrap-anywhere text-foreground">{recipients}</dd>
                      </>
                    )}
                    <dt className="text-muted-foreground">Text</dt>
                    <dd className="whitespace-pre-wrap wrap-anywhere text-foreground">{String(args.text)}</dd>
                  </dl>
                ) : (
                  <div className="space-y-1">
                    <div className="text-[11px] font-medium text-muted-foreground">Arguments</div>
                    <pre className="max-h-48 overflow-auto rounded border bg-background/70 p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-anywhere text-foreground/90">
                      {formatJson(tool.arguments) || "{}"}
                    </pre>
                  </div>
                )}

                <div className="space-y-1">
                  <div className="text-[11px] font-medium text-muted-foreground">Result</div>
                  {tool.result?.error && (
                    <p className="font-mono text-[11px] text-destructive wrap-anywhere">{tool.result.error}</p>
                  )}
                  {tool.result?.summary && (
                    <pre className="max-h-48 overflow-auto rounded border bg-background/70 p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-anywhere text-muted-foreground">
                      {tool.result.summary}
                    </pre>
                  )}
                  {tool.result?.text && (
                    <pre className="max-h-56 overflow-auto rounded border bg-background/70 p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-anywhere text-foreground/85">
                      {tool.result.text}
                    </pre>
                  )}
                  {!tool.result && (
                    <p className="text-[11px] text-muted-foreground">No result recorded.</p>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </RailRow>
  )
}
