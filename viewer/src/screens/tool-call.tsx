import { CircleAlert, CircleCheck, CircleHelp, Wrench } from "lucide-react"

import { TraceCollapsible, TraceCollapsibleContent, TraceCollapsibleTrigger, TraceDescription, TraceIcon, TraceLine, TraceTitle } from "@/components/ui/trace"
import type { ToolCall } from "@/lib/api"
import { toolLabel } from "@/lib/view"

export function ToolCallView({ tool, inPopover }: { tool: ToolCall; inPopover: boolean }) {
  const { name, arguments: input, result } = tool
  const args = input && typeof input === "object" ? input as Record<string, unknown> : {}
  const rawRecipients = args.actors ?? args.seats
  const recipients = name === "say_to" && Array.isArray(rawRecipients) ? rawRecipients.join(", ") : ""
  const note = typeof args.path === "string" ? args.path : recipients
  const message = name === "say_to" && typeof args.text === "string" ? args.text : null
  const failed = result?.ok === false
  const success = name === "say_to" ? "Sent" : "Succeeded"
  const status = failed ? "Failed" : result?.ok === true ? success : result ? "Returned" : "No result"
  const Icon = failed ? CircleAlert : result?.ok === true ? CircleCheck : result ? Wrench : CircleHelp
  const code = `rounded-md border bg-muted/40 p-2 font-mono text-xs leading-relaxed whitespace-pre-wrap wrap-anywhere ${inPopover ? "" : "max-h-64 overflow-auto"}`
  return (
    <TraceCollapsible>
      <TraceCollapsibleTrigger className="min-h-7">
        <TraceLine status={failed ? "error" : undefined}>
          <TraceIcon><Icon /></TraceIcon>
          <TraceTitle title={note || name}>{toolLabel(name)}{note && ` · ${note}`}</TraceTitle>
          <TraceDescription className={failed ? "text-destructive" : undefined}>{status}</TraceDescription>
        </TraceLine>
      </TraceCollapsibleTrigger>
      <TraceCollapsibleContent className="space-y-3 text-sm">
        <section className="space-y-1">
          <h4 className="font-medium text-foreground">Input <code className="ml-1 text-xs font-normal text-muted-foreground">{name}</code></h4>
          {recipients && message !== null ? (
            <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 rounded-md border p-2">
              <dt>To</dt><dd className="wrap-anywhere text-foreground">{recipients}</dd>
              <dt>Message</dt><dd className="whitespace-pre-wrap wrap-anywhere text-foreground">{message}</dd>
            </dl>
          ) : <pre className={code}>{typeof input === "string" ? input : JSON.stringify(input, null, 2) ?? "No input recorded."}</pre>}
        </section>
        <section className="space-y-1">
          <h4 className="font-medium text-foreground">Result</h4>
          {result?.error && <p className="text-destructive wrap-anywhere">{result.error}</p>}
          {result?.summary && <pre className={code}>{result.summary}</pre>}
          {result?.text && <pre className={code}>{result.text}</pre>}
          {!result && <p>No result was recorded.</p>}
        </section>
      </TraceCollapsibleContent>
    </TraceCollapsible>
  )
}
