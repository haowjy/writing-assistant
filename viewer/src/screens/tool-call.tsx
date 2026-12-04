import { InlineToolRow } from "@/components/thinking-trace"
import type { ToolCall } from "@/lib/api"

export function ToolCallView({ tool }: { tool: ToolCall; inPopover?: boolean }) {
  return <InlineToolRow tool={tool} isLast />
}
