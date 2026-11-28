import { Info } from "lucide-react"
import { Popover as PopoverPrimitive } from "radix-ui"
import { useRef, useState } from "react"

import { Badge } from "@/components/ui/badge"
import type { WorldSituation } from "@/lib/api"
import { readable } from "@/lib/view"
import { taskTypeInfo } from "@/screens/world/utils"

/** Task Type pill with hover + click popover explaining what the task tests and its rubrics. */
export function TaskTypePill({
  situation,
}: {
  situation: Pick<WorldSituation, "name" | "kind" | "task_type" | "rubrics">
}) {
  const info = taskTypeInfo(situation)
  const [open, setOpen] = useState(false)
  const [pinned, setPinned] = useState(false)
  const closeTimer = useRef<number | null>(null)

  const clearTimer = () => {
    if (closeTimer.current !== null) {
      window.clearTimeout(closeTimer.current)
      closeTimer.current = null
    }
  }

  const handleMouseEnter = () => {
    clearTimer()
    setOpen(true)
  }

  const handleMouseLeave = () => {
    if (pinned) return
    clearTimer()
    closeTimer.current = window.setTimeout(() => setOpen(false), 120)
  }

  const handleOpenChange = (next: boolean) => {
    setOpen(next)
    if (!next) setPinned(false)
  }

  return (
    <PopoverPrimitive.Root open={open} onOpenChange={handleOpenChange}>
      <PopoverPrimitive.Trigger asChild>
        <button
          type="button"
          onMouseEnter={handleMouseEnter}
          onMouseLeave={handleMouseLeave}
          onClick={(e) => {
            e.preventDefault()
            e.stopPropagation()
            clearTimer()
            if (pinned) {
              setPinned(false)
              setOpen(false)
            } else {
              setPinned(true)
              setOpen(true)
            }
          }}
          className="inline-flex h-5 shrink-0 items-center gap-1 rounded-md border border-border/80 bg-muted/60 px-2 text-[11px] font-medium text-foreground/85 transition-colors hover:border-foreground/30 hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          aria-label={`Task type: ${info.label}`}
        >
          <span>{info.label}</span>
          <Info className="size-3 text-muted-foreground" aria-hidden="true" />
        </button>
      </PopoverPrimitive.Trigger>
      <PopoverPrimitive.Portal>
        <PopoverPrimitive.Content
          align="start"
          sideOffset={6}
          onMouseEnter={handleMouseEnter}
          onMouseLeave={handleMouseLeave}
          style={{ backgroundColor: "var(--popover)" }}
          className="relative z-50 w-80 rounded-lg border border-border bg-popover p-3.5 text-xs text-popover-foreground shadow-lg ring-1 ring-foreground/10 outline-none"
        >
          <div className="space-y-2">
            <div className="flex items-baseline justify-between gap-2">
              <span className="font-semibold text-foreground">{info.label}</span>
              <span className="font-mono text-[10px] text-muted-foreground">{info.slug}</span>
            </div>
            <p className="leading-relaxed text-muted-foreground">{info.summary}</p>
            {situation.rubrics.length > 0 && (
              <div className="space-y-1 border-t pt-2">
                <div className="text-[10px] font-medium tracking-wide text-muted-foreground uppercase">
                  Rubrics
                </div>
                <div className="flex flex-wrap gap-1">
                  {situation.rubrics.map((rubric) => (
                    <Badge
                      key={rubric}
                      variant="secondary"
                      className="h-4.5 px-1.5 font-mono text-[10px] font-normal"
                    >
                      {readable(rubric)}
                    </Badge>
                  ))}
                </div>
              </div>
            )}
          </div>
        </PopoverPrimitive.Content>
      </PopoverPrimitive.Portal>
    </PopoverPrimitive.Root>
  )
}
