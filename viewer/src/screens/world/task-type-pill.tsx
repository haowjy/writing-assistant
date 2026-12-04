import { Info } from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import type { WorldSituation } from "@/lib/api"
import { readable } from "@/lib/view"
import { TASK_KIND_INFO } from "@/screens/world/utils"

/** Task Type pill; clicking or pressing Enter opens what the task tests and its rubrics. */
export function TaskTypePill({
  situation,
}: {
  situation: Pick<WorldSituation, "kind" | "rubrics">
}) {
  const info = TASK_KIND_INFO[situation.kind]
  const label = info?.label ?? readable(situation.kind)

  return (
    <Popover>
      <PopoverTrigger asChild>
        <button
          type="button"
          onClick={(e) => e.stopPropagation()}
          className="inline-flex h-5 shrink-0 cursor-pointer items-center gap-1 rounded-md border border-border/80 bg-muted/60 px-2 text-[11px] font-medium text-foreground/85 transition-colors hover:border-foreground/30 hover:bg-muted hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
          aria-label={`Task type: ${label}`}
        >
          {label}
          <Info className="size-3 text-muted-foreground" aria-hidden="true" />
        </button>
      </PopoverTrigger>
      <PopoverContent
        align="start"
        sideOffset={6}
        onClick={(e) => e.stopPropagation()}
        className="w-80 space-y-2 p-3.5 text-xs"
      >
        <div className="font-semibold text-foreground">{label}</div>
        {info && <p className="leading-relaxed text-muted-foreground">{info.summary}</p>}
        {situation.rubrics.length > 0 && (
          <div className="space-y-1 border-t pt-2">
            <div className="text-[10px] font-medium tracking-wide text-muted-foreground uppercase">Rubrics</div>
            <div className="flex flex-wrap gap-1">
              {situation.rubrics.map((rubric) => (
                <Badge key={rubric} variant="secondary" className="h-4.5 px-1.5 text-[10px] font-normal">
                  {readable(rubric)}
                </Badge>
              ))}
            </div>
          </div>
        )}
      </PopoverContent>
    </Popover>
  )
}
