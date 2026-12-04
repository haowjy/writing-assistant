import { PanelLeftClose, PanelLeftOpen } from "lucide-react"
import { createContext, useContext, type ReactNode } from "react"

import { Button } from "@/components/ui/button"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"

/** Whether World Detail's section nav is hidden; owned by WorldScreen, toggled from the world bar. */
export const WorldNav = createContext<{ collapsed: boolean; toggle: () => void } | null>(null)

/** Breadcrumbs and controls scoped to the current world or rollout. */
export function WorldTopBar({ left, right }: { left: ReactNode; right?: ReactNode }) {
  const nav = useContext(WorldNav)
  return (
    <header className="flex min-h-11 shrink-0 flex-wrap items-center gap-x-2 border-b bg-background px-3">
      <div className="flex min-w-0 flex-1 items-center gap-2 overflow-hidden">
        {nav && (
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                variant="ghost"
                size="icon-xs"
                className="size-7 shrink-0 text-muted-foreground"
                onClick={nav.toggle}
                aria-label={nav.collapsed ? "Show world sections" : "Hide world sections"}
                aria-expanded={!nav.collapsed}
              >
                {nav.collapsed ? <PanelLeftOpen className="size-4" /> : <PanelLeftClose className="size-4" />}
              </Button>
            </TooltipTrigger>
            <TooltipContent>{nav.collapsed ? "Show world sections ([)" : "Hide world sections ([)"}</TooltipContent>
          </Tooltip>
        )}
        {left}
      </div>
      {right && <div className="flex min-w-0 flex-wrap items-center gap-1.5">{right}</div>}
    </header>
  )
}
