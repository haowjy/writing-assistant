import { useQuery } from "@tanstack/react-query"
import { Link } from "@tanstack/react-router"
import { Layers, LayoutGrid, Moon, Search, Sun } from "lucide-react"
import type { ReactNode } from "react"

import { Button } from "@/components/ui/button"
import { Kbd } from "@/components/ui/kbd"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { runsQuery } from "@/lib/api"
import { useTheme } from "@/lib/theme"
import { openWorldJump } from "@/screens/world/utils"

/** Slim 44px top bar shared by Summary Dashboard, World View, Rollout View, and Compare View. */
export function WorldTopBar({
  left,
  right,
  showSummaryLink = true,
  showLegacyLink = false,
}: {
  left: ReactNode
  right?: ReactNode
  showSummaryLink?: boolean
  showLegacyLink?: boolean
}) {
  const { resolved, set } = useTheme()
  const { data: runs = [] } = useQuery({ ...runsQuery, enabled: showLegacyLink })
  const firstRun = showLegacyLink ? runs.find((r) => r.suite && r.split) : undefined

  return (
    <header className="sticky top-0 z-20 flex h-11 shrink-0 items-center gap-2 border-b bg-background/95 px-3 backdrop-blur supports-backdrop-filter:bg-background/80">
      <div className="flex min-w-0 flex-1 items-center gap-2">
        {showSummaryLink && (
          <>
            <Link
              to="/"
              className="inline-flex h-7 shrink-0 items-center gap-1.5 rounded-md px-2 text-xs font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
              aria-label="Summary dashboard"
            >
              <LayoutGrid className="size-3.5" aria-hidden="true" />
              <span className="hidden sm:inline">Summary</span>
            </Link>
            <span className="text-muted-foreground/40 select-none" aria-hidden="true">
              /
            </span>
          </>
        )}
        {left}
      </div>

      <div className="flex shrink-0 items-center gap-1.5">
        {right}

        {firstRun && (
          <Link
            to="/$suite/$split"
            params={{ suite: firstRun.suite!, split: firstRun.split! }}
            className="inline-flex h-7 items-center gap-1 rounded-md px-2 text-xs text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
          >
            <Layers className="size-3.5" aria-hidden="true" />
            <span className="hidden sm:inline">Legacy runs</span>
          </Link>
        )}

        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              variant="outline"
              size="xs"
              className="h-7 gap-1.5 px-2 text-muted-foreground"
              onClick={openWorldJump}
              aria-label="Jump to world, situation, rollout, or run (Ctrl+K)"
            >
              <Search className="size-3" aria-hidden="true" />
              <Kbd className="hidden sm:inline-flex">Ctrl K</Kbd>
            </Button>
          </TooltipTrigger>
          <TooltipContent>Jump to… (Ctrl+K)</TooltipContent>
        </Tooltip>

        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              variant="ghost"
              size="icon-sm"
              className="size-7 text-muted-foreground hover:text-foreground"
              onClick={() => set(resolved === "dark" ? "light" : "dark")}
              aria-label={resolved === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            >
              {resolved === "dark" ? <Sun className="size-3.5" /> : <Moon className="size-3.5" />}
            </Button>
          </TooltipTrigger>
          <TooltipContent>{resolved === "dark" ? "Light mode" : "Dark mode"}</TooltipContent>
        </Tooltip>
      </div>
    </header>
  )
}
