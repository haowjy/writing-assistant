import { Link } from "@tanstack/react-router"
import { ArrowLeft } from "lucide-react"
import type { ReactNode } from "react"

/** Breadcrumbs and controls scoped to the current world or rollout. */
export function WorldTopBar({ left, right }: { left: ReactNode; right?: ReactNode }) {
  return (
    <header className="flex min-h-11 shrink-0 flex-wrap items-center justify-between gap-x-2 gap-y-1 border-b bg-background px-3 py-1">
      <div className="flex min-w-0 flex-wrap items-center gap-2">
        {left}
      </div>
      {right && <div className="ml-auto flex min-w-0 flex-wrap items-center gap-1.5">{right}</div>}
    </header>
  )
}

/** The one way back to a world's overview, first in the bar of every screen inside it. */
export function BackToWorld({ world }: { world: string }) {
  return (
    <Link to="/worlds/$world" params={{ world }} search={(prev) => ({ judges: prev.judges })}
      className="inline-flex h-7 shrink-0 items-center gap-1.5 rounded-md px-2 text-sm font-semibold text-foreground hover:bg-muted">
      <ArrowLeft className="size-3.5 text-muted-foreground" aria-hidden="true" />
      {world}
    </Link>
  )
}
