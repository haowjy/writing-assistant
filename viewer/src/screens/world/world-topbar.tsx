import type { ReactNode } from "react"

/** Breadcrumbs and controls scoped to the current world or rollout. */
export function WorldTopBar({ left, right }: { left: ReactNode; right?: ReactNode }) {
  return (
    <header className="flex min-h-11 shrink-0 flex-wrap items-center gap-x-2 border-b bg-background px-3">
      <div className="flex min-w-0 flex-1 items-center gap-2 overflow-hidden">
        {left}
      </div>
      {right && <div className="flex min-w-0 flex-wrap items-center gap-1.5">{right}</div>}
    </header>
  )
}
