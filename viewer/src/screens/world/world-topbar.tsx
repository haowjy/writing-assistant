import { Link } from "@tanstack/react-router"
import { AlertCircle, ArrowLeft } from "lucide-react"
import type { ReactNode } from "react"

import { Button } from "@/components/ui/button"
import { overviewSearch } from "@/router"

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
    <Link to="/worlds/$world" params={{ world }} search={overviewSearch()}
      className="inline-flex h-7 shrink-0 items-center gap-1.5 rounded-md px-2 text-sm font-semibold text-foreground hover:bg-muted">
      <ArrowLeft className="size-3.5 text-muted-foreground" aria-hidden="true" />
      {world}
    </Link>
  )
}

/** Full-width error card when a ?state= or ?ep= URL names nothing loadable. */
export function SelectionError({
  title,
  detail,
  onBack,
}: {
  title: string
  detail: string
  onBack: () => void
}) {
  return (
    <div className="flex flex-1 items-start justify-center overflow-y-auto p-6">
      <div
        role="alert"
        className="w-full max-w-lg space-y-3 rounded-lg border border-destructive/35 bg-card p-5"
      >
        <div className="flex items-start gap-2.5">
          <AlertCircle className="mt-0.5 size-4 shrink-0 text-destructive" aria-hidden="true" />
          <div className="min-w-0 space-y-1">
            <h1 className="text-sm font-semibold text-foreground">{title}</h1>
            <p className="break-all font-mono text-xs text-muted-foreground">{detail}</p>
          </div>
        </div>
        <Button variant="outline" size="sm" className="h-7 gap-1.5 px-2.5 text-xs" onClick={onBack}>
          <ArrowLeft className="size-3.5" aria-hidden="true" />
          Back to overview
        </Button>
      </div>
    </div>
  )
}
