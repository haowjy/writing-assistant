import { useQuery } from "@tanstack/react-query"
import { Link } from "@tanstack/react-router"
import type { ReactNode } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { summaryQuery, type SummaryError, type SummaryResponse, type SummaryRollout, type SummaryWorld } from "@/lib/api"
import { cn } from "@/lib/utils"

export const rowClass = "flex min-w-0 items-center gap-3 px-2 py-2 text-sm hover:bg-muted/60 focus-visible:bg-muted/60"
export const actionClass = "shrink-0 rounded-sm text-sm font-medium text-muted-foreground hover:text-foreground hover:underline"

export function Page({ title, children }: { title: string; children: ReactNode }) {
  return (
    <main className="mx-auto w-full max-w-[1380px] space-y-2.5 px-4 py-2.5 sm:space-y-4 sm:px-6 sm:py-5">
      <h1 className="text-xl font-semibold tracking-tight">{title}</h1>
      {children}
    </main>
  )
}

/** a skeleton while the first answer loads, then the failure with a retry */
export function Pending({ what, error, retry }: { what: string; error: Error | null; retry: () => void }) {
  return error ? (
    <div role="alert" className="flex flex-wrap items-center gap-3 rounded-md border p-4 text-sm">
      <span>Could not load {what}. {error.message}</span>
      <Button variant="outline" size="sm" onClick={retry}>Retry</Button>
    </div>
  ) : <Skeleton className="h-52 w-full" />
}

export function SummaryPage({ title, children }: { title: string; children: (data: SummaryResponse, updatedAt: number) => ReactNode }) {
  const { data, error, refetch, dataUpdatedAt } = useQuery(summaryQuery)
  return (
    <Page title={title}>
      {data ? children(data, dataUpdatedAt) : <Pending what="the library" error={error} retry={() => void refetch()} />}
    </Page>
  )
}

export function GateBadge({ world }: { world: SummaryWorld }) {
  const passed = world.gate?.passed
  return (
    <Badge variant="outline" className={cn(
      "shrink-0 font-mono font-normal",
      passed === true && "border-emerald-500/35 text-emerald-700 dark:text-emerald-400",
      passed === false && "border-destructive/40 text-destructive",
    )}>
      {passed === true ? "pass" : passed === false ? "fail" : world.status === "error" ? "build error" : "not checked"}
    </Badge>
  )
}

export function ErrorTarget({ error, children, className }: { error: SummaryError; children: ReactNode; className?: string }) {
  if (error.world) {
    return <Link to="/worlds/$world" params={{ world: error.world }} search={{ ep: error.ep_id ?? undefined }} className={className}>{children}</Link>
  }
  if (error.run) return <Link to="/training" search={{ run: error.run }} className={className}>{children}</Link>
  return <span className={className}>{children}</span>
}

/** How many times in a row the same error was logged. */
export function RepeatBadge({ count }: { count: number }) {
  return (
    <Badge variant="secondary" className="shrink-0 font-mono tabular-nums" title={`Logged ${count} times in a row`}>
      ×{count}
    </Badge>
  )
}

export function WandbLink({ url }: { url: string }) {
  return <a className={actionClass} href={url} target="_blank" rel="noreferrer">W&amp;B ↗</a>
}

export function RolloutLink({ rollout, children, className }: { rollout: SummaryRollout; children: ReactNode; className?: string }) {
  return (
    <Link to="/worlds/$world" params={{ world: rollout.world }} search={{ ep: rollout.ep_id }} className={className}>
      {children}
    </Link>
  )
}
