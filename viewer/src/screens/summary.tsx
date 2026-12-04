import { Link } from "@tanstack/react-router"
import { useState, type ReactNode } from "react"

import { ErrorTarget, GateBadge, RepeatBadge, RolloutLink, SummaryPage, WandbLink, actionClass, rowClass } from "@/components/summary-ui"
import { SparklineChart } from "@/components/training-chart"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import type { SummaryResponse } from "@/lib/api"
import { cn } from "@/lib/utils"
import { collapseRepeats, fmt, relativeTime, rolloutTitle } from "@/lib/view"

export function SummaryDashboard() {
  return <SummaryPage title="Dashboard">{(data, updatedAt) => <Dashboard data={data} now={updatedAt} />}</SummaryPage>
}

function Metric({ label, value, hot }: { label: string; value: ReactNode; hot?: boolean }) {
  return (
    <div className={cn("min-w-0 px-3 py-1.5 sm:px-4 sm:py-2.5", hot && "bg-destructive/8")}>
      <dt className={cn("text-sm text-muted-foreground", hot && "text-red-700 dark:text-red-300")}>{label}</dt>
      <dd className="font-mono text-base font-medium tabular-nums sm:mt-1 sm:text-lg">{value}</dd>
    </div>
  )
}

function Panel({ title, action, children }: { title: string; action?: ReactNode; children: ReactNode }) {
  return (
    <section className="min-w-0 rounded-lg border bg-card">
      <div className="flex min-h-9 flex-wrap items-center justify-between gap-x-3 gap-y-1 border-b px-3 py-1.5 sm:min-h-11 sm:px-4 sm:py-2">
        <h2 className="text-[15px] font-semibold">{title}</h2>
        {action}
      </div>
      <div className="space-y-1.5 px-3 py-1 sm:space-y-2 sm:px-4 sm:py-2">{children}</div>
    </section>
  )
}

function Dashboard({ data, now }: { data: SummaryResponse; now: number }) {
  const [batch, setBatch] = useState("")
  const { counts } = data
  const run = data.training[0]
  const latest = run?.latest
  const errorDay = counts.errors_day
  const recentWorlds = data.worlds
    .filter((world) => !batch || world.batch === batch)
    .sort((a, b) => (b.at ?? "").localeCompare(a.at ?? "")).slice(0, 4)

  return (
    <>
      <dl className="grid grid-cols-2 overflow-hidden rounded-lg border bg-card sm:grid-cols-4 [&>div:nth-child(even)]:border-l sm:[&>div+div]:border-l max-sm:[&>div:nth-child(n+3)]:border-t">
        <Metric label="Worlds passed" value={`${counts.worlds_passed} / ${counts.worlds_total}`} />
        <Metric label="Situations" value={counts.situations_total} />
        <Metric label="Errors (last 24h)" value={errorDay} hot={errorDay > 0} />
        <Metric label={latest ? `Training · step ${latest.step}` : "Training"} value={latest ?
          <span className="text-xs sm:text-sm">loss {fmt(latest.loss)} · reward {fmt(latest.reward)}</span> : run ? "No steps" : "Idle"} />
      </dl>
      <div className="grid gap-2.5 sm:gap-4 md:grid-cols-2">
        <Panel title="Training" action={
          <div className="flex items-center gap-3">
            {data.wandb_url && <WandbLink url={data.wandb_url} />}
            {run && <Button size="sm" variant="outline" asChild><Link to="/training">Training curves →</Link></Button>}
          </div>
        }>
          {run ? (
            <>
              <div className="flex min-w-0 flex-wrap items-center gap-2 text-sm">
                <span className="min-w-0 flex-1 truncate font-medium" title={run.name}>{run.name}</span>
                <Badge variant="outline" className={run.status === "failed" ? "text-destructive" : ""}>{run.status}</Badge>
                {latest && <span className="font-mono text-xs text-muted-foreground">Step {latest.step}{run.total_steps && ` / ${run.total_steps}`}</span>}
              </div>
              {latest && run.total_steps &&
                <progress className="block h-1.5 w-full accent-foreground" aria-label="Training step progress" value={latest.step} max={run.total_steps} />}
              <div className="hidden grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto] items-center gap-2 sm:grid">
                <SparklineChart compact metric="loss" steps={run.steps} />
                <SparklineChart compact metric="reward" steps={run.steps} />
                <Badge variant="secondary" className="font-mono">KL {fmt(latest?.kl)}</Badge>
              </div>
              {data.current_rollout ? (
                <RolloutLink rollout={data.current_rollout} className={`${actionClass} block truncate`}>
                  Current rollout → <span className="font-mono text-xs">{data.current_rollout.world} / {rolloutTitle(data.current_rollout)}</span>
                </RolloutLink>
              ) : <p className="py-1 text-sm text-muted-foreground">No training rollout linked.</p>}
            </>
          ) : <p className="py-2 text-sm text-muted-foreground">No training log attached. Start with <code className="font-mono">--train PATH</code> to see live metrics.</p>}
        </Panel>
        <Panel title="Recent errors" action={counts.errors_total > 0 &&
          <Link to="/errors" className={actionClass}>All {counts.errors_total} errors →</Link>
        }>
          {data.recent_errors.length ? (
            <ul className="divide-y">
              {collapseRepeats(data.recent_errors).slice(0, 3).map(({ error, count }) => (
                <li key={error.id} className="max-sm:[&:not(:first-child)]:hidden">
                  <ErrorTarget error={error} className={rowClass}>
                    <span className="min-w-0 flex-1 truncate" title={error.summary}>
                      <span className="font-medium">{error.world ?? error.run ?? error.source}</span>
                      <span className="text-muted-foreground"> · {error.phase} · {error.summary}</span>
                    </span>
                    {count > 1 && <RepeatBadge count={count} />}
                    <span className="shrink-0 text-xs text-muted-foreground">{relativeTime(error.at, now)}</span>
                  </ErrorTarget>
                </li>
              ))}
            </ul>
          ) : <p className="py-2 text-sm text-muted-foreground">All clear</p>}
        </Panel>
        <Panel title="Worlds" action={<Link to="/worlds" className={actionClass}>All {counts.worlds_total} worlds →</Link>}>
          {data.batches.length > 0 && (
            <div className="overflow-x-auto pb-1">
              <ToggleGroup type="single" variant="outline" size="sm" value={batch} onValueChange={setBatch} aria-label="Filter recent worlds by batch">
                {data.batches.map((b) => (
                  <ToggleGroupItem key={b.name} value={b.name} className="shrink-0 font-mono text-xs">
                    {b.name} {b.passed}/{b.total}
                  </ToggleGroupItem>
                ))}
              </ToggleGroup>
            </div>
          )}
          {recentWorlds.length ? (
            <ul className="divide-y">
              {recentWorlds.map((world) => (
                <li key={world.name} className="max-sm:[&:not(:first-child)]:hidden">
                  <Link to="/worlds/$world" params={{ world: world.name }} className={rowClass}>
                    <span className="min-w-0 flex-1">
                      <span className="block truncate font-medium">{world.name}</span>
                      <span className="block truncate text-xs text-muted-foreground" title={world.model ?? world.endpoint ?? undefined}>
                        {world.model ?? world.endpoint ?? "Model unknown"} · {world.depth ?? "Depth unknown"} · {world.words == null ? "Word count unknown" : `${world.words.toLocaleString()}w`}
                      </span>
                    </span>
                    <GateBadge world={world} />
                  </Link>
                </li>
              ))}
            </ul>
          ) : <p className="py-2 text-sm text-muted-foreground">No worlds in this library yet.</p>}
        </Panel>
        <Panel title="Latest rollouts">
          {data.latest_rollouts.length ? (
            <ul aria-label="Latest rollouts" className="divide-y max-sm:max-h-9 max-sm:overflow-y-auto">
              {data.latest_rollouts.map((rollout) => (
                <li key={rollout.ep_id}>
                  <RolloutLink rollout={rollout} className={rowClass}>
                    <span className="min-w-0 flex-1 truncate" title={rollout.ep_id}>
                      <span className="font-medium">{rollout.world}</span> <span className="text-muted-foreground">/ {rolloutTitle(rollout)}</span>
                    </span>
                    <span className="shrink-0 text-xs text-muted-foreground">{relativeTime(rollout.at, now)}</span>
                  </RolloutLink>
                </li>
              ))}
            </ul>
          ) : <p className="py-2 text-sm text-muted-foreground">No completed rollouts recorded.</p>}
          {data.exports.length ? (
            <ul aria-label="JSONL exports" className="max-h-20 space-y-1 overflow-y-auto border-t px-2 pt-2 text-xs">
              {data.exports.map((file) => (
                <li key={file.name} className="flex gap-3">
                  <span className="min-w-0 flex-1 truncate font-mono" title={file.name}>{file.name}</span>
                  <span className="shrink-0 text-muted-foreground">{file.rows.toLocaleString()} {file.rows === 1 ? "row" : "rows"}</span>
                </li>
              ))}
            </ul>
          ) : <p className="px-2 text-xs text-muted-foreground">No JSONL exports in the library.</p>}
        </Panel>
      </div>
    </>
  )
}
