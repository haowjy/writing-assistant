import { Link } from "@tanstack/react-router"
import type { ReactNode } from "react"

import { ErrorTarget, RolloutLink, SummaryPage, WandbLink, actionClass, rowClass } from "@/components/summary-ui"
import { SparklineChart } from "@/components/training-chart"
import { Badge } from "@/components/ui/badge"
import type { ErrorIssue, SummaryResponse, SummaryRollout } from "@/lib/api"
import { cn } from "@/lib/utils"
import { fmt, relativeTime, rolloutTitle } from "@/lib/view"

export function SummaryDashboard() {
  return <SummaryPage title="Dashboard">{(data, updatedAt) => <Dashboard data={data} now={updatedAt} />}</SummaryPage>
}

// One state, one colour, everywhere on the page: the chips, the batch bars and the feed dots.
const tone = {
  passed: "bg-emerald-600 dark:bg-emerald-500",
  failed: "bg-red-600 dark:bg-red-500",
  broken: "bg-amber-500",
  idle: "bg-muted-foreground/40",
} as const

const Dot = ({ state }: { state: keyof typeof tone }) => <span aria-hidden="true" className={cn("size-2 shrink-0 rounded-full", tone[state])} />

const chipClass = "inline-flex h-8 items-center gap-2 rounded-md border bg-card px-3 text-sm whitespace-nowrap hover:bg-muted/60"

function Panel({ title, action, children }: { title: string; action?: ReactNode; children: ReactNode }) {
  return (
    <section className="min-w-0 rounded-lg border bg-card">
      <div className="flex min-h-10 items-center justify-between gap-3 border-b px-3 sm:px-4">
        <h2 className="text-sm font-semibold">{title}</h2>
        {action}
      </div>
      <div className="px-3 py-2 sm:px-4">{children}</div>
    </section>
  )
}

function Dashboard({ data, now }: { data: SummaryResponse; now: number }) {
  const { counts } = data
  const run = data.training[0]
  const latest = run?.latest
  const grpoCount = counts.grpo_rollouts_total ?? 0
  const byTag = new Map<string, { name: string; passed: number; failed: number; broken: number; total: number }>()
  for (const w of data.worlds) {
    const split = w.split ?? "unsplit"
    const row = byTag.get(split) ?? { name: split, passed: 0, failed: 0, broken: 0, total: 0 }
    row.total += 1
    row.passed += w.gate?.passed ? 1 : 0
    row.failed += w.gate && !w.gate.passed ? 1 : 0
    row.broken += w.status === "error" ? 1 : 0
    byTag.set(split, row)
  }
  const splitRows = [...byTag.values()].sort((a, b) => a.name.localeCompare(b.name))
  return (
    <>
      <nav aria-label="Needs attention" className="flex flex-wrap items-center gap-2">
        <Link to="/worlds" search={{ status: "failed" }} className={chipClass}>
          <Dot state={counts.worlds_failed ? "failed" : "idle"} /><b className="font-semibold tabular-nums">{counts.worlds_failed}</b> failed gate
        </Link>
        <Link to="/worlds" search={{ status: "error" }} className={chipClass}>
          <Dot state={counts.worlds_broken ? "broken" : "idle"} /><b className="font-semibold tabular-nums">{counts.worlds_broken}</b> build errors
        </Link>
        <Link to="/errors" className={chipClass}>
          <Dot state={counts.errors_total ? "failed" : "idle"} />
          <b className="font-semibold tabular-nums">{counts.errors_total}</b> errors
          <span className="text-muted-foreground">in {counts.error_kinds} kinds</span>
        </Link>
        <Link to="/training" className={chipClass}>
          <Dot state={run?.status === "failed" ? "failed" : run?.status === "running" ? "passed" : "idle"} />
          {latest ? <>Training <span className="text-muted-foreground tabular-nums">step {latest.step} · reward {fmt(latest.reward)}</span></>
            : run ? `Training ${run.status}` : "Training idle"}
        </Link>
        {grpoCount > 0 && (
          <Link to="/training" search={{ tab: "rollouts" }} className={chipClass}>
            <Dot state="passed" />
            <b className="font-semibold tabular-nums">{grpoCount}</b> training rollouts
          </Link>
        )}
        <span className="ml-auto text-sm text-muted-foreground tabular-nums">
          {counts.worlds_passed} of {counts.worlds_total} worlds passed · {counts.situations_total} situations
        </span>
      </nav>
      <div className="grid gap-3 sm:gap-4 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <div className="min-w-0 space-y-3 sm:space-y-4">
          <Panel title="Worlds" action={<Link to="/worlds" className={actionClass}>All worlds →</Link>}>
            {splitRows.length ? (
              <ul className="space-y-0.5">
                {splitRows.map((b) => <TagRow key={b.name} group={b} />)}
              </ul>
            ) : <p className="py-2 text-sm text-muted-foreground">No worlds in this library yet.</p>}
          </Panel>
          <Panel title="Training" action={
            <div className="flex items-center gap-3">
              {data.wandb_url && <WandbLink url={data.wandb_url} />}
              {grpoCount > 0 && <Link to="/training" search={{ tab: "rollouts" }} className={actionClass}>Rollouts ({grpoCount}) →</Link>}
              {run && <Link to="/training" className={actionClass}>Curves →</Link>}
            </div>
          }>
            {run ? (
              <div className="space-y-2 py-1">
                <div className="flex min-w-0 items-center gap-2 text-sm">
                  <span className="min-w-0 flex-1 truncate font-medium" title={run.name}>{run.name}</span>
                  <Badge variant="outline" className={run.status === "failed" ? "text-destructive" : ""}>{run.status}</Badge>
                  {latest && <span className="text-xs text-muted-foreground tabular-nums">step {latest.step}{run.total_steps && ` / ${run.total_steps}`}</span>}
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <SparklineChart compact metric="reward" steps={run.steps} />
                  <SparklineChart compact metric="loss" steps={run.steps} />
                </div>
                {data.current_rollout && (
                  <RolloutLink rollout={data.current_rollout} className={`${actionClass} block truncate`}>
                    Current rollout: {data.current_rollout.world} / {rolloutTitle(data.current_rollout)} →
                  </RolloutLink>
                )}
              </div>
            ) : <p className="py-2 text-sm text-muted-foreground">No training log attached. Start with <code className="font-mono">--train PATH</code> to see live metrics.</p>}
          </Panel>
        </div>
        <Panel title="Recent" action={counts.errors_total > 0 && <Link to="/errors" className={actionClass}>All errors →</Link>}>
          <Feed data={data} now={now} />
          {data.exports.length > 0 && (
            <p className="mt-1 border-t pt-2 text-xs text-muted-foreground">
              Exports: {data.exports.map((f) => `${f.name} (${f.rows.toLocaleString()} ${f.rows === 1 ? "row" : "rows"})`).join(", ")}
            </p>
          )}
        </Panel>
      </div>
    </>
  )
}

function TagRow({ group }: { group: { name: string; passed: number; failed: number; broken: number; total: number } }) {
  const unchecked = group.total - group.passed - group.failed - group.broken
  const parts = [["passed", group.passed], ["failed", group.failed], ["broken", group.broken], ["idle", unchecked]] as const
  const label = `${group.passed} passed, ${group.failed} failed gate, ${group.broken} build errors, ${unchecked} not checked`
  return (
    <li>
      <Link to="/worlds" search={{ tag: group.name }} className={cn(rowClass, "grid grid-cols-[minmax(0,8rem)_minmax(0,1fr)_auto] rounded-md")}>
        <span className="truncate font-medium" title={group.name}>{group.name}</span>
        <span className="flex h-2 overflow-hidden rounded-full bg-muted" role="img" aria-label={label} title={label}>
          {parts.map(([state, n]) => n > 0 && <span key={state} className={tone[state]} style={{ width: `${(n / group.total) * 100}%` }} />)}
        </span>
        <span className="text-xs text-muted-foreground tabular-nums">{group.passed} / {group.total} passed</span>
      </Link>
    </li>
  )
}

type FeedItem = { at: string | null; key: string; row: ReactNode }

/** Builds, rollouts and error issues in one time order, newest first. */
function Feed({ data, now }: { data: SummaryResponse; now: number }) {
  const items: FeedItem[] = [
    ...data.latest_rollouts.map((r) => ({ at: r.at, key: r.ep_id, row: <RolloutItem rollout={r} now={now} /> })),
    ...data.recent_issues.map((i) => ({ at: i.places[0].error.at, key: i.key, row: <IssueItem issue={i} now={now} /> })),
  ].sort((a, b) => (b.at ?? "").localeCompare(a.at ?? ""))
  return items.length ? (
    <ul className="divide-y">{items.map((item) => <li key={item.key}>{item.row}</li>)}</ul>
  ) : <p className="py-2 text-sm text-muted-foreground">Nothing has run yet.</p>
}

function RolloutItem({ rollout, now }: { rollout: SummaryRollout; now: number }) {
  return (
    <RolloutLink rollout={rollout} className={rowClass}>
      <Dot state="passed" />
      <span className="min-w-0 flex-1 truncate" title={rollout.ep_id}>
        <span className="font-medium">{rollout.world}</span> <span className="text-muted-foreground">/ {rolloutTitle(rollout)}</span>
      </span>
      <span className="shrink-0 text-xs text-muted-foreground">{relativeTime(rollout.at, now)}</span>
    </RolloutLink>
  )
}

function IssueItem({ issue, now }: { issue: ErrorIssue; now: number }) {
  const e = issue.places[0].error
  const more = issue.places.length - 1
  return (
    <ErrorTarget error={e} className={rowClass}>
      <Dot state={e.phase === "build" ? "broken" : "failed"} />
      <span className="min-w-0 flex-1 truncate" title={e.summary}>
        <span className="font-medium">{e.world ?? e.run ?? e.source}</span>
        {more > 0 && <span className="text-muted-foreground"> +{more}</span>}
        <span className="text-muted-foreground"> · {e.phase} · {e.summary}</span>
      </span>
      {issue.count > 1 && <span className="shrink-0 font-mono text-xs font-semibold tabular-nums">×{issue.count}</span>}
      <span className="shrink-0 text-xs text-muted-foreground">{relativeTime(e.at, now)}</span>
    </ErrorTarget>
  )
}
