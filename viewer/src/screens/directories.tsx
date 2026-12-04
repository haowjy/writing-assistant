import { useQuery } from "@tanstack/react-query"
import { Link } from "@tanstack/react-router"
import { useDeferredValue, useState } from "react"

import { Picker } from "@/components/picker"
import { ErrorTarget, Page, Pending, SummaryPage } from "@/components/summary-ui"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { errorsQuery, type ErrorIssue, type SummaryError, type SummaryWorld } from "@/lib/api"
import { cn } from "@/lib/utils"
import { relativeTime } from "@/lib/view"
import { worldsRoute, type WorldsSearch } from "@/router"

type GateState = NonNullable<WorldsSearch["status"]>

const gateOf = (w: SummaryWorld): GateState =>
  w.status === "error" ? "error" : w.gate?.passed === true ? "passed" : w.gate?.passed === false ? "failed" : "unchecked"

const gateTone: Record<GateState, string> = {
  passed: "bg-emerald-600 dark:bg-emerald-500",
  failed: "bg-red-600 dark:bg-red-500",
  error: "bg-amber-500",
  unchecked: "bg-muted-foreground/40",
}

const gateChips: [GateState, string][] = [["passed", "Passed"], ["failed", "Failed gate"], ["error", "Build error"], ["unchecked", "Not checked"]]

/** "deepseek-ai/DeepSeek-V4-Pro-0813" → "DeepSeek-V4-Pro-0813" */
const shortModel = (m: string) => m.split("/").at(-1) ?? m

const chipItem = "h-8 gap-1.5 px-2.5"

export function WorldsScreen() {
  const { batch, status } = worldsRoute.useSearch()
  const navigate = worldsRoute.useNavigate()
  const [search, setSearch] = useState("")
  const [model, setModel] = useState("")
  const setSearchParam = (next: WorldsSearch) => void navigate({ search: (prev) => ({ ...prev, ...next }), replace: true })
  return <SummaryPage title="Worlds">{(data, now) => {
    const modelOf = (w: SummaryWorld) => w.model ?? w.endpoint ?? ""
    const q = search.trim().toLowerCase()
    // Each filter's counts come from the worlds the other filters leave.
    const pass = (w: SummaryWorld, skip?: "batch" | "status" | "model") =>
      (skip === "batch" || !batch || batch === w.batch) &&
      (skip === "model" || !model || model === modelOf(w)) &&
      (skip === "status" || !status || status === gateOf(w)) &&
      (!q || `${w.name} ${w.title} ${modelOf(w)} ${w.depth ?? ""} ${w.mode ?? ""}`.toLowerCase().includes(q))
    const count = <K extends string>(skip: "batch" | "status" | "model", key: (w: SummaryWorld) => K) => {
      const n = new Map<K, number>()
      for (const w of data.worlds) if (pass(w, skip)) n.set(key(w), (n.get(key(w)) ?? 0) + 1)
      return n
    }
    const byGate = count("status", gateOf)
    const byBatch = count("batch", (w) => w.batch)
    const byModel = count("model", modelOf)
    const worlds = data.worlds.filter((w) => pass(w))
    const batches = [...new Set(worlds.map((w) => w.batch))]
    const modelItems = [...new Set(data.worlds.map(modelOf))].filter(Boolean).sort().map((m) => ({
      value: m, label: shortModel(m), detail: `${m.includes("/") ? `${m.split("/")[0]} · ` : ""}${byModel.get(m) ?? 0} worlds`,
    }))
    return (
      <>
        <div className="flex flex-wrap items-center gap-2">
          <Input className="h-8 w-44 max-w-full" aria-label="Search worlds" placeholder="Search worlds" value={search} onChange={(e) => setSearch(e.target.value)} />
          <Picker label="Builder model" trigger={model ? shortModel(model) : "All models"} placeholder="Model…"
            triggerClassName="h-8 border px-2.5 font-normal" current={model} onSelect={setModel}
            groups={[{ items: [{ value: "", label: "All models", detail: `${data.worlds.length} worlds` }, ...modelItems] }]} />
          <ToggleGroup type="single" variant="outline" size="sm" aria-label="Gate" value={status ?? "all"} className="flex-wrap"
            onValueChange={(v) => v && setSearchParam({ status: v === "all" ? undefined : (v as WorldsSearch["status"]) })}>
            <ToggleGroupItem value="all" className={chipItem}>Any gate</ToggleGroupItem>
            {gateChips.map(([g, label]) => (
              <ToggleGroupItem key={g} value={g} className={chipItem} disabled={!byGate.get(g) && status !== g}>
                <span aria-hidden="true" className={cn("size-2 rounded-full", gateTone[g])} />
                {label} <span className="text-muted-foreground tabular-nums">{byGate.get(g) ?? 0}</span>
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
          <ToggleGroup type="single" variant="outline" size="sm" aria-label="Batch" value={batch ?? "all"} className="flex-wrap"
            onValueChange={(v) => v && setSearchParam({ batch: v === "all" ? undefined : v })}>
            <ToggleGroupItem value="all" className={chipItem}>All batches</ToggleGroupItem>
            {data.batches.map((b) => (
              <ToggleGroupItem key={b.name} value={b.name} className={chipItem} disabled={!byBatch.get(b.name) && batch !== b.name}>
                {b.name} <span className="text-muted-foreground tabular-nums">{byBatch.get(b.name) ?? 0}</span>
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
        </div>
        {worlds.length ? (
          <div className="overflow-hidden rounded-lg border bg-card">
            <Table className="tabular-nums">
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead className="pl-4">World</TableHead>
                  <TableHead>Built by</TableHead>
                  <TableHead>Gate</TableHead>
                  <TableHead className="text-right">Words</TableHead>
                  <TableHead className="text-right">Situations</TableHead>
                  <TableHead className="text-right">Rollouts</TableHead>
                  <TableHead className="pr-4 text-right">Built</TableHead>
                </TableRow>
              </TableHeader>
              {batches.map((name) => {
                const rows = worlds.filter((w) => w.batch === name)
                const all = data.batches.find((b) => b.name === name)
                return (
                  <TableBody key={name} className="border-t-4 border-muted/60 first-of-type:border-t-0">
                    <TableRow className="hover:bg-transparent">
                      <TableCell colSpan={7} className="bg-muted/30 px-4 py-1.5 text-xs text-muted-foreground">
                        <span className="font-semibold text-foreground">{name}</span>{all && ` · ${all.passed} of ${all.total} passed`}
                      </TableCell>
                    </TableRow>
                    {rows.map((w) => <WorldRow key={w.name} world={w} now={now} />)}
                  </TableBody>
                )
              })}
            </Table>
          </div>
        ) : (
          <p className="rounded-lg border px-4 py-5 text-sm text-muted-foreground">
            {data.worlds.length ? "No worlds match these filters." : "No worlds in this library yet."}
          </p>
        )}
      </>
    )
  }}</SummaryPage>
}

function WorldRow({ world: w, now }: { world: SummaryWorld; now: number }) {
  const navigate = worldsRoute.useNavigate()
  const tags = [w.title !== w.name ? w.title : null, w.depth, w.mode].filter(Boolean).join(" · ")
  const model = w.model ?? w.endpoint
  return (
    <TableRow className="cursor-pointer" onClick={() => void navigate({ to: "/worlds/$world", params: { world: w.name } })}>
      <TableCell className="pl-4">
        <Link className="font-medium hover:underline" to="/worlds/$world" params={{ world: w.name }} onClick={(e) => e.stopPropagation()}>{w.name}</Link>
        {tags && <div className="max-w-[22rem] truncate text-xs text-muted-foreground" title={tags}>{tags}</div>}
      </TableCell>
      <TableCell className="text-muted-foreground" title={model ?? undefined}>{model ? shortModel(model) : "–"}</TableCell>
      <TableCell className="whitespace-normal"><GateCell world={w} /></TableCell>
      <TableCell className="text-right">{w.words?.toLocaleString() ?? "–"}</TableCell>
      <TableCell className="text-right">{w.situations}</TableCell>
      <TableCell className="text-right">{w.rollouts || "–"}</TableCell>
      <TableCell className="pr-4 text-right text-xs text-muted-foreground">{w.at ? relativeTime(w.at, now) : "–"}</TableCell>
    </TableRow>
  )
}

/** One mark per gate check, red where it failed, with the failed checks named. */
function GateCell({ world: w }: { world: SummaryWorld }) {
  const g = gateOf(w)
  if (!w.gate) {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs text-muted-foreground" title={w.error ?? undefined}>
        <span aria-hidden="true" className={cn("size-2 rounded-full", gateTone[g])} />
        {g === "error" ? <span className="text-amber-700 dark:text-amber-400">build error</span> : "not checked"}
      </span>
    )
  }
  const checks = Object.entries(w.gate.checks)
  const label = `${checks.filter(([, ok]) => ok).length} of ${checks.length} checks passed`
  return (
    <span className="flex min-w-0 items-center gap-2 text-xs">
      <span className="flex shrink-0 gap-0.5" role="img" aria-label={label} title={checks.map(([k, ok]) => `${ok ? "✓" : "✗"} ${k}`).join("\n")}>
        {checks.map(([k, ok]) => <span key={k} className={cn("h-3 w-1.5 rounded-[1px]", ok ? "bg-emerald-600/70 dark:bg-emerald-500/70" : "bg-red-600 dark:bg-red-500")} />)}
      </span>
      {w.gate.passed
        ? <span className="text-muted-foreground">passed</span>
        : <span className="truncate font-mono text-red-700 dark:text-red-400" title={w.gate.failed_checks.join(", ")}>{w.gate.failed_checks.join(", ")}</span>}
    </span>
  )
}

const phases = ["build", "gate", "propose", "rollout", "train"] as const

const PAGE = 100

export function ErrorsScreen() {
  const [phase, setPhase] = useState("")
  const [search, setSearch] = useState("")
  const [limit, setLimit] = useState(PAGE)
  const q = useDeferredValue(search.trim())
  const { data, error, refetch, dataUpdatedAt } = useQuery(errorsQuery({ phase, q, limit }))
  const all = data ? Object.values(data.by_phase).reduce((sum, n) => sum + n, 0) : 0
  const pick = (p: string) => { setPhase(p); setLimit(PAGE) }
  return (
    <Page title="Errors">
      <div className="flex flex-wrap items-center gap-2">
        <ToggleGroup type="single" variant="outline" size="sm" aria-label="Phase" value={phase || "all"} onValueChange={(v) => pick(v === "all" ? "" : v)} className="flex-wrap">
          <ToggleGroupItem value="all" className="gap-1.5 px-2.5">All <span className="text-muted-foreground tabular-nums">{all}</span></ToggleGroupItem>
          {phases.filter((p) => data?.by_phase[p]).map((p) => (
            <ToggleGroupItem key={p} value={p} className="gap-1.5 px-2.5 capitalize">
              {p} <span className="text-muted-foreground tabular-nums">{data?.by_phase[p]}</span>
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
        <Input className="w-64 max-w-full" aria-label="Search errors" placeholder="Search by world or message" value={search} onChange={(e) => { setSearch(e.target.value); setLimit(PAGE) }} />
        {data && data.total > 0 && (
          <span className="text-sm text-muted-foreground tabular-nums">{data.total} kinds · {data.events} errors</span>
        )}
      </div>
      {!data ? <Pending what="the errors" error={error} retry={() => void refetch()} /> : data.issues.length ? (
        <>
          <ul className="divide-y rounded-lg border bg-card">
            {data.issues.map((issue) => <IssueRow issue={issue} key={issue.key} now={dataUpdatedAt} />)}
          </ul>
          {data.issues.length < data.total && (
            <Button variant="outline" size="sm" onClick={() => setLimit((n) => n + PAGE)}>
              Show {Math.min(PAGE, data.total - data.issues.length)} more of {data.total.toLocaleString()}
            </Button>
          )}
        </>
      ) : (
        <p className="rounded-lg border px-4 py-5 text-sm text-muted-foreground">
          {all ? "No errors match these filters." : "All clear. No errors recorded."}
        </p>
      )}
    </Page>
  )
}

const placeName = (e: SummaryError) => e.world ?? e.run ?? e.source

/** Up to three places by name, then how many more. */
function placesLine(issue: ErrorIssue) {
  const names = issue.places.map((p) => placeName(p.error))
  return names.length > 3 ? `${names.slice(0, 3).join(", ")} +${names.length - 3} more` : names.join(", ")
}

function IssueRow({ issue, now }: { issue: ErrorIssue; now: number }) {
  const latest = issue.places[0].error
  return (
    <li>
      <Popover>
        <PopoverTrigger asChild>
          <button type="button" className="grid w-full min-w-0 cursor-pointer grid-cols-[3.25rem_minmax(0,1fr)_auto] items-baseline gap-x-3 px-3 py-2.5 text-left text-sm hover:bg-muted/60 focus-visible:bg-muted/60 focus-visible:outline-none data-[state=open]:bg-muted/60">
            <span className="text-right font-mono font-semibold tabular-nums">{issue.count > 1 && `×${issue.count}`}</span>
            <span className="min-w-0">
              <span className="block truncate" title={latest.summary}>{latest.summary}</span>
              <span className="block truncate text-xs text-muted-foreground">{latest.phase} · {placesLine(issue)}</span>
            </span>
            <time dateTime={latest.at ?? undefined} title={latest.at ?? undefined} className="text-xs whitespace-nowrap text-muted-foreground">{relativeTime(latest.at, now)}</time>
          </button>
        </PopoverTrigger>
        <PopoverContent align="start" sideOffset={2} collisionPadding={16}
          className="max-h-[min(30rem,var(--radix-popover-content-available-height))] w-[min(var(--radix-popover-trigger-width),40rem)] space-y-3 overflow-y-auto p-3">
          <p className="text-xs text-muted-foreground">
            {latest.phase} · {issue.count === 1 ? "once" : `${issue.count} times`}
            {issue.places.length > 1 && ` in ${issue.places.length} places`} · last {relativeTime(latest.at, now)}
            {issue.count > 1 && issue.first_at !== latest.at && `, first ${relativeTime(issue.first_at, now)}`}
          </p>
          <ul className="divide-y rounded-md border">
            {issue.places.map(({ error, count }) => (
              <li key={error.id}>
                <ErrorTarget error={error} className="flex items-baseline gap-3 px-3 py-1.5 text-sm hover:bg-muted/60">
                  <span className="min-w-0 flex-1 truncate font-medium">{placeName(error)}</span>
                  {count > 1 && <span className="font-mono text-xs tabular-nums text-muted-foreground">×{count}</span>}
                  <span className="text-xs whitespace-nowrap text-muted-foreground">{relativeTime(error.at, now)}</span>
                </ErrorTarget>
              </li>
            ))}
          </ul>
          {latest.detail.trim() !== latest.summary.trim() && (
            <pre className="rounded-md bg-muted/60 p-2.5 text-xs whitespace-pre-wrap wrap-anywhere">{latest.detail}</pre>
          )}
        </PopoverContent>
      </Popover>
    </li>
  )
}
