import { useQuery } from "@tanstack/react-query"
import { Link } from "@tanstack/react-router"
import { useDeferredValue, useState } from "react"

import { ErrorTarget, GateBadge, Page, Pending, SummaryPage } from "@/components/summary-ui"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { errorsQuery, type ErrorIssue, type SummaryError } from "@/lib/api"
import { relativeTime } from "@/lib/view"
import { worldsRoute, type WorldsSearch } from "@/router"

const selectClass = "h-9 max-w-full rounded-md border bg-background px-2 text-sm"

export function WorldsScreen() {
  const { batch, status } = worldsRoute.useSearch()
  const navigate = worldsRoute.useNavigate()
  const [search, setSearch] = useState("")
  const [model, setModel] = useState("")
  return <SummaryPage title="Worlds">{(data) => {
    const models = [...new Set(data.worlds.flatMap((w) => w.model ?? w.endpoint ?? []))].sort()
    const q = search.trim().toLowerCase()
    const worlds = data.worlds.filter((w) =>
      (!batch || batch === w.batch) && (!model || model === (w.model ?? w.endpoint)) &&
      (!status || (status === "error" ? w.status === "error" : w.gate?.passed === (status === "passed"))) &&
      (!q || `${w.name} ${w.title} ${w.endpoint ?? ""} ${w.model ?? ""}`.toLowerCase().includes(q)),
    )
    return (
      <>
        <div className="flex flex-wrap gap-2">
          <Input className="w-60 max-w-full" aria-label="Search worlds" placeholder="Search worlds" value={search} onChange={(e) => setSearch(e.target.value)} />
          <select className={selectClass} aria-label="Batch" value={batch ?? ""} onChange={(e) =>
            void navigate({ search: (prev) => ({ ...prev, batch: e.target.value || undefined }), replace: true })}>
            <option value="">All batches</option>
            {data.batches.map((b) => <option key={b.name}>{b.name}</option>)}
          </select>
          <select className={selectClass} aria-label="Gate status" value={status ?? ""} onChange={(e) =>
            void navigate({ search: (prev) => ({ ...prev, status: (e.target.value || undefined) as WorldsSearch["status"] }), replace: true })}>
            <option value="">Any gate status</option>
            <option value="passed">Passed</option>
            <option value="failed">Failed</option>
            <option value="error">Build error</option>
          </select>
          <select className={selectClass} aria-label="Builder model" value={model} onChange={(e) => setModel(e.target.value)}>
            <option value="">All models</option>
            {models.map((m) => <option key={m}>{m}</option>)}
          </select>
        </div>
        {worlds.length ? (
          <div className="overflow-hidden rounded-lg border bg-card">
            <Table>
              <TableHeader>
                <TableRow>{["World", "Title", "Model", "Depth", "Gate", "Words", "Situations"].map((h) => <TableHead key={h}>{h}</TableHead>)}</TableRow>
              </TableHeader>
              <TableBody>
                {worlds.map((world) => (
                  <TableRow key={world.name}>
                    <TableCell className="font-medium">
                      <Link className="rounded-sm hover:underline" to="/worlds/$world" params={{ world: world.name }}>{world.name}</Link>
                    </TableCell>
                    <TableCell>{world.title !== world.name ? world.title : "–"}</TableCell>
                    <TableCell className="text-muted-foreground">{world.model ?? world.endpoint ?? "–"}</TableCell>
                    <TableCell>{world.depth ?? "–"}</TableCell>
                    <TableCell><GateBadge world={world} /></TableCell>
                    <TableCell className="tabular-nums">{world.words?.toLocaleString() ?? "–"}</TableCell>
                    <TableCell className="tabular-nums">{world.situations}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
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
