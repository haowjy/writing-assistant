import { useQuery } from "@tanstack/react-query"
import { Link } from "@tanstack/react-router"
import { useDeferredValue, useState } from "react"

import { ErrorTarget, GateBadge, Page, Pending, RepeatBadge, SummaryPage, actionClass } from "@/components/summary-ui"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle, SheetTrigger } from "@/components/ui/sheet"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { errorsQuery, type SummaryError } from "@/lib/api"
import { collapseRepeats, relativeTime } from "@/lib/view"
import { worldsRoute } from "@/router"

const selectClass = "h-9 max-w-full rounded-md border bg-background px-2 text-sm"

export function WorldsScreen() {
  const { batch } = worldsRoute.useSearch()
  const navigate = worldsRoute.useNavigate()
  const [search, setSearch] = useState("")
  const [status, setStatus] = useState("")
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
            void navigate({ search: { batch: e.target.value || undefined }, replace: true })}>
            <option value="">All batches</option>
            {data.batches.map((b) => <option key={b.name}>{b.name}</option>)}
          </select>
          <select className={selectClass} aria-label="Gate status" value={status} onChange={(e) => setStatus(e.target.value)}>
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
  return (
    <Page title="Errors">
      <div className="flex flex-wrap gap-2">
        <select className={selectClass} aria-label="Error phase" value={phase} onChange={(e) => { setPhase(e.target.value); setLimit(PAGE) }}>
          <option value="">All phases ({all})</option>
          {phases.map((p) => <option key={p} value={p}>{p} ({data?.by_phase[p] ?? 0})</option>)}
        </select>
        <Input className="w-64 max-w-full" aria-label="Search errors" placeholder="Search by source or error" value={search} onChange={(e) => { setSearch(e.target.value); setLimit(PAGE) }} />
      </div>
      {!data ? <Pending what="the errors" error={error} retry={() => void refetch()} /> : data.errors.length ? (
        <>
          <ul className="divide-y rounded-lg border bg-card">
            {collapseRepeats(data.errors).map(({ error, count }) => <ErrorRow error={error} count={count} key={error.id} now={dataUpdatedAt} />)}
          </ul>
          {data.errors.length < data.total && (
            <Button variant="outline" size="sm" onClick={() => setLimit((n) => n + PAGE)}>
              Show {Math.min(PAGE, data.total - data.errors.length)} more of {data.total.toLocaleString()}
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

function ErrorRow({ error, count, now }: { error: SummaryError; count: number; now: number }) {
  return (
    <li className="grid min-w-0 grid-cols-[minmax(0,1fr)_auto] items-start gap-x-3 gap-y-1 p-3 text-sm">
      <ErrorTarget error={error} className="min-w-0 wrap-anywhere rounded-sm font-medium hover:underline">
        {error.world ?? error.run ?? error.source} <span className="font-normal text-muted-foreground">· {error.phase}</span>
      </ErrorTarget>
      <span className="flex items-center gap-2">
        {count > 1 && <RepeatBadge count={count} />}
        <time dateTime={error.at ?? undefined} title={error.at ?? undefined} className="text-xs text-muted-foreground">{relativeTime(error.at, now)}</time>
      </span>
      <p className="min-w-0 wrap-anywhere text-muted-foreground">{error.summary}</p>
      <Sheet>
        <SheetTrigger asChild><Button variant="ghost" size="xs">Details</Button></SheetTrigger>
        <SheetContent className="overflow-y-auto">
          <SheetHeader>
            <SheetTitle>{error.world ?? error.run ?? error.source} · {error.phase}</SheetTitle>
            <SheetDescription>{error.at ?? "Time unknown"}</SheetDescription>
          </SheetHeader>
          <div className="space-y-4 p-4">
            <pre className="whitespace-pre-wrap wrap-anywhere text-sm">{error.detail}</pre>
            {(error.world || error.run) && (
              <ErrorTarget error={error} className={actionClass}>{error.world ? `Open ${error.world} →` : `Open run ${error.run} →`}</ErrorTarget>
            )}
          </div>
        </SheetContent>
      </Sheet>
    </li>
  )
}
