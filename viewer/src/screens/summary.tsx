import { useQuery } from "@tanstack/react-query"
import { Link, useNavigate } from "@tanstack/react-router"
import {
  AlertCircle,
  AlertTriangle,
  ArrowUpRight,
  ChevronRight,
  Search,
  X,
} from "lucide-react"
import { useMemo, useState } from "react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import {
  summaryQuery,
  type SummaryError,
  type SummaryRun,
  type SummaryTraining,
  type SummaryTrainingStep,
  type SummaryWorld,
} from "@/lib/api"
import { cn } from "@/lib/utils"
import { fmt } from "@/lib/view"
import { WorldTopBar } from "@/screens/world/world-topbar"

type WorldStatusFilter = "all" | "ok" | "gate_fail" | "error"
type ErrorSourceFilter = "all" | SummaryError["source"]
type ErrorSeverityFilter = "all" | SummaryError["severity"]

function worldDotClass(status: SummaryWorld["status"]): string {
  if (status === "ok") return "bg-emerald-500"
  if (status === "gate_fail") return "bg-amber-500"
  return "bg-destructive"
}

function trainingStatusBadge(status: SummaryTraining["status"]): { label: string; className: string } {
  if (status === "completed") {
    return {
      label: "completed",
      className: "border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400",
    }
  }
  if (status === "running") {
    return {
      label: "running",
      className: "border-sky-500/35 bg-sky-500/10 text-sky-700 dark:text-sky-400",
    }
  }
  return {
    label: "failed",
    className: "border-destructive/35 bg-destructive/10 text-destructive",
  }
}

export function SummaryDashboard() {
  const navigate = useNavigate()
  const { data, isPending, error, refetch } = useQuery(summaryQuery)

  const [worldSearch, setWorldSearch] = useState("")
  const [worldStatus, setWorldStatus] = useState<WorldStatusFilter>("all")
  const [worldEndpoint, setWorldEndpoint] = useState<string>("all")

  const [errorSource, setErrorSource] = useState<ErrorSourceFilter>("all")
  const [errorSeverity, setErrorSeverity] = useState<ErrorSeverityFilter>("all")

  const endpoints = useMemo(() => {
    const set = new Set<string>()
    for (const w of data?.worlds ?? []) {
      if (w.endpoint) set.add(w.endpoint)
    }
    return [...set].sort()
  }, [data?.worlds])

  const filteredWorlds = useMemo(() => {
    const list = data?.worlds ?? []
    const q = worldSearch.trim().toLowerCase()
    return list.filter((w) => {
      if (worldStatus !== "all" && w.status !== worldStatus) return false
      if (worldEndpoint !== "all" && w.endpoint !== worldEndpoint) return false
      if (!q) return true
      const hay = [
        w.name,
        w.title ?? "",
        w.endpoint ?? "",
        w.mode ?? "",
        w.split ?? "",
        w.error ?? "",
        ...(w.gate?.failed_checks ?? []),
      ]
        .join(" ")
        .toLowerCase()
      return hay.includes(q)
    })
  }, [data?.worlds, worldSearch, worldStatus, worldEndpoint])

  const errorSourceCounts = useMemo(() => {
    const map: Record<SummaryError["source"], number> = {
      world: 0,
      build: 0,
      proposal: 0,
      run: 0,
      training: 0,
    }
    for (const e of data?.errors ?? []) {
      map[e.source] = (map[e.source] ?? 0) + 1
    }
    return map
  }, [data?.errors])

  const hasWarnAndError = useMemo(() => {
    const errs = data?.errors ?? []
    const hasErr = errs.some((e) => e.severity === "error")
    const hasWarn = errs.some((e) => e.severity === "warn")
    return hasErr && hasWarn
  }, [data?.errors])

  const filteredErrors = useMemo(() => {
    return (data?.errors ?? []).filter((e) => {
      if (errorSource !== "all" && e.source !== errorSource) return false
      if (errorSeverity !== "all" && e.severity !== errorSeverity) return false
      return true
    })
  }, [data?.errors, errorSource, errorSeverity])

  const runsByName = useMemo(() => {
    const map = new Map<string, SummaryRun>()
    for (const r of data?.runs ?? []) map.set(r.name, r)
    return map
  }, [data?.runs])

  const hasWorldFilters = worldSearch.trim() !== "" || worldStatus !== "all" || worldEndpoint !== "all"
  const clearWorldFilters = () => {
    setWorldSearch("")
    setWorldStatus("all")
    setWorldEndpoint("all")
  }

  const scrollToErrors = () => {
    document.getElementById("summary-errors")?.scrollIntoView({ behavior: "smooth", block: "start" })
  }

  return (
    <div className="flex min-h-screen flex-col bg-background">
      <WorldTopBar
        showSummaryLink={false}
        showLegacyLink
        left={
          <div className="flex min-w-0 items-center gap-2">
            <span className="text-sm font-semibold tracking-tight text-foreground">wa-bench view</span>
            <span className="text-muted-foreground/50 select-none" aria-hidden="true">
              /
            </span>
            <span className="truncate text-xs text-muted-foreground">Summary</span>
          </div>
        }
      />

      <main className="mx-auto flex w-full max-w-[1380px] flex-1 flex-col gap-6 px-4 py-5 sm:px-6">
        {error ? (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-destructive/35 bg-destructive/8 p-4 text-sm text-destructive"
          >
            <div className="flex items-start gap-2">
              <AlertCircle className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
              <div className="space-y-0.5">
                <div className="font-medium">Could not load viewer summary</div>
                <p className="font-mono text-xs opacity-90">{String(error.message)}</p>
              </div>
            </div>
            <Button variant="outline" size="sm" onClick={() => void refetch()}>
              Retry
            </Button>
          </div>
        ) : isPending || !data ? (
          <div className="space-y-5">
            <Skeleton className="h-14 w-full" />
            <Skeleton className="h-64 w-full" />
            <Skeleton className="h-44 w-full" />
          </div>
        ) : (
          <>
            {/* Status Strip: numbers as crisp typography with hairline dividers */}
            <section
              aria-label="Workspace status"
              className="flex flex-wrap items-baseline gap-x-8 gap-y-3 border-b pb-4"
            >
              <div className="space-y-0.5">
                <div className="text-[11px] font-medium tracking-wide text-muted-foreground uppercase">
                  Worlds
                </div>
                <div className="flex flex-wrap items-baseline gap-2 tabular-nums">
                  <span className="text-2xl font-semibold tracking-tight text-foreground">
                    {data.counts.worlds_total}
                  </span>
                  {data.counts.worlds_total > 0 && (
                    <span className="flex items-center gap-2 text-xs">
                      <span className="text-emerald-700 dark:text-emerald-400">
                        {data.counts.worlds_ok} ok
                      </span>
                      {data.counts.worlds_gate_fail > 0 && (
                        <span className="text-amber-700 dark:text-amber-400">
                          {data.counts.worlds_gate_fail} gate fail
                        </span>
                      )}
                      {data.counts.worlds_error > 0 && (
                        <span className="text-destructive">
                          {data.counts.worlds_error} error
                        </span>
                      )}
                    </span>
                  )}
                </div>
              </div>

              <div className="hidden h-8 w-px bg-border sm:block" aria-hidden="true" />

              <div className="space-y-0.5">
                <div className="text-[11px] font-medium tracking-wide text-muted-foreground uppercase">
                  Runs
                </div>
                <div className="text-2xl font-semibold tracking-tight text-foreground tabular-nums">
                  {data.counts.runs_total}
                </div>
              </div>

              <div className="hidden h-8 w-px bg-border sm:block" aria-hidden="true" />

              <div className="space-y-0.5">
                <div className="text-[11px] font-medium tracking-wide text-muted-foreground uppercase">
                  Training
                </div>
                <div className="text-2xl font-semibold tracking-tight text-foreground tabular-nums">
                  {data.counts.training_total}
                </div>
              </div>

              <div className="hidden h-8 w-px bg-border sm:block" aria-hidden="true" />

              <div className="space-y-0.5">
                <div className="text-[11px] font-medium tracking-wide text-muted-foreground uppercase">
                  Errors
                </div>
                <div className="flex items-baseline gap-2 tabular-nums">
                  {data.counts.errors_total > 0 ? (
                    <button
                      type="button"
                      onClick={scrollToErrors}
                      className="text-left text-2xl font-semibold tracking-tight text-destructive underline-offset-4 hover:underline"
                    >
                      {data.counts.errors_total}
                    </button>
                  ) : (
                    <span className="text-2xl font-semibold tracking-tight text-muted-foreground">
                      0
                    </span>
                  )}
                </div>
              </div>
            </section>

            {/* Quick-access Errors across worlds & runs */}
            <section id="summary-errors" className="space-y-3" aria-labelledby="errors-heading">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <h2 id="errors-heading" className="text-sm font-semibold tracking-tight text-foreground">
                    Errors
                  </h2>
                  <span className="font-mono text-xs text-muted-foreground tabular-nums">
                    {filteredErrors.length}
                    {filteredErrors.length !== data.errors.length ? ` / ${data.errors.length}` : ""}
                  </span>
                </div>

                {data.errors.length > 0 && (
                  <div className="flex flex-wrap items-center gap-2">
                    <ToggleGroup
                      type="single"
                      variant="outline"
                      size="sm"
                      spacing={0}
                      value={errorSource}
                      onValueChange={(v) => v && setErrorSource(v as ErrorSourceFilter)}
                      aria-label="Filter errors by source"
                    >
                      <ToggleGroupItem value="all" className="h-7 px-2 text-xs">
                        All
                      </ToggleGroupItem>
                      {(["world", "build", "proposal", "run", "training"] as const)
                        .filter((src) => errorSourceCounts[src] > 0)
                        .map((src) => (
                          <ToggleGroupItem key={src} value={src} className="h-7 gap-1 px-2 text-xs tabular-nums">
                            <span>{src}</span>
                            <span className="text-muted-foreground">{errorSourceCounts[src]}</span>
                          </ToggleGroupItem>
                        ))}
                    </ToggleGroup>

                    {hasWarnAndError && (
                      <ToggleGroup
                        type="single"
                        variant="outline"
                        size="sm"
                        spacing={0}
                        value={errorSeverity}
                        onValueChange={(v) => v && setErrorSeverity(v as ErrorSeverityFilter)}
                        aria-label="Filter errors by severity"
                      >
                        <ToggleGroupItem value="all" className="h-7 px-2 text-xs">
                          All
                        </ToggleGroupItem>
                        <ToggleGroupItem value="error" className="h-7 px-2 text-xs">
                          Error
                        </ToggleGroupItem>
                        <ToggleGroupItem value="warn" className="h-7 px-2 text-xs">
                          Warn
                        </ToggleGroupItem>
                      </ToggleGroup>
                    )}
                  </div>
                )}
              </div>

              {data.errors.length === 0 ? (
                <p className="rounded-md border border-dashed px-3.5 py-2.5 text-xs text-muted-foreground">
                  No errors recorded across loaded worlds and runs.
                </p>
              ) : filteredErrors.length === 0 ? (
                <div className="flex items-center justify-between rounded-md border border-dashed px-3.5 py-2.5 text-xs text-muted-foreground">
                  <span>No errors match these filters.</span>
                  <Button
                    variant="ghost"
                    size="xs"
                    onClick={() => {
                      setErrorSource("all")
                      setErrorSeverity("all")
                    }}
                  >
                    Clear filters
                  </Button>
                </div>
              ) : (
                <div className="divide-y rounded-lg border bg-card">
                  {filteredErrors.map((err) => (
                    <ErrorListRow key={err.id} err={err} runsByName={runsByName} />
                  ))}
                </div>
              )}
            </section>

            {/* Worlds table (incremental — metadata only) */}
            <section className="space-y-3" aria-labelledby="worlds-heading">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <h2 id="worlds-heading" className="text-sm font-semibold tracking-tight text-foreground">
                    Worlds
                  </h2>
                  <span className="font-mono text-xs text-muted-foreground tabular-nums">
                    {filteredWorlds.length}
                    {filteredWorlds.length !== data.worlds.length ? ` / ${data.worlds.length}` : ""}
                  </span>
                </div>

                {data.worlds.length > 0 && (
                  <div className="flex flex-wrap items-center gap-2">
                    <div className="relative w-56 max-w-full">
                      <Search
                        className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground"
                        aria-hidden="true"
                      />
                      <Input
                        value={worldSearch}
                        onChange={(e) => setWorldSearch(e.target.value)}
                        placeholder="Filter worlds…"
                        aria-label="Filter worlds"
                        className="h-7 pr-7 pl-8 text-xs"
                      />
                      {worldSearch && (
                        <button
                          type="button"
                          onClick={() => setWorldSearch("")}
                          aria-label="Clear search"
                          className="absolute top-1/2 right-2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
                        >
                          <X className="size-3" />
                        </button>
                      )}
                    </div>

                    <ToggleGroup
                      type="single"
                      variant="outline"
                      size="sm"
                      spacing={0}
                      value={worldStatus}
                      onValueChange={(v) => v && setWorldStatus(v as WorldStatusFilter)}
                      aria-label="Filter worlds by status"
                    >
                      <ToggleGroupItem value="all" className="h-7 px-2 text-xs">
                        All
                      </ToggleGroupItem>
                      <ToggleGroupItem value="ok" className="h-7 px-2 text-xs">
                        OK
                      </ToggleGroupItem>
                      <ToggleGroupItem value="gate_fail" className="h-7 px-2 text-xs">
                        Gate fail
                      </ToggleGroupItem>
                      <ToggleGroupItem value="error" className="h-7 px-2 text-xs">
                        Error
                      </ToggleGroupItem>
                    </ToggleGroup>

                    {endpoints.length > 1 && (
                      <Select value={worldEndpoint} onValueChange={setWorldEndpoint}>
                        <SelectTrigger size="sm" className="h-7 w-auto min-w-32 font-mono text-xs" aria-label="Filter by endpoint">
                          <SelectValue placeholder="All models" />
                        </SelectTrigger>
                        <SelectContent align="end">
                          <SelectItem value="all" className="text-xs">
                            All endpoints
                          </SelectItem>
                          {endpoints.map((ep) => (
                            <SelectItem key={ep} value={ep} className="font-mono text-xs">
                              {ep}
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                    )}
                  </div>
                )}
              </div>

              {data.worlds.length === 0 ? (
                <div className="rounded-lg border border-dashed p-6 text-center text-xs text-muted-foreground">
                  No worlds loaded. Pass <code className="font-mono text-foreground">--world PATH</code> or{" "}
                  <code className="font-mono text-foreground">--worlds-dir DIR</code> to{" "}
                  <code className="font-mono text-foreground">wa-bench view</code>.
                </div>
              ) : filteredWorlds.length === 0 ? (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-dashed px-4 py-5 text-xs text-muted-foreground">
                  <span>No worlds match these filters.</span>
                  {hasWorldFilters && (
                    <Button variant="outline" size="xs" onClick={clearWorldFilters}>
                      Clear filters
                    </Button>
                  )}
                </div>
              ) : (
                <div className="overflow-x-auto rounded-lg border bg-card">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead className="min-w-48">World</TableHead>
                        <TableHead>Endpoint</TableHead>
                        <TableHead>Mode</TableHead>
                        <TableHead className="text-right">Words</TableHead>
                        <TableHead className="text-right">Situations</TableHead>
                        <TableHead className="text-right">Rollouts</TableHead>
                        <TableHead className="min-w-44">Gate / Status</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {filteredWorlds.map((w) => (
                        <TableRow
                          key={w.name}
                          className="cursor-pointer"
                          onClick={() => navigate({ to: "/world/$world", params: { world: w.name } })}
                        >
                          <TableCell className="max-w-72">
                            <Link
                              to="/world/$world"
                              params={{ world: w.name }}
                              onClick={(e) => e.stopPropagation()}
                              className="group flex items-center gap-2 font-medium text-foreground hover:underline"
                            >
                              <span
                                className={cn("size-2 shrink-0 rounded-full", worldDotClass(w.status))}
                                aria-hidden="true"
                              />
                              <span className="truncate">{w.name}</span>
                              {w.split && (
                                <Badge variant="outline" className="h-4 shrink-0 px-1 font-mono text-[10px] font-normal">
                                  {w.split}
                                </Badge>
                              )}
                            </Link>
                            {w.title && w.title !== w.name && (
                              <div className="mt-0.5 truncate pl-4 text-xs text-muted-foreground">
                                {w.title}
                              </div>
                            )}
                          </TableCell>

                          <TableCell className="font-mono text-xs text-muted-foreground">
                            {w.endpoint || "–"}
                          </TableCell>

                          <TableCell className="font-mono text-xs text-muted-foreground">
                            {w.mode || "–"}
                          </TableCell>

                          <TableCell className="text-right font-mono text-xs tabular-nums">
                            {w.words !== undefined ? w.words.toLocaleString("en") : "–"}
                          </TableCell>

                          <TableCell className="text-right font-mono text-xs tabular-nums">
                            {w.situations !== undefined ? w.situations.toLocaleString("en") : "–"}
                          </TableCell>

                          <TableCell className="text-right font-mono text-xs tabular-nums">
                            {w.rollouts !== undefined ? w.rollouts.toLocaleString("en") : "–"}
                          </TableCell>

                          <TableCell className="max-w-72">
                            {w.status === "ok" ? (
                              <span className="text-xs text-emerald-700 dark:text-emerald-400">
                                {w.gate?.passed ? "Gate passed" : "OK"}
                              </span>
                            ) : w.status === "gate_fail" ? (
                              <div className="flex flex-wrap items-center gap-1">
                                {(w.gate?.failed_checks?.length ? w.gate.failed_checks : ["gate failed"]).map(
                                  (chk) => (
                                    <Badge
                                      key={chk}
                                      variant="outline"
                                      className="h-4.5 border-amber-500/35 bg-amber-500/10 px-1.5 font-mono text-[10px] font-normal text-amber-800 dark:text-amber-300"
                                    >
                                      {chk}
                                    </Badge>
                                  ),
                                )}
                              </div>
                            ) : (
                              <span
                                className="block truncate font-mono text-xs text-destructive"
                                title={w.error ?? "Build error"}
                              >
                                {w.error || "Error"}
                              </span>
                            )}
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              )}
            </section>

            {/* Training & Loss panel */}
            <section className="space-y-3" aria-labelledby="training-heading">
              <div className="flex items-center gap-2">
                <h2 id="training-heading" className="text-sm font-semibold tracking-tight text-foreground">
                  Training &amp; Loss
                </h2>
                {data.training.length > 0 && (
                  <span className="font-mono text-xs text-muted-foreground tabular-nums">
                    {data.training.length}
                  </span>
                )}
              </div>

              {data.training.length === 0 ? (
                <p className="rounded-md border border-dashed px-3.5 py-2.5 text-xs text-muted-foreground">
                  No training runs loaded — pass <code className="font-mono text-foreground">--train PATH</code> to{" "}
                  <code className="font-mono text-foreground">wa-bench view</code>.
                </p>
              ) : (
                <div className="grid gap-4 lg:grid-cols-2">
                  {data.training.map((run) => (
                    <TrainingCard key={run.name} run={run} />
                  ))}
                </div>
              )}
            </section>

            {/* Benchmark Runs (only shown when loaded) */}
            {data.runs.length > 0 && (
              <section className="space-y-3" aria-labelledby="runs-heading">
                <div className="flex items-center gap-2">
                  <h2 id="runs-heading" className="text-sm font-semibold tracking-tight text-foreground">
                    Benchmark Runs
                  </h2>
                  <span className="font-mono text-xs text-muted-foreground tabular-nums">
                    {data.runs.length}
                  </span>
                </div>

                <div className="overflow-x-auto rounded-lg border bg-card">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Run</TableHead>
                        <TableHead>Suite / Split</TableHead>
                        <TableHead>Endpoint</TableHead>
                        <TableHead className="text-right">Episodes</TableHead>
                        <TableHead className="text-right">Errors</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {data.runs.map((r) => {
                        const canOpen = Boolean(r.suite && r.split)
                        return (
                          <TableRow
                            key={r.name}
                            className={canOpen ? "cursor-pointer" : undefined}
                            onClick={() =>
                              canOpen &&
                              navigate({
                                to: "/$suite/$split",
                                params: { suite: r.suite!, split: r.split! },
                              })
                            }
                          >
                            <TableCell className="font-mono text-xs font-medium text-foreground">
                              {canOpen ? (
                                <Link
                                  to="/$suite/$split"
                                  params={{ suite: r.suite!, split: r.split! }}
                                  onClick={(e) => e.stopPropagation()}
                                  className="hover:underline"
                                >
                                  {r.name}
                                </Link>
                              ) : (
                                r.name
                              )}
                            </TableCell>
                            <TableCell className="font-mono text-xs text-muted-foreground">
                              {r.suite && r.split ? `${r.suite} · ${r.split}` : "–"}
                            </TableCell>
                            <TableCell className="font-mono text-xs text-muted-foreground">
                              {r.endpoint || "–"}
                            </TableCell>
                            <TableCell className="text-right font-mono text-xs tabular-nums">
                              {r.episodes !== undefined ? r.episodes.toLocaleString("en") : "–"}
                            </TableCell>
                            <TableCell className="text-right font-mono text-xs tabular-nums">
                              {r.errors !== undefined ? (
                                <span className={r.errors > 0 ? "text-destructive" : "text-muted-foreground"}>
                                  {r.errors}
                                </span>
                              ) : (
                                "–"
                              )}
                            </TableCell>
                          </TableRow>
                        )
                      })}
                    </TableBody>
                  </Table>
                </div>
              </section>
            )}
          </>
        )}
      </main>
    </div>
  )
}

function ErrorListRow({
  err,
  runsByName,
}: {
  err: SummaryError
  runsByName: Map<string, SummaryRun>
}) {
  const [open, setOpen] = useState(false)
  const hasDetail = Boolean(err.detail && err.detail.trim())
  const matchedRun = err.run ? runsByName.get(err.run) : undefined

  return (
    <div className="px-3.5 py-2.5 text-xs">
      <div className="flex flex-wrap items-center gap-2">
        {hasDetail ? (
          <button
            type="button"
            onClick={() => setOpen((v) => !v)}
            aria-expanded={open}
            aria-label={open ? "Collapse error detail" : "Expand error detail"}
            className="grid size-5 shrink-0 place-items-center rounded text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
          >
            <ChevronRight
              className={cn("size-3.5 transition-transform duration-150", open && "rotate-90")}
              aria-hidden="true"
            />
          </button>
        ) : (
          <span className="grid size-5 shrink-0 place-items-center" aria-hidden="true">
            {err.severity === "error" ? (
              <AlertCircle className="size-3.5 text-destructive" />
            ) : (
              <AlertTriangle className="size-3.5 text-amber-500" />
            )}
          </span>
        )}

        <Badge
          variant="outline"
          className={cn(
            "h-4.5 shrink-0 px-1.5 font-mono text-[10px] font-normal",
            err.severity === "error"
              ? "border-destructive/35 bg-destructive/8 text-destructive"
              : "border-amber-500/35 bg-amber-500/10 text-amber-800 dark:text-amber-300",
          )}
        >
          {err.source}
        </Badge>

        <span className="shrink-0 font-mono text-[11px] text-muted-foreground">{err.kind}</span>

        <span className="min-w-44 flex-1 wrap-break-word text-foreground">{err.summary}</span>

        <div className="ml-auto flex shrink-0 items-center gap-2">
          {err.at && (
            <span className="hidden font-mono text-[11px] text-muted-foreground tabular-nums md:inline">
              {err.at}
            </span>
          )}

          {err.world && (
            <Link
              to="/world/$world"
              params={{ world: err.world }}
              search={err.ep_id ? { ep: err.ep_id } : {}}
              className="inline-flex h-6 items-center gap-1 rounded border bg-muted/40 px-2 font-mono text-[11px] text-foreground transition-colors hover:bg-muted"
            >
              <span>{err.world}</span>
              {err.ep_id && <span className="text-muted-foreground">· {err.ep_id.split(".").at(-1)}</span>}
              <ArrowUpRight className="size-3 text-muted-foreground" aria-hidden="true" />
            </Link>
          )}

          {!err.world && matchedRun?.suite && matchedRun?.split && (
            <Link
              to="/$suite/$split"
              params={{ suite: matchedRun.suite, split: matchedRun.split }}
              className="inline-flex h-6 items-center gap-1 rounded border bg-muted/40 px-2 font-mono text-[11px] text-foreground transition-colors hover:bg-muted"
            >
              <span>{matchedRun.name}</span>
              <ArrowUpRight className="size-3 text-muted-foreground" aria-hidden="true" />
            </Link>
          )}
        </div>
      </div>

      {hasDetail && (
        <div
          aria-hidden={!open}
          className={cn(
            "grid transition-[grid-template-rows] duration-150 ease-out",
            open ? "grid-rows-[1fr]" : "grid-rows-[0fr]",
          )}
        >
          <div className="min-w-0 overflow-hidden">
            {open && (
              <pre className="mt-2 ml-7 max-h-64 overflow-auto rounded-md border bg-muted/35 p-2.5 font-mono text-[11px] leading-relaxed whitespace-pre-wrap wrap-anywhere text-muted-foreground">
                {err.detail}
              </pre>
            )}
          </div>
        </div>
      )}
    </div>
  )
}

function TrainingCard({ run }: { run: SummaryTraining }) {
  const badge = trainingStatusBadge(run.status)
  const latestStep = run.steps.at(-1)?.step

  const lossPoints = useMemo(() => extractSeries(run.steps, "loss"), [run.steps])
  const rewardPoints = useMemo(() => extractSeries(run.steps, "reward"), [run.steps])
  const klPoints = useMemo(() => extractSeries(run.steps, "kl"), [run.steps])

  const extraLatest = useMemo(() => {
    const entries = Object.entries(run.latest ?? {}).filter(
      ([k]) => k !== "loss" && k !== "reward" && k !== "kl" && k !== "step",
    )
    return entries.slice(0, 4)
  }, [run.latest])

  return (
    <div className="space-y-3 rounded-lg border bg-card p-4">
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-mono text-sm font-semibold text-foreground">{run.name}</span>
        <Badge variant="outline" className={cn("h-4.5 px-1.5 font-mono text-[10px]", badge.className)}>
          {badge.label}
        </Badge>
        <span className="ml-auto font-mono text-xs text-muted-foreground tabular-nums">
          {run.steps.length} {run.steps.length === 1 ? "step" : "steps"}
          {latestStep !== undefined ? ` (step ${latestStep})` : ""}
        </span>
      </div>

      <div className="grid gap-3 sm:grid-cols-3">
        <SparklineChart
          label="Loss"
          points={lossPoints}
          latest={run.latest?.loss ?? lossPoints.at(-1)?.value}
          stroke="var(--run-1)"
        />
        <SparklineChart
          label="Reward"
          points={rewardPoints}
          latest={run.latest?.reward ?? rewardPoints.at(-1)?.value}
          stroke="var(--run-3)"
        />
        <SparklineChart
          label="KL"
          points={klPoints}
          latest={run.latest?.kl ?? klPoints.at(-1)?.value}
          stroke="var(--run-2)"
        />
      </div>

      {extraLatest.length > 0 && (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-t pt-2 font-mono text-[11px] text-muted-foreground tabular-nums">
          {extraLatest.map(([k, v]) => (
            <span key={k}>
              <span>{k}</span>{" "}
              <span className="text-foreground">
                {Math.abs(v) > 0 && Math.abs(v) < 0.001 ? v.toExponential(1) : fmt(v)}
              </span>
            </span>
          ))}
        </div>
      )}
    </div>
  )
}

type SeriesPoint = { step: number; value: number }

function extractSeries(
  steps: SummaryTrainingStep[],
  key: "loss" | "reward" | "kl",
): SeriesPoint[] {
  const out: SeriesPoint[] = []
  for (const s of steps) {
    const v = s[key] ?? s.metrics?.[key]
    if (typeof v === "number" && Number.isFinite(v)) {
      out.push({ step: s.step, value: v })
    }
  }
  return out
}

function SparklineChart({
  label,
  points,
  latest,
  stroke,
}: {
  label: string
  points: SeriesPoint[]
  latest?: number
  stroke: string
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null)
  const W = 200
  const H = 56
  const PAD = 4

  const stats = useMemo(() => {
    if (points.length === 0) return null
    let min = points[0].value
    let max = points[0].value
    for (const p of points) {
      if (p.value < min) min = p.value
      if (p.value > max) max = p.value
    }
    const span = max - min || 1
    const coords = points.map((p, i) => {
      const x =
        points.length === 1
          ? W / 2
          : PAD + (i / (points.length - 1)) * (W - PAD * 2)
      const y = H - PAD - ((p.value - min) / span) * (H - PAD * 2)
      return { ...p, x, y }
    })
    const pathD = coords
      .map((c, i) => `${i === 0 ? "M" : "L"}${c.x.toFixed(1)},${c.y.toFixed(1)}`)
      .join(" ")
    return { min, max, coords, pathD }
  }, [points])

  const active = hoverIdx !== null && stats ? stats.coords[hoverIdx] : null

  return (
    <div className="space-y-1.5 rounded-md border bg-muted/20 p-2.5">
      <div className="flex items-baseline justify-between gap-2 text-xs">
        <span className="text-muted-foreground">{label}</span>
        <span className="font-mono font-medium text-foreground tabular-nums">
          {active ? fmt(active.value) : latest !== undefined ? fmt(latest) : "–"}
        </span>
      </div>

      {!stats ? (
        <div className="flex h-14 items-center justify-center font-mono text-[11px] text-muted-foreground/70">
          No data
        </div>
      ) : (
        <div className="space-y-1">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="h-14 w-full overflow-visible"
            role="img"
            aria-label={`${label} across ${points.length} steps`}
            onMouseLeave={() => setHoverIdx(null)}
            onMouseMove={(e) => {
              if (stats.coords.length <= 1) return
              const rect = e.currentTarget.getBoundingClientRect()
              const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
              setHoverIdx(Math.round(frac * (stats.coords.length - 1)))
            }}
          >
            <line
              x1={PAD}
              y1={H - PAD}
              x2={W - PAD}
              y2={H - PAD}
              className="stroke-border"
              strokeWidth="1"
            />
            {stats.coords.length > 1 ? (
              <path
                d={stats.pathD}
                fill="none"
                stroke={stroke}
                strokeWidth="1.75"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            ) : (
              <circle cx={stats.coords[0].x} cy={stats.coords[0].y} r="2.5" fill={stroke} />
            )}
            {active && (
              <>
                <line
                  x1={active.x}
                  y1={PAD}
                  x2={active.x}
                  y2={H - PAD}
                  className="stroke-muted-foreground/40"
                  strokeWidth="1"
                  strokeDasharray="2 2"
                />
                <circle cx={active.x} cy={active.y} r="3" fill={stroke} />
              </>
            )}
          </svg>
          <div className="flex items-center justify-between font-mono text-[10px] text-muted-foreground tabular-nums">
            <span>{active ? `step ${active.step}` : `min ${fmt(stats.min)}`}</span>
            <span>{active ? "" : `max ${fmt(stats.max)}`}</span>
          </div>
        </div>
      )}
    </div>
  )
}
